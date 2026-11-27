"""KV-only Qwen3 adaptation of upstream fake_quant/main.py.

Q/K: upstream QKRotationWrapper after RoPE and before native HF cache.update.
V/O: upstream rotated projection weights, V output ActQuantizer, O's online
cross-head Hadamard. All ordinary W/A precisions remain 16. This is NOT the
complete upstream W4A4 model or its fused packed-cache serving backend.
"""

import inspect
import math
import types
from types import SimpleNamespace

import torch
import transformers
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention

from .upstream import load_upstream


def _cpu_rotate_weights(module, had_dim, output, upstream):
    """CPU algebra oracle for apply_exact_had_to_linear; GPU uses it unchanged."""
    weight = module.weight.detach().float()
    if output:
        transposed = weight.t()
        rotated = (
            upstream.fht.hadamard_transform(
                transposed.reshape(-1, transposed.shape[-1] // had_dim, had_dim),
                scale=1 / math.sqrt(had_dim),
            )
            .reshape_as(transposed)
            .t()
        )
    else:
        had, factor = upstream.had.get_hadK(module.in_features)
        rotated = upstream.had.matmul_hadU_cuda(weight, had, factor)
    module.weight.copy_(rotated.to(module.weight.dtype))


@torch.no_grad()
def install_reference(model, *, bits=4, backend="cuda", fp32_had=False):
    """Mutates this model once; caller must isolate each backend in a process.

    Validate every layer before any mutation. Unsupported layouts fail rather
    than quietly changing the method. bias=False matches the selected checkpoint.
    """
    if transformers.__version__ != "4.57.1":
        raise RuntimeError(
            "The Qwen3 forward compatibility layer is verified for Transformers 4.57.1 only"
        )
    if getattr(model.config, "model_type", None) != "qwen3":
        raise ValueError("This compatibility layer supports Qwen3 only")
    if getattr(model, "_quarot_reference_installed", False):
        raise RuntimeError("Reference already installed; use a fresh model/process")
    if bits not in (4, 16):
        raise ValueError("This frozen experiment supports KV4 or rotation-only KV16")
    if backend == "cuda" and next(model.parameters()).device.type != "cuda":
        raise ValueError("The upstream CUDA path requires a model on CUDA")
    if backend == "torch-cpu-oracle" and next(model.parameters()).device.type != "cpu":
        raise ValueError("CPU oracle requires a CPU model")
    attentions = [layer.self_attn for layer in model.model.layers]
    for attention in attentions:
        if type(attention) is not Qwen3Attention:
            raise ValueError("Unexpected attention class")
        heads = model.config.num_attention_heads
        kv_heads = model.config.num_key_value_heads
        d = attention.head_dim
        if d != 128 or heads < 1 or heads & (heads - 1) or heads % kv_heads:
            raise ValueError(
                "Reference requires head_dim=128, power-of-two Q heads and valid GQA"
            )
        if attention.sliding_window is not None:
            raise ValueError("This experiment requires full-context attention")
        for name, width in (
            ("q_proj", heads * d),
            ("k_proj", kv_heads * d),
            ("v_proj", kv_heads * d),
        ):
            module = getattr(attention, name)
            if (
                type(module) is not torch.nn.Linear
                or module.out_features != width
                or module.bias is not None
            ):
                raise ValueError(f"Unsupported {name} shape/type/bias")
        if (
            type(attention.o_proj) is not torch.nn.Linear
            or attention.o_proj.in_features != heads * d
            or attention.o_proj.bias is not None
        ):
            raise ValueError("Unsupported o_proj")
        original = inspect.unwrap(type(attention).forward)
        if "apply_rotary_pos_emb" not in original.__code__.co_names:
            raise RuntimeError("HF attention forward changed; refusing to install")

    upstream = load_upstream(backend=backend)
    for attention in attentions:
        # This config is ONLY for the Llama-oriented upstream wrapper's shape
        # assertion. Qwen's actual config/head_dim stays unchanged (2560/32 != 128).
        shape_config = SimpleNamespace(num_attention_heads=heads, hidden_size=heads * d)
        original = inspect.unwrap(type(attention).forward)
        wrapper = upstream.rotation.QKRotationWrapper(
            original.__globals__["apply_rotary_pos_emb"],
            shape_config,
            k_bits=bits,
            k_groupsize=d,
            k_sym=False,
            k_clip_ratio=0.95,
        )
        globals_copy = dict(original.__globals__, apply_rotary_pos_emb=wrapper)
        forward = types.FunctionType(
            original.__code__,
            globals_copy,
            original.__name__,
            original.__defaults__,
            original.__closure__,
        )
        forward.__kwdefaults__ = original.__kwdefaults__
        attention.forward = types.MethodType(forward, attention)
        attention.add_module("quarot_qk_wrapper", wrapper)

        # Same two weight operations as upstream rotation_utils.rotate_ov_proj.
        # No residual-stream or MLP rotation is introduced in this KV-only study.
        if backend == "cuda":
            upstream.had.apply_exact_had_to_linear(
                attention.v_proj, had_dim=d, output=True
            )
            upstream.had.apply_exact_had_to_linear(
                attention.o_proj, had_dim=-1, output=False
            )
        else:
            _cpu_rotate_weights(attention.v_proj, d, True, upstream)
            _cpu_rotate_weights(attention.o_proj, -1, False, upstream)
        attention.v_proj = upstream.quant.ActQuantWrapper(attention.v_proj)
        attention.v_proj.out_quantizer.configure(
            bits=bits, groupsize=128, sym=False, clip_ratio=0.95
        )
        attention.o_proj = upstream.quant.ActQuantWrapper(attention.o_proj)
        had, factor = upstream.had.get_hadK(heads)
        attention.o_proj.online_partial_had = True
        attention.o_proj.had_K = had
        attention.o_proj.K = factor
        attention.o_proj.had_dim = d
        attention.o_proj.fp32_had = fp32_had
    model._quarot_reference_installed = True
    return {
        "layers": len(attentions),
        "head_dim": d,
        "query_heads": heads,
        "kv_heads": kv_heads,
        "bits": bits,
        "group_size": 128,
        "clip_ratio": 0.95,
        "fp32_had": fp32_had,
        "backend": backend,
        "hadamard_kernel": upstream.kernel,
        "scope": "upstream KV-only fake quantization adapted to HF Qwen3",
    }

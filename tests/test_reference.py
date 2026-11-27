import copy
import inspect

import pytest
import torch

from reference.qwen3_kv import install_reference
from reference.upstream import load_upstream, torch_hadamard_oracle, verify_sources
from verify_numerics import verify


def test_upstream_hashes_and_actual_source_definitions():
    root = verify_sources()
    source = load_upstream(backend="torch-cpu-oracle")
    assert inspect.getfile(source.quant.ActQuantizer.forward) == str(
        root / "fake_quant/quant_utils.py"
    )
    assert inspect.getfile(source.rotation.QKRotationWrapper.forward) == str(
        root / "fake_quant/rotation_utils.py"
    )


def test_exact_numerical_parity():
    result = verify(load_upstream(backend="torch-cpu-oracle"))
    assert result["case_count"] == 36


@pytest.mark.parametrize("dimension", [4, 32, 128, 512])
def test_cpu_hadamard_against_independent_parity_matrix(dimension):
    ids = torch.arange(dimension)
    parity = (ids[:, None] & ids[None, :]).clone()
    bits = torch.zeros_like(parity)
    while parity.any():
        bits += parity & 1
        parity >>= 1
    matrix = (1 - 2 * (bits % 2)).double() / dimension**0.5
    x = torch.randn(2, 3, dimension, dtype=torch.float64)
    torch.testing.assert_close(
        torch_hadamard_oracle(x, dimension**-0.5), x @ matrix, rtol=1e-12, atol=1e-12
    )


def test_rotation_only_preserves_model_fp32_and_other_model_is_unmodified(tiny_model):
    reference = copy.deepcopy(tiny_model)
    untouched = copy.deepcopy(tiny_model.state_dict())
    inputs = torch.arange(16).unsqueeze(0)
    with torch.no_grad():
        baseline = tiny_model(inputs).logits
        install_reference(reference, bits=16, backend="torch-cpu-oracle")
        actual = reference(inputs).logits
    torch.testing.assert_close(actual, baseline, atol=2e-6, rtol=2e-5)
    assert all(torch.equal(tiny_model.state_dict()[k], v) for k, v in untouched.items())
    assert not hasattr(tiny_model.model.layers[0].self_attn, "quarot_qk_wrapper")
    with pytest.raises(RuntimeError, match="already installed"):
        install_reference(reference, backend="torch-cpu-oracle")


@pytest.mark.parametrize("bits", [4, 16])
def test_prefill_batched_question_decode_cache_and_causality(tiny_model, bits):
    install_reference(tiny_model, bits=bits, backend="torch-cpu-oracle")
    inputs = torch.arange(18).unsqueeze(0)
    with torch.no_grad():
        full = tiny_model(inputs).logits
        prefill = tiny_model(inputs[:, :11], use_cache=True)
        torch.testing.assert_close(prefill.logits, full[:, :11], atol=2e-6, rtol=2e-5)
        question = tiny_model(
            inputs[:, 11:16], past_key_values=prefill.past_key_values, use_cache=True
        )
        torch.testing.assert_close(
            question.logits, full[:, 11:16], atol=2e-6, rtol=2e-5
        )
        for i in (16, 17):
            question = tiny_model(
                inputs[:, i : i + 1],
                past_key_values=question.past_key_values,
                use_cache=True,
            )
            torch.testing.assert_close(
                question.logits, full[:, i : i + 1], atol=2e-6, rtol=2e-5
            )
    assert question.past_key_values.get_seq_length() == 18
    assert type(question.past_key_values).__module__ == "transformers.cache_utils"


def test_exact_new_quantized_kv_enter_hf_cache_once(tiny_model):
    install_reference(tiny_model, bits=4, backend="torch-cpu-oracle")
    attention = tiny_model.model.layers[0].self_attn
    captured = {}

    def qk_hook(module, inputs, output):
        captured["keys"] = output[1].detach().clone()

    def v_hook(module, inputs, output):
        captured["values"] = (
            output.detach().reshape(1, -1, 2, 128).transpose(1, 2).clone()
        )

    hooks = [
        attention.quarot_qk_wrapper.register_forward_hook(qk_hook),
        attention.v_proj.register_forward_hook(v_hook),
    ]
    with torch.no_grad():
        first = tiny_model(torch.arange(7).unsqueeze(0), use_cache=True)
        cache = first.past_key_values.layers[0]
        assert torch.equal(cache.keys, captured["keys"])
        assert torch.equal(cache.values, captured["values"])
        old_keys, old_values = cache.keys.clone(), cache.values.clone()
        tiny_model(
            torch.tensor([[8, 9]]),
            past_key_values=first.past_key_values,
            use_cache=True,
        )
        assert torch.equal(cache.keys[..., :7, :], old_keys)
        assert torch.equal(cache.values[..., :7, :], old_values)
        assert torch.equal(cache.keys[..., 7:, :], captured["keys"])
        assert torch.equal(cache.values[..., 7:, :], captured["values"])
    for hook in hooks:
        hook.remove()


def test_unsupported_layout_fails_before_mutation(tiny_model):
    layer = tiny_model.model.layers[-1].self_attn
    layer.v_proj.bias = torch.nn.Parameter(torch.zeros(layer.v_proj.out_features))
    state = copy.deepcopy(tiny_model.state_dict())
    with pytest.raises(ValueError, match="bias"):
        install_reference(tiny_model, backend="torch-cpu-oracle")
    assert all(torch.equal(tiny_model.state_dict()[k], v) for k, v in state.items())
    assert not hasattr(tiny_model.model.layers[0].self_attn, "quarot_qk_wrapper")

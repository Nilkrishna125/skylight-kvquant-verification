#!/usr/bin/env python3
"""Exercise the REAL upstream Hadamard kernel and Qwen3 compatibility on a tiny model."""

import copy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from backends import configure_cuda
from reference.qwen3_kv import install_reference
from sdpa_policy import install_sdpa_policy


@torch.no_grad()
def main():
    configure_cuda(42)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=96,
        intermediate_size=192,
        num_hidden_layers=2,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=256,
        attention_bias=False,
    )
    # FP32 eager makes the algebra check sensitive without conflating Flash/FP16
    # operation ordering. The real-model probes separately use FP16 + Flash.
    config._attn_implementation = "eager"
    native = Qwen3ForCausalLM(config).cuda().eval()
    rotated = copy.deepcopy(native)
    inputs = torch.arange(18, device="cuda").unsqueeze(0)
    expected = native(inputs).logits
    install_reference(rotated, bits=16, backend="cuda")
    actual = rotated(inputs).logits
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-5)
    for bits in (4, 16):
        model = copy.deepcopy(native)
        install_reference(model, bits=bits, backend="cuda")
        full = model(inputs).logits
        previous = model(inputs[:, :11], use_cache=True)
        torch.testing.assert_close(previous.logits, full[:, :11], atol=3e-6, rtol=3e-5)
        for begin, end in ((11, 16), (16, 17), (17, 18)):
            previous = model(
                inputs[:, begin:end],
                past_key_values=previous.past_key_values,
                use_cache=True,
            )
            torch.testing.assert_close(
                previous.logits, full[:, begin:end], atol=3e-6, rtol=3e-5
            )
        assert previous.past_key_values.get_seq_length() == 18
        del model
    # Reproduce job 401741: a full prefill followed by an explicitly masked,
    # multi-token cached question. Use a non-multiple-of-eight key length too.
    sdpa_config = copy.deepcopy(config)
    sdpa_config._attn_implementation = "sdpa"
    sdpa_model = (
        Qwen3ForCausalLM(sdpa_config).to(device="cuda", dtype=torch.float16).eval()
    )
    install_sdpa_policy(sdpa_model)
    sdpa_inputs = torch.arange(35, device="cuda").unsqueeze(0)
    context = sdpa_model(sdpa_inputs[:, :26], use_cache=True, logits_to_keep=1)
    question = sdpa_model(
        sdpa_inputs[:, 26:34],
        past_key_values=context.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    decode = sdpa_model(
        sdpa_inputs[:, 34:],
        past_key_values=question.past_key_values,
        use_cache=True,
        logits_to_keep=1,
    )
    assert decode.past_key_values.get_seq_length() == 35
    assert all(
        torch.isfinite(result.logits).all() for result in (context, question, decode)
    )
    print(
        "PASS: real CUDA Hadamard, Qwen3 shape/GQA, rotation-only FP32, cached/batched causal forwards, masked cached FP16 SDPA"
    )


if __name__ == "__main__":
    main()

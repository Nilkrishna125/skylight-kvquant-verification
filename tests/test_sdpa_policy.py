"""Regression for the masked cached-question failure in GPU job 401741."""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from sdpa_policy import allowed_backends, install_sdpa_policy


def flags():
    return (
        torch.backends.cuda.flash_sdp_enabled(),
        torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(),
        torch.backends.cuda.cudnn_sdp_enabled(),
    )


def test_cuda_prefill_forbids_math_and_cached_mask_allows_compatible_fallback():
    class Probe(torch.nn.Module):
        def forward(self, input_ids, past_key_values=None, attention_mask=None):
            return input_ids, past_key_values, attention_mask, flags()

    model = Probe()
    install_sdpa_policy(model)
    inputs = SimpleNamespace(device=torch.device("cuda"))
    mask = torch.zeros(1, 1, 8, 34)
    previous = flags()
    prefill = model(inputs)
    assert prefill[3][:3] == (True, False, False)
    assert flags() == previous
    cache = object()
    result = model(inputs, past_key_values=cache, attention_mask=mask)
    assert result[0] is inputs and result[1] is cache and result[2] is mask
    assert result[3][:3] == (True, True, True)
    assert flags() == previous
    with pytest.raises(RuntimeError, match="already installed"):
        install_sdpa_policy(model)


def test_backend_state_restored_after_model_error():
    class Broken(torch.nn.Module):
        def forward(self, inputs, **kwargs):
            raise RuntimeError("intentional model error")

    model = Broken()
    install_sdpa_policy(model)
    previous = flags()
    with pytest.raises(RuntimeError, match="intentional"):
        model(SimpleNamespace(device=torch.device("cuda")), past_key_values=object())
    assert flags() == previous


def test_cpu_policy_is_explicit_math():
    assert allowed_backends("cpu", has_past=False) == [SDPBackend.MATH]
    assert allowed_backends("cpu", has_past=True) == [SDPBackend.MATH]


@torch.no_grad()
def test_cached_question_keeps_offset_causality_and_matches_full_math(
    tiny_model, monkeypatch
):
    import torch.nn.functional as functional

    inputs = torch.arange(35).unsqueeze(0)
    with sdpa_kernel(SDPBackend.MATH):
        expected = tiny_model(inputs).logits
    install_sdpa_policy(tiny_model)
    original = functional.scaled_dot_product_attention
    calls = []

    def capture(query, key, value, **kwargs):
        mask = kwargs.get("attn_mask")
        calls.append(
            (
                query.shape[-2],
                key.shape[-2],
                None if mask is None else mask.clone(),
                kwargs.get("is_causal"),
            )
        )
        return original(query, key, value, **kwargs)

    monkeypatch.setattr(functional, "scaled_dot_product_attention", capture)
    context = tiny_model(inputs[:, :26], use_cache=True)
    question = tiny_model(
        inputs[:, 26:34], past_key_values=context.past_key_values, use_cache=True
    )
    decode = tiny_model(
        inputs[:, 34:], past_key_values=question.past_key_values, use_cache=True
    )
    torch.testing.assert_close(
        question.logits, expected[:, 26:34], atol=2e-6, rtol=2e-5
    )
    torch.testing.assert_close(decode.logits, expected[:, 34:], atol=2e-6, rtol=2e-5)
    masked = [c for c in calls if c[:2] == (8, 34)]
    assert len(masked) == tiny_model.config.num_hidden_layers
    allowed = torch.arange(34)[None, :] <= 26 + torch.arange(8)[:, None]
    for _, _, mask, is_causal in masked:
        assert mask is not None and is_causal is False
        if mask.dtype == torch.bool:
            assert torch.equal(mask[0, 0], allowed)
        else:
            assert torch.equal(mask[0, 0] == 0, allowed)
            assert torch.all(mask[0, 0][~allowed] < -1e20)

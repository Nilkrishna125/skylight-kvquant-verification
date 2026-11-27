#!/usr/bin/env python3
"""Require bit-exact Kitty parity between Skylight and the authors' pinned code.

1. Codec: each key page (per-channel groups of 128 tokens, boosted channels at
   4 bits) and the values (per token, 2 bits) reconstruct exactly like the
   authors' ``build_promote_mask`` + ``fake_quant_groupwise_lastdim``, and the
   boosted channels are the same.
2. Cache: for several prompt lengths, the K/V that attention receives at prefill
   and at every following single-token step equal the authors' KittyKVCache.

Skylight's side is the exact configuration the benchmark runs
(``backends.kitty_skylight_config``). The one documented difference is checked
explicitly: when the prompt after the sinks is an exact multiple of 128 (two or
more pages), the authors quantize the last prompt page a second time at the
first decode step; Skylight quantizes each page once, so ONLY that page may differ.
"""

import argparse
from pathlib import Path

import torch

from experiment import add_skylight, write_json
from reference.kitty import REVISION, SETTINGS, authors_cache, load_kitty

DTYPES = (torch.float16, torch.bfloat16)
SINK, PAGE = SETTINGS["sink_length"], SETTINGS["buffer_length"]
INPUTS = ("random", "outlier", "zeros", "constant", "positive", "negative")
# Prompt lengths after the sinks (short, one page, one past, pages + remainder);
# decoding then crosses further page boundaries.
CACHE_CASES = ((1, 140), (100, 160), (128, 140), (129, 140), (300, 230))


def tensor(kind, tokens, dtype, device, seed, heads=2):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(1, heads, tokens, 128, generator=generator, device=device)
    if kind == "outlier":
        x[..., [3, 40, 77]] *= 12.0  # outlier key channels, as after RoPE
        x[..., 90] += 5.0
    elif kind == "zeros":
        x.zero_()
    elif kind == "constant":
        x.fill_(0.75)
    elif kind == "positive":
        x.abs_().add_(0.5)
    elif kind == "negative":
        x.abs_().add_(0.5).neg_()
    return x.to(dtype)


def skylight_kitty(ratio):
    from sparse_attention_hub.kv_quantization import Kitty

    from backends import kitty_skylight_config

    config = kitty_skylight_config(store_codes=False)
    if ratio != SETTINGS["promote_ratio"]:
        from dataclasses import replace

        config = replace(
            config,
            precision_policy=replace(config.precision_policy, fraction=ratio),
        )
    return Kitty(config)


def codec_cases(kitty, device):
    cases = []
    for dtype in DTYPES:
        for ratio in (SETTINGS["promote_ratio"], 0.25):
            ours = skylight_kitty(ratio)
            for kind in INPUTS:
                x = tensor(kind, PAGE, dtype, device, seed=906)
                page = x.transpose(2, 3).contiguous()  # (B, nh, D, T), as the authors store it
                mask = kitty.build_promote_mask(page, ratio, SETTINGS["channel_selection"])
                expected = kitty.fake_quant_groupwise_lastdim(
                    page, SETTINGS["group_size"], SETTINGS["kbits"], mask, SETTINGS["promote_bit"]
                ).transpose(2, 3)
                plan = ours.precision_policy.bits_for(
                    0, x, torch.arange(PAGE, device=device), tensor_kind="key",
                    default_bits=SETTINGS["kbits"],
                )
                before = x.clone()
                decoded = ours.key_quantizer.dequantize(ours.key_quantizer.quantize(x, plan))
                checks = {
                    "boosted_channels": torch.equal(plan.channel_bits == SETTINGS["promote_bit"], mask),
                    "key_reconstruction": torch.equal(decoded, expected),
                    "input_unchanged": torch.equal(x, before),
                }
                values = tensor(kind, 300, dtype, device, seed=907)
                expected_v = kitty.fake_quant_groupwise_lastdim(
                    values, SETTINGS["group_size"], SETTINGS["vbits"]
                )
                decoded_v = ours.value_quantizer.dequantize(ours.value_quantizer.quantize(values))
                checks["value_reconstruction"] = torch.equal(decoded_v, expected_v)
                if not all(checks.values()):
                    raise AssertionError(f"Kitty codec mismatch: {dtype}/{ratio}/{kind}: {checks}")
                cases.append({"dtype": str(dtype), "ratio": ratio, "input": kind, **checks})
    return cases


def authors_steps(kitty, k, v, prompt):
    cache = authors_cache(kitty)
    steps = [cache.update(k[..., :prompt, :], v[..., :prompt, :], 0)]
    for t in range(prompt, k.shape[-2]):
        steps.append(cache.update(k[..., t : t + 1, :], v[..., t : t + 1, :], 0))
    return steps


def skylight_steps(k, v, prompt):
    ours = skylight_kitty(SETTINGS["promote_ratio"])
    meta = {}
    steps = [
        ours.process(0, k[..., :prompt, :], v[..., :prompt, :], meta,
                     num_new_tokens=prompt, phase="prefill")
    ]
    for t in range(prompt + 1, k.shape[-2] + 1):
        steps.append(ours.process(0, k[..., :t, :], v[..., :t, :], meta, num_new_tokens=1))
    return steps


def cache_cases(kitty, device):
    cases = []
    for dtype in DTYPES:
        for after_sink, decode in CACHE_CASES:
            prompt = SINK + after_sink
            k = tensor("outlier", prompt + decode, dtype, device, seed=after_sink)
            v = tensor("random", prompt + decode, dtype, device, seed=after_sink + 1)
            expected = authors_steps(kitty, k, v, prompt)
            actual = skylight_steps(k, v, prompt)
            if len(actual) != len(expected):
                raise AssertionError("Different number of cache steps")
            for step, ((ek, ev), (ak, av)) in enumerate(zip(expected, actual)):
                if not (torch.equal(ak, ek) and torch.equal(av, ev)):
                    raise AssertionError(
                        f"Kitty cache mismatch: {dtype}, prompt {prompt}, step {step}"
                    )
            cases.append({"dtype": str(dtype), "prompt": prompt, "steps": len(actual),
                          "identical_steps": len(actual)})
        # The documented boundary: two full pages after the sinks.
        prompt = SINK + 2 * PAGE
        k = tensor("outlier", prompt + 20, dtype, device, seed=7)
        v = tensor("random", prompt + 20, dtype, device, seed=8)
        expected = authors_steps(kitty, k, v, prompt)
        actual = skylight_steps(k, v, prompt)
        last_page = slice(SINK + PAGE, SINK + 2 * PAGE)
        page_differs = False
        for step, ((ek, ev), (ak, av)) in enumerate(zip(expected, actual)):
            outside = torch.ones(ak.shape[-2], dtype=torch.bool, device=device)
            outside[last_page] = False
            if not (torch.equal(av, ev) and torch.equal(ak[..., outside, :], ek[..., outside, :])):
                raise AssertionError(f"Kitty boundary case differs outside the last page: {dtype}, step {step}")
            # Step 0 returns exact K (PostQuant). From step 1 on, ours keeps the
            # authors' FIRST quantization of that page (what they return at step 1).
            if step >= 1 and not torch.equal(
                ak[..., last_page, :], expected[1][0][..., last_page, :]
            ):
                raise AssertionError("Skylight's last prompt page is not its single quantization")
            page_differs |= not torch.equal(ak, ek)
        cases.append({"dtype": str(dtype), "prompt": prompt, "steps": len(actual),
                      "boundary_case": True, "only_last_prompt_page_differs": True,
                      "page_differs": page_differs})
    return cases


def verify(device="cpu"):
    kitty = load_kitty()
    codec = codec_cases(kitty, device)
    cache = cache_cases(kitty, device)
    return {
        "status": "passed",
        "upstream_revision": REVISION,
        "settings": dict(SETTINGS),
        "device": str(device),
        "codec_cases": codec,
        "cache_cases": cache,
        "case_count": len(codec) + len(cache),
        "scope": "Exact Kitty codec and cache-step parity on synthetic K/V; not full-model equality",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skylight-root", type=Path, default=Path("../skylight-research"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    add_skylight(args.skylight_root)
    device = "cuda:0" if args.device == "cuda" else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA node; use --device cpu for the CPU check")
    result = verify(device)
    if args.output:
        write_json(args.output, result)
    print(f"PASS: {result['case_count']} exact Kitty cases ({device})")


if __name__ == "__main__":
    main()

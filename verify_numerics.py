#!/usr/bin/env python3
"""Require exact upstream/Skylight integer-code, scale, zero-point and decode parity."""

import argparse
from pathlib import Path

import torch

from experiment import add_skylight, write_json
from reference.upstream import REVISION, load_upstream


def independent_codes(record):
    """Independent bit extraction; do not use the production unpacker."""
    packed = record.codes.to(torch.int64).flatten()
    index = (
        torch.arange(record.metadata["code_count"], device=record.device) * record.bits
    )
    byte, shift = index // 8, index % 8
    extended = torch.cat((packed, packed.new_zeros(1)))
    raw = ((extended[byte] >> shift) | (extended[byte + 1] << (8 - shift))) & (
        2**record.bits - 1
    )
    return raw.reshape(record.shape)


def verify(upstream, *, device="cpu"):
    from sparse_attention_hub.kv_quantization import KVQuantizer
    from sparse_attention_hub.kv_quantization.implementations.quarot_kv import (
        quarot_int_quantizer,
    )

    cases = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for mode in ("key_head", "value_group"):
            for kind in (
                "random",
                "zeros",
                "positive",
                "negative",
                "outlier",
                "constant",
            ):
                generator = torch.Generator(device=device).manual_seed(906)
                original = torch.randn(
                    2, 2, 5, 128, generator=generator, device=device
                ).to(dtype)
                if kind == "zeros":
                    original.zero_()
                elif kind == "positive":
                    original.abs_().add_(0.5)
                elif kind == "negative":
                    original.abs_().add_(0.5).neg_()
                elif kind == "outlier":
                    original[..., 1] *= 30
                elif kind == "constant":
                    original.fill_(0.625)
                # The same ROTATED tensor goes to both quantizers. This avoids
                # conflating codec correctness with different Hadamard kernels.
                x = upstream.fht.hadamard_transform(
                    original.float(), scale=128**-0.5
                ).to(dtype)
                batch, heads, tokens, channels = x.shape
                source = (
                    x.reshape(-1, channels)
                    if mode == "key_head"
                    else x.transpose(1, 2).reshape(batch, tokens, heads * channels)
                )
                quant = upstream.quant.ActQuantizer()
                quant.configure(
                    bits=4,
                    groupsize=-1 if mode == "key_head" else 128,
                    sym=False,
                    clip_ratio=0.95,
                )
                quant.find_params(source)
                codes, scales, zeros = quant.quantize(source)

                def layout(t):
                    if mode == "key_head":
                        return t.reshape_as(x)
                    return (
                        t.reshape(batch, tokens, heads, channels)
                        .transpose(1, 2)
                        .contiguous()
                    )

                codec = KVQuantizer.create_from_config(quarot_int_quantizer(mode))
                before = x.clone()
                encoded = codec.quantize(x)
                expected_parameters = [
                    layout(t).reshape(batch, heads, tokens, 1, 128)[..., :1]
                    for t in (scales, zeros)
                ]
                checks = {
                    "codes": torch.equal(independent_codes(encoded), layout(codes)),
                    "scales": encoded.scales.dtype == scales.dtype
                    and torch.equal(encoded.scales, expected_parameters[0]),
                    "zero_points": encoded.zero_points.dtype == zeros.dtype
                    and torch.equal(encoded.zero_points, expected_parameters[1]),
                    "reconstruction": torch.equal(
                        codec.dequantize(encoded), layout(quant(source))
                    ),
                    "input_unchanged": torch.equal(x, before),
                    "packed_bytes": encoded.codes.numel() == x.numel() // 2,
                }
                if not all(checks.values()):
                    raise AssertionError(
                        f"Exact parity failure: {dtype}/{mode}/{kind}: {checks}"
                    )
                cases.append(
                    {"dtype": str(dtype), "mode": mode, "input": kind, **checks}
                )
    return {
        "status": "passed",
        "upstream_revision": REVISION,
        "backend": upstream.backend,
        "hadamard_kernel": upstream.kernel,
        "device": str(device),
        "cases": cases,
        "case_count": len(cases),
        "scope": "Exact KV4 codec parity on identical rotated tensors; not full-model equality",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skylight-root", type=Path, default=Path("../skylight-research")
    )
    parser.add_argument(
        "--backend", choices=("cuda", "torch-cpu-oracle"), default="cuda"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    add_skylight(args.skylight_root)
    upstream = load_upstream(backend=args.backend)
    result = verify(upstream, device="cuda:0" if args.backend == "cuda" else "cpu")
    if args.output:
        write_json(args.output, result)
    print(f"PASS: {result['case_count']} exact codec cases ({args.backend})")


if __name__ == "__main__":
    main()

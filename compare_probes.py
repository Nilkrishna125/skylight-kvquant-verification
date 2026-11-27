#!/usr/bin/env python3
"""Report numerical differences on aligned teacher-forced model calls."""

import argparse
import json
from pathlib import Path

import torch

from experiment import write_json


def compare(left, right):
    paths = [Path(left), Path(right)]
    meta = [json.loads((p / "probe.json").read_text()) for p in paths]
    for key in (
        "protocol_sha256",
        "forced_ids",
        "inputs",
        "prompt",
        "gpu",
        "torch_build",
        "hadamard_kernel",
        "sdpa_policy",
    ):
        if meta[0][key] != meta[1][key]:
            raise ValueError(f"Unaligned teacher-forced probes: {key}")
    a, b = [
        torch.load(p / "logits.pt", map_location="cpu", weights_only=True)
        for p in paths
    ]
    if a.shape != b.shape or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid probe tensors")
    steps = []
    for index, (x, y) in enumerate(zip(a, b)):
        diff = (x - y).float()
        top = x.topk(2)
        steps.append(
            {
                "step": index,
                "max_abs_logit_error": diff.abs().max().item(),
                "rms_logit_error": diff.square().mean().sqrt().item(),
                "relative_l2": (diff.norm() / x.float().norm().clamp_min(1e-30)).item(),
                "same_greedy_id": x.argmax().item() == y.argmax().item(),
                "left_top_two_margin": (top.values[0] - top.values[1]).item(),
            }
        )
    return {
        "backends": [m["backend"] for m in meta],
        "steps": steps,
        "interpretation": "Diagnostic only: inspect controls before accepting KV4 quality results; no automatic reproduction claim",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))

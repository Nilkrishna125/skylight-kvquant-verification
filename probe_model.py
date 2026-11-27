#!/usr/bin/env python3
"""Collect real-model logits under IDENTICAL forced continuations in each backend.

Uses the existing adapter for all prefill/question/decode calls. The output hook
saves original logits, then substitutes an artificial one-hot logit vector ONLY
to force the next input ID. These are diagnostic forwards, not benchmark scores.
"""

import argparse
from pathlib import Path

from backends import build_adapter, configure_cuda
from experiment import BACKENDS, add_skylight, json_hash, prompt_record, write_json
from run_cwe import validate_protocol
from reference.upstream import load_upstream
from sdpa_policy import SDPA_POLICY


def collect(adapter, request, forced_ids):
    import torch

    logits, inputs = [], []

    def before(module, args, kwargs):
        kwargs["logits_to_keep"] = 1
        ids = kwargs.get("input_ids", args[0] if args else None)
        inputs.append(
            {
                "tokens": ids.shape[-1],
                "sha256": json_hash(ids[0].detach().cpu().tolist()),
            }
        )
        return args, kwargs

    def after(module, args, kwargs, output):
        if kwargs.get("past_key_values") is None:
            return  # context logits are unused by the existing adapter
        original = output.logits.detach().clone()
        if original.shape[:2] != (1, 1) or not torch.isfinite(original).all():
            raise RuntimeError("Invalid diagnostic logits")
        index = len(logits)
        logits.append(original[0, -1].float().cpu())
        if index >= len(forced_ids):
            raise RuntimeError("More decode calls than forced IDs")
        synthetic = torch.full_like(original, -float("inf"))
        synthetic[..., forced_ids[index]] = 0
        output.logits = synthetic

    hooks = [
        adapter.model.register_forward_pre_hook(before, with_kwargs=True),
        adapter.model.register_forward_hook(after, with_kwargs=True),
    ]
    try:
        adapter.process_request(request, {"max_new_tokens": len(forced_ids)}, {})
    finally:
        for hook in hooks:
            hook.remove()
    if len(logits) != len(forced_ids):
        raise RuntimeError("Forced probe stopped early")
    return torch.stack(logits), inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--protocol", type=Path, default=Path("protocols/cwe"))
    parser.add_argument(
        "--skylight-root", type=Path, default=Path("../skylight-research")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Probe output already exists")
    add_skylight(args.skylight_root)
    manifest = validate_protocol(args.protocol, args.skylight_root)
    configure_cuda(manifest["seed"])
    import torch
    from sparse_attention_hub.adapters.base import Request

    adapter, metadata = build_adapter(manifest, args.backend)
    request = Request(
        context="A notebook lists these codes: cedar 17, maple 29, birch 43. ",
        questions=["What code belongs to maple?"],
        answer_prefix="",
    )
    forced = adapter.tokenizer.encode(
        "The code for maple is 29. This is the answer.", add_special_tokens=False
    )[:8]
    eos = adapter.model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    if len(forced) != 8 or any(token in eos for token in forced):
        raise RuntimeError("Invalid fixed diagnostic continuation")
    logits, inputs = collect(adapter, request, forced)
    args.output.mkdir(parents=True)
    torch.save(logits, args.output / "logits.pt")
    write_json(
        args.output / "probe.json",
        {
            "backend": args.backend,
            "protocol_sha256": json_hash(manifest),
            "forced_ids": forced,
            "inputs": inputs,
            "prompt": prompt_record(
                adapter, request.context, request.questions, request.answer_prefix
            ),
            "greedy_ids_before_forcing": logits.argmax(-1).tolist(),
            "reference": metadata,
            "gpu": torch.cuda.get_device_name(0),
            "torch_build": torch.__version__,
            "sdpa_policy": SDPA_POLICY,
            "hadamard_kernel": load_upstream(backend="cuda").kernel,
        },
    )
    print(f"Saved teacher-forced diagnostic logits: {args.output}")


if __name__ == "__main__":
    main()

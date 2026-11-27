#!/usr/bin/env python3
"""Run ONE isolated backend against a frozen CWE protocol; never overwrite results."""

import argparse
import json
import time
from pathlib import Path

from experiment import (
    BACKENDS,
    MODEL_DTYPES,
    RULER32K_TASKS,
    GuardedAdapter,
    add_skylight,
    json_hash,
    project_state,
    source_state,
    versions,
    write_json,
)
from reference.upstream import REVISION, load_upstream, sha256, verify_sources
from backends import (
    build_adapter,
    check_density,
    configure_cuda,
    is_kitty,
    sparse_method,
    uses_kitty,
    sparse_description,
)
from pq_memory import description as pq_kmeans_description
from sdpa_policy import SDPA_DESCRIPTION, SDPA_POLICY


def selected_records(manifest, identifiers):
    records = []
    for record in manifest["records"]:
        indices = [
            i for i, name in enumerate(record["example_ids"]) if name in identifiers
        ]
        if indices:
            prompt = dict(record["prompt"])
            prompt["questions"] = [prompt["questions"][i] for i in indices]
            records.append(
                {
                    "example_ids": [record["example_ids"][i] for i in indices],
                    "prompt": prompt,
                }
            )
    return records


def validate_protocol(path, root):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["schema"] != 1 or manifest["upstream_revision"] != REVISION:
        raise RuntimeError("Unknown protocol/upstream revision")
    expected = {
        "kv_bits": 4,
        "group_size": 128,
        "clip_ratio": 0.95,
        "asymmetric": True,
        "fp32_had": False,
        "attention": "sdpa",
        "sdpa_policy": SDPA_POLICY,
        "dataset_id": "xAlg-AI/att-hub-ruler-32k",
        "seed": 42,
    }
    cap = manifest.get("max_new_tokens")
    if (
        any(manifest.get(k) != v for k, v in expected.items())
        or manifest.get("dtype") not in MODEL_DTYPES
        or manifest.get("subset") not in RULER32K_TASKS
        or type(cap) is not int
        or cap < 1
    ):
        raise RuntimeError("Protocol settings differ from this implemented experiment")
    verify_sources()
    if sha256(path / "dataset.parquet") != manifest["dataset_sha256"]:
        raise RuntimeError("Frozen dataset was modified")
    for name, expected in manifest["model_files"].items():
        if sha256(Path(manifest["model_path"]) / name) != expected:
            raise RuntimeError(f"Frozen model/tokenizer file was modified: {name}")
    if source_state(root) != manifest["skylight_source"]:
        raise RuntimeError(
            "Skylight code changed after freezing; create a new protocol/output directory"
        )
    if project_state() != manifest["project_source"]:
        raise RuntimeError(
            "Comparison code changed after freezing; create a new protocol/output directory"
        )
    if versions() != manifest["versions"]:
        raise RuntimeError("Package versions differ from the frozen protocol")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, choices=BACKENDS)
    parser.add_argument("--protocol", type=Path, default=Path("protocols/cwe"))
    parser.add_argument(
        "--skylight-root", type=Path, default=Path("../skylight-research")
    )
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--density",
        type=float,
        help="Attended fraction of keys (sink + local + top-k); sparse backends only",
    )
    args = parser.parse_args()
    try:
        check_density(args.backend, args.density)
    except ValueError as error:
        parser.error(str(error))
    if uses_kitty(args.backend):
        from reference.kitty import SETTINGS, verify_sources as verify_kitty_sources

        verify_kitty_sources()
    if args.output.exists():
        parser.error(
            "Output already exists; use a fresh directory (failed runs are not silently resumed)"
        )
    root = add_skylight(args.skylight_root)
    manifest = validate_protocol(args.protocol, root)
    if not 1 <= args.samples <= manifest["examples"]:
        parser.error("Invalid sample count")

    import pandas as pd
    import torch
    from benchmark.ruler32k import Ruler32K

    configure_cuda(manifest["seed"])
    frame = pd.read_parquet(args.protocol / "dataset.parquet").head(args.samples)
    records = selected_records(manifest, set(frame.example_id))

    class FrozenCWE(Ruler32K):
        def _load_datasets(self):
            return frame.copy()

    args.output.mkdir(parents=True)
    run = {
        "status": "started",
        "backend": args.backend,
        "protocol_sha256": json_hash(manifest),
        "dtype": manifest["dtype"],
        "task": manifest["subset"],
        "samples": args.samples,
        "example_ids": frame.example_id.tolist(),
        "versions": versions(),
        "torch_build": torch.__version__,
        "cuda_build": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "attention": SDPA_DESCRIPTION,
        "tf32": False,
        "source": manifest["skylight_source"],
        "sparse": sparse_description(args.backend, args.density),
        "question_feeding": "one token per call" if is_kitty(args.backend) else "one call",
        "hadamard_kernel": load_upstream(backend="cuda").kernel,
        "kitty": dict(SETTINGS) if uses_kitty(args.backend) else None,
        "pq_kmeans": pq_kmeans_description() if sparse_method(args.backend) == "pq" else None,
        "scope": "KV-only quality comparison; no packed-reference memory/speed claims",
    }
    write_json(args.output / "run.json", run)
    started = time.perf_counter()
    try:
        adapter, reference = build_adapter(manifest, args.backend, args.density)
        if reference is not None:
            run["reference"] = reference
        wrapped = GuardedAdapter(
            adapter,
            records,
            args.output / "token_trace.jsonl",
            manifest["max_new_tokens"],
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        benchmark_start = time.perf_counter()
        # build_adapter installs per-forward SDPA dispatch: Flash for prefill;
        # compatible fallback for cached HF masks. ResearchAttention stays intact.
        result = FrozenCWE(subsets_to_run=[manifest["subset"]]).run_benchmark(
            wrapped,
            str(args.output),
            generation_kwargs={"max_new_tokens": manifest["max_new_tokens"]},
            request_kwargs={"max_requests": args.samples},
        )
        if wrapped.index != len(records):
            raise RuntimeError("Benchmark did not execute every frozen context group")
        torch.cuda.synchronize()
        run.update(
            status="complete",
            benchmark_seconds=time.perf_counter() - benchmark_start,
            total_seconds=time.perf_counter() - started,
            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
            metrics=result,
        )
        # Measured peak includes native HF cache and Skylight shadow cache. It is
        # NOT a reference packed-cache compression ratio or bandwidth measurement.
        write_json(args.output / "run.json", run)
        print(json.dumps(run, indent=2, default=str), flush=True)
    except BaseException as error:
        run.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            total_seconds=time.perf_counter() - started,
        )
        write_json(args.output / "run.json", run)
        raise


if __name__ == "__main__":
    main()

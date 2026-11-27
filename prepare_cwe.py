#!/usr/bin/env python3
"""Freeze CWE data, tokenizer inputs, model files and source versions ONCE."""

import argparse
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from experiment import (
    MODEL_DTYPES,
    RULER32K_TASKS,
    SEPARATOR,
    add_skylight,
    json_hash,
    prompt_record,
    project_state,
    source_state,
    versions,
    write_json,
)
from reference.upstream import REVISION, sha256, verify_sources
from sdpa_policy import SDPA_POLICY


def check_dtype(dtype):
    if dtype not in MODEL_DTYPES:
        raise ValueError(f"Model dtype must be one of {MODEL_DTYPES}, got {dtype!r}")
    return dtype


def reuse_protocol(existing, destination, skylight_root, dtype=None):
    """Freeze current harness around identical previous data/model/input records.

    Preserve the old protocol, record its identity, and recheck all external
    inputs. This explicitly creates a NEW experiment after a harness change.
    ``dtype`` optionally changes ONLY the model dtype (None keeps the previous one).
    """
    existing, destination = Path(existing), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite a protocol: {destination}")
    manifest = json.loads((existing / "manifest.json").read_text())
    if manifest["schema"] != 1 or manifest["upstream_revision"] != REVISION:
        raise RuntimeError("Cannot reuse an unknown protocol")
    if (
        source_state(skylight_root) != manifest["skylight_source"]
        or versions() != manifest["versions"]
    ):
        raise RuntimeError(
            "Skylight/package versions changed; prepare a new experiment from source"
        )
    if sha256(existing / "dataset.parquet") != manifest["dataset_sha256"]:
        raise RuntimeError("Previous frozen dataset was modified")
    for name, expected in manifest["model_files"].items():
        if sha256(Path(manifest["model_path"]) / name) != expected:
            raise RuntimeError(f"Previous model/tokenizer changed: {name}")
    verify_sources()
    previous_hash = json_hash(manifest)
    manifest = dict(
        manifest,
        dtype=check_dtype(manifest.get("dtype", "float16") if dtype is None else dtype),
        project_source=project_state(),
        sdpa_policy=SDPA_POLICY,
        previous_protocol_sha256=previous_hash,
    )
    destination.mkdir(parents=True)
    shutil.copyfile(existing / "dataset.parquet", destination / "dataset.parquet")
    write_json(destination / "manifest.json", manifest)
    print(f"Created {destination} with identical frozen data, model and input hashes")
    return manifest


def freeze_protocol(
    frame, model_path, destination, skylight_root, model_id, dtype="float16", task="cwe"
):
    check_dtype(dtype)
    if task not in RULER32K_TASKS:
        raise ValueError(f"Unknown RULER-32K task: {task!r}")
    from transformers import AutoConfig, AutoTokenizer
    from sparse_attention_hub.adapters.huggingface import ModelAdapterHF

    model_path, destination = Path(model_path).resolve(), Path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite a frozen protocol: {destination}")
    config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
    if (
        config.model_type != "qwen3"
        or config.head_dim != 128
        or config.use_sliding_window
    ):
        raise ValueError("Requires Qwen3 with head_dim=128 and full-context attention")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    formatting = SimpleNamespace(tokenizer=tokenizer, random_separator=SEPARATOR)
    formatting._preprocess_context_and_questions = (
        lambda *args: ModelAdapterHF._preprocess_context_and_questions(
            formatting, *args
        )
    )
    frame = frame.copy().reset_index(drop=True)
    if len(frame) < 1 or set(frame.task) != {task}:
        raise ValueError(f"Expected nonempty {task}-only data")
    caps = set(frame.max_new_tokens)
    if len(caps) != 1:
        raise ValueError(f"Expected one generation cap for {task}, found {sorted(caps)}")
    max_new_tokens = int(caps.pop())
    if max_new_tokens < 1:
        raise ValueError("The generation cap must be positive")
    if "example_id" in frame:
        raise ValueError("Source unexpectedly already contains example_id")
    frame.insert(0, "example_id", [f"{task}-{index:03d}" for index in range(len(frame))])
    records = []
    for context, group in frame.groupby("context"):
        if SEPARATOR in context or group.answer_prefix.nunique(dropna=False) != 1:
            raise ValueError("Unexpected prompt grouping/separator collision")
        prompt = prompt_record(
            formatting, context, group.question.tolist(), group.answer_prefix.iloc[0]
        )
        if any(
            prompt["context_tokens"] + q["tokens"] + max_new_tokens
            > config.max_position_embeddings
            for q in prompt["questions"]
        ):
            raise ValueError("Input plus generation exceeds the model's position limit")
        records.append({"example_ids": group.example_id.tolist(), "prompt": prompt})
    # Hash complete model/tokenizer files once; every execution verifies them.
    names = sorted(
        p
        for p in model_path.iterdir()
        if p.is_file()
        and (
            p.suffix in (".json", ".safetensors", ".txt", ".model")
            or p.name == "merges.txt"
        )
    )
    if not any(p.suffix == ".safetensors" for p in names):
        raise ValueError("No safetensors weights found in the model snapshot")
    files = {p.name: sha256(p) for p in names}
    verify_sources()
    destination.mkdir(parents=True)
    dataset = destination / "dataset.parquet"
    frame.to_parquet(dataset, index=False)
    manifest = {
        "schema": 1,
        "model_id": model_id,
        "model_path": str(model_path),
        "model_snapshot": model_path.name,
        "model_files": files,
        "dataset_id": "xAlg-AI/att-hub-ruler-32k",
        "subset": task,
        "dataset_sha256": sha256(dataset),
        "examples": len(frame),
        "records": records,
        "max_new_tokens": max_new_tokens,
        "context_policy": "unchanged prepared corpus; report actual token lengths",
        "dtype": dtype,
        "kv_bits": 4,
        "group_size": 128,
        "clip_ratio": 0.95,
        "asymmetric": True,
        "fp32_had": False,
        "attention": "sdpa",
        "sdpa_policy": SDPA_POLICY,
        "seed": 42,
        "separator": SEPARATOR,
        "skylight_source": source_state(skylight_root),
        "project_source": project_state(),
        "versions": versions(),
        "upstream_revision": REVISION,
    }
    write_json(destination / "manifest.json", manifest)
    print(f"Frozen {len(frame)} CWE examples: {destination}")
    lengths = [r["prompt"]["context_tokens"] for r in records]
    print(
        f"Actual context tokens: {min(lengths)}..{max(lengths)} (preserved without truncation)"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skylight-root", type=Path, default=Path("../skylight-research")
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument(
        "--model-path", type=Path, help="Optional existing complete snapshot directory"
    )
    parser.add_argument("--output", type=Path, default=Path("protocols/cwe"))
    parser.add_argument(
        "--reuse-protocol",
        type=Path,
        help="Reuse exact frozen data/model after a harness change; requires a new output directory",
    )
    parser.add_argument(
        "--dtype",
        choices=MODEL_DTYPES,
        help="Model dtype; default float16, or the reused protocol's own dtype",
    )
    parser.add_argument(
        "--task",
        choices=RULER32K_TASKS,
        help="RULER-32K task to freeze (default cwe; fresh freezes only)",
    )
    args = parser.parse_args()
    root = add_skylight(args.skylight_root)
    if args.reuse_protocol is not None:
        if args.model_path is not None:
            parser.error("--model-path cannot be combined with --reuse-protocol")
        if args.task is not None:
            parser.error("--task cannot be combined with --reuse-protocol (it keeps its task)")
        reuse_protocol(args.reuse_protocol, args.output, root, dtype=args.dtype)
        return
    from benchmark.ruler32k import Ruler32K
    from huggingface_hub import snapshot_download

    model_path = args.model_path or snapshot_download(args.model, local_files_only=True)
    task = args.task or "cwe"
    frame = Ruler32K(subsets_to_run=[task])._load_datasets()
    if len(frame) != 200:
        raise RuntimeError(f"Expected all 200 {task} examples, found {len(frame)}")
    freeze_protocol(
        frame,
        model_path,
        args.output,
        root,
        args.model,
        dtype=args.dtype or "float16",
        task=task,
    )


if __name__ == "__main__":
    main()

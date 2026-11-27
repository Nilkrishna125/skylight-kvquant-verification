"""Shared experiment contract, provenance, and input guards."""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

from reference.upstream import ROOT, sha256

SEPARATOR = "skylightquarotcomparisonseparatorfrozen2026" * 3
BACKENDS = (
    "native",
    "skylight-fp16",
    "reference-fp16",
    "reference-kv4",
    "skylight-kv4",
    # Same QuaRotKVConfig with FAKE storage (store_codes=False): identical
    # reconstructed values, without unpacking all stored codes on every call.
    "skylight-kv4-fake",
    # Sparse attention (sink + local + top-k, see backends.SKYLIGHT_BACKENDS),
    # alone and combined with FAKE QuaRot KV4. They need --density.
    "skylight-oracle",
    "skylight-oracle-kv4-fake",
    "skylight-pq",
    "skylight-pq-kv4-fake",
    # Kitty 2-bit KV (12.5% boosted key channels): the authors' KittyKVCache
    # (reference/kitty.py) and Skylight's KittyConfig with FAKE storage. Both feed
    # the question one token per call.
    "reference-kitty",
    "skylight-kitty-fake",
    # Sparse + Kitty (Skylight only), question in one call like the sparse runs,
    # and the dense Kitty control fed the same way. Sparse ones need --density.
    "skylight-kitty-fake-batched",
    "skylight-oracle-kitty-fake",
    "skylight-pq-kitty-fake",
)
# RULER-32K subsets (Skylight's Ruler32K.all_datasets). One protocol per task;
# the task and its per-task generation cap are recorded in the manifest.
RULER32K_TASKS = (
    "cwe",
    "fwe",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multiquery",
    "niah_multivalue",
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "qa_1",
    "qa_2",
    "vt",
)
# Model weights/activations dtype, recorded in each protocol. Backend names keep
# their historical "fp16" suffix meaning "no KV quantization" (16-bit KV).
MODEL_DTYPES = ("float16", "bfloat16")


def add_skylight(root):
    root = Path(root).resolve()
    if not (root / "benchmark/ruler32k/ruler32k.py").is_file():
        raise ValueError(f"Not a Skylight source checkout: {root}")
    sys.path.insert(0, str(root))  # benchmark/ is not included in editable packaging.
    return root


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def json_hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def source_state(root):
    """Include current bytes, so uncommitted changes cannot masquerade as HEAD."""
    root = Path(root)
    names = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "--",
            "sparse_attention_hub",
            "benchmark",
            "pyproject.toml",
        ],
        text=True,
    ).splitlines()
    files = {name: sha256(root / name) for name in names if (root / name).is_file()}
    # Also catch untracked Python source which may change imports.
    for directory in ("sparse_attention_hub", "benchmark"):
        for file in (root / directory).rglob("*.py"):
            files[str(file.relative_to(root))] = sha256(file)
    return {
        "head": subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "files_sha256": json_hash(files),
    }


def project_state():
    files = {}
    for directory in (ROOT, ROOT / "reference"):
        for file in directory.glob("*.py"):
            files[str(file.relative_to(ROOT))] = sha256(file)
    return json_hash(files)


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in (
            "torch",
            "transformers",
            "tokenizers",
            "numpy",
            "pandas",
            "datasets",
            "accelerate",
        )
    }


def prompt_record(adapter, context, questions, answer_prefix):
    """Use the existing adapter's exact chat formatting and token segmentation."""
    context, questions = adapter._preprocess_context_and_questions(
        context, questions, answer_prefix
    )
    tokenizer = adapter.tokenizer
    context_ids = tokenizer.encode(
        context, add_special_tokens=tokenizer.chat_template is None
    )
    question_ids = [tokenizer.encode(q, add_special_tokens=False) for q in questions]
    if not context_ids or any(not q for q in question_ids):
        raise ValueError("Empty context/question token segment")
    return {
        "context_sha256": json_hash(context_ids),
        "context_tokens": len(context_ids),
        "questions": [{"sha256": json_hash(q), "tokens": len(q)} for q in question_ids],
    }


class GuardedAdapter:
    """Reuse ModelAdapterHF generation while verifying actual inputs and saving IDs.

    One inexpensive root-model hook, no cache reconstruction/error diagnostics.
    Benchmark groups equal contexts; both protocols and execution use that order.
    """

    def __init__(self, adapter, records, trace_path, max_new_tokens):
        self.adapter, self.records = adapter, records
        self.trace_path, self.max_new_tokens = Path(trace_path), max_new_tokens
        self.index = 0

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def process_request(self, request, generation_kwargs, request_kwargs):
        import torch

        actual = prompt_record(
            self.adapter, request.context, request.questions, request.answer_prefix
        )
        expected = self.records[self.index]
        if actual != expected["prompt"]:
            raise RuntimeError(f"Frozen prompt mismatch at context group {self.index}")
        if generation_kwargs.get("max_new_tokens") != self.max_new_tokens:
            raise RuntimeError("Generation cap drifted from the frozen protocol")
        calls = []
        question_index = -1
        phase = "prefill"
        # The question may arrive in one call or one token per call (Kitty
        # backends); either way the concatenated ids must equal the frozen ones.
        question_ids = []

        def before(module, args, kwargs):
            nonlocal question_index, phase
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None or ids.ndim != 2 or ids.shape[0] != 1:
                raise RuntimeError("Expected batch-one input_ids")
            target = None
            if kwargs.get("past_key_values") is None:
                question_index += 1
                phase = "prefill"
                target = actual["context_sha256"]
            elif phase == "prefill" or (
                phase == "question"
                and len(question_ids) < actual["questions"][question_index]["tokens"]
            ):
                if phase == "prefill":
                    question_ids.clear()
                phase = "question"
                question_ids.extend(ids[0].detach().cpu().tolist())
                expected = actual["questions"][question_index]
                if len(question_ids) > expected["tokens"]:
                    raise RuntimeError("Question input is longer than the frozen question")
                if len(question_ids) == expected["tokens"] and (
                    json_hash(question_ids) != expected["sha256"]
                ):
                    raise RuntimeError(
                        "Actual model question input differs from frozen input"
                    )
            else:
                phase = "decode"
                if ids.numel() != 1 or ids.item() != calls[-1]["next_token_id"]:
                    raise RuntimeError(
                        "Decode did not consume the previous greedy token"
                    )
            if (
                target is not None
                and json_hash(ids[0].detach().cpu().tolist()) != target
            ):
                raise RuntimeError(
                    f"Actual model {phase} input differs from frozen input"
                )
            # All model calls, INCLUDING context prefill, must allocate one logit row.
            kwargs["logits_to_keep"] = 1
            return args, kwargs

        def after(module, args, kwargs, output):
            logits = output.logits
            if logits.shape[:2] != (1, 1) or not torch.isfinite(logits).all():
                raise RuntimeError("Expected finite last-token-only logits")
            calls.append(
                {
                    "question_index": question_index,
                    "phase": phase,
                    "next_token_id": int(logits[0, -1].argmax().item()),
                }
            )

        pre = self.adapter.model.register_forward_pre_hook(before, with_kwargs=True)
        post = self.adapter.model.register_forward_hook(after, with_kwargs=True)
        try:
            response = self.adapter.process_request(
                request, generation_kwargs, request_kwargs
            )
        finally:
            pre.remove()
            post.remove()
        if question_index + 1 != len(request.questions):
            raise RuntimeError("Unexpected question/cache lifecycle")
        record = {
            "group": self.index,
            "example_ids": expected["example_ids"],
            "prompt": actual,
            "calls": calls,
            "responses": response.responses,
        }
        with self.trace_path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
        self.index += 1
        return response

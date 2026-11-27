import csv
import json

import pytest
import torch

from compare_probes import compare as compare_probes
from compare_results import compare
from experiment import write_json


def create_run(path, backend, answer="29", token=3):
    path.mkdir()
    write_json(
        path / "run.json",
        {
            "status": "complete",
            "backend": backend,
            "protocol_sha256": "same",
            "samples": 1,
            "example_ids": ["cwe-000"],
            "versions": {},
            "torch_build": "same",
            "cuda_build": "same",
            "gpu": "same",
            "attention": "same",
            "tf32": False,
            "source": "same",
            "hadamard_kernel": "same",
            "metrics": {"overall_score": 100},
        },
    )
    write_json(path / "metrics.json", {"overall_score": 100})
    with (path / "raw_results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, ["example_id", "context", "predicted_answer"])
        writer.writeheader()
        writer.writerow(
            {"example_id": "cwe-000", "context": "same", "predicted_answer": answer}
        )
    trace = {
        "example_ids": ["cwe-000"],
        "prompt": {"same": True},
        "calls": [
            {"phase": "prefill", "question_index": 0, "next_token_id": 5},
            {"phase": "question", "question_index": 0, "next_token_id": token},
        ],
    }
    (path / "token_trace.jsonl").write_text(json.dumps(trace) + "\n")


def test_same_score_does_not_hide_different_answers_or_tokens(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    create_run(a, "reference-kv4")
    create_run(b, "skylight-kv4", answer="Answer: 29", token=4)
    result = compare(a, b)
    assert result["scores"] == [100, 100]
    assert result["identical_answer_texts"] == result["identical_token_sequences"] == 0
    assert result["token_comparison"][0]["first_different_generation_step"] == 0


@pytest.mark.parametrize(
    "key,value",
    [
        ("status", "failed"),
        ("protocol_sha256", "different"),
        ("samples", 2),
        ("gpu", "other"),
    ],
)
def test_rejects_incompatible_or_incomplete_runs(tmp_path, key, value):
    a, b = tmp_path / "a", tmp_path / "b"
    create_run(a, "reference-kv4")
    create_run(b, "skylight-kv4")
    manifest = json.loads((b / "run.json").read_text())
    manifest[key] = value
    write_json(b / "run.json", manifest)
    with pytest.raises(ValueError):
        compare(a, b)


def test_probe_reports_logit_difference_and_rejects_different_inputs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    metadata = {
        key: "same"
        for key in (
            "protocol_sha256",
            "forced_ids",
            "inputs",
            "prompt",
            "gpu",
            "torch_build",
            "hadamard_kernel",
            "sdpa_policy",
        )
    }
    write_json(a / "probe.json", {**metadata, "backend": "native"})
    write_json(b / "probe.json", {**metadata, "backend": "reference-fp16"})
    torch.save(torch.tensor([[0.0, 1.0, 2.0]]), a / "logits.pt")
    torch.save(torch.tensor([[0.0, 1.0, 2.1]]), b / "logits.pt")
    report = compare_probes(a, b)
    assert report["steps"][0]["max_abs_logit_error"] == pytest.approx(0.1)
    assert report["steps"][0]["same_greedy_id"]
    write_json(
        b / "probe.json", {**metadata, "backend": "reference-fp16", "inputs": "changed"}
    )
    with pytest.raises(ValueError, match="Unaligned"):
        compare_probes(a, b)


def test_missing_token_trace_is_rejected_even_when_both_scores_match(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    create_run(a, "reference-kv4")
    create_run(b, "skylight-kv4")
    (a / "token_trace.jsonl").write_text("")
    (b / "token_trace.jsonl").write_text("")
    with pytest.raises(ValueError, match="does not cover"):
        compare(a, b)

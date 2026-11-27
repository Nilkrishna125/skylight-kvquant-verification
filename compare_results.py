#!/usr/bin/env python3
"""Compare completed, aligned runs. Agreement is evidence, not a reproduction verdict."""

import argparse
import csv
import json
from pathlib import Path

from experiment import write_json


def compare(left, right):
    left, right = Path(left), Path(right)
    runs = [json.loads((p / "run.json").read_text()) for p in (left, right)]
    for run in runs:
        if run["status"] != "complete":
            raise ValueError("Cannot compare an incomplete/failed run")
    for name in (
        "protocol_sha256",
        "samples",
        "example_ids",
        "versions",
        "torch_build",
        "cuda_build",
        "gpu",
        "attention",
        "tf32",
        "source",
        "hadamard_kernel",
    ):
        if runs[0][name] != runs[1][name]:
            raise ValueError(f"Comparison contract differs: {name}")
    tables, traces = [], []
    for directory in (left, right):
        with (directory / "raw_results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != runs[0]["samples"] or len(
            {row["example_id"] for row in rows}
        ) != len(rows):
            raise ValueError("Wrong/duplicate result rows")
        if [row["example_id"] for row in rows] != runs[0]["example_ids"]:
            raise ValueError("Result row order differs from the frozen run")
        tables.append(rows)
        traces.append(
            [
                json.loads(line)
                for line in (directory / "token_trace.jsonl").read_text().splitlines()
            ]
        )
        traced_ids = [name for trace in traces[-1] for name in trace["example_ids"]]
        if sorted(traced_ids) != sorted(runs[0]["example_ids"]):
            raise ValueError(
                "Token trace does not cover each frozen example exactly once"
            )
        for trace in traces[-1]:
            for question in range(len(trace["example_ids"])):
                phases = [
                    c["phase"]
                    for c in trace["calls"]
                    if c["question_index"] == question
                ]
                if phases[:2] != ["prefill", "question"] or any(
                    p != "decode" for p in phases[2:]
                ):
                    raise ValueError("Incomplete or invalid token trace lifecycle")
    if len(traces[0]) != len(traces[1]):
        raise ValueError("Different numbers of context groups")
    token_agreement = []
    for a, b in zip(*traces):
        if a["example_ids"] != b["example_ids"] or a["prompt"] != b["prompt"]:
            raise ValueError("Actual tokenized inputs differ")
        for question in range(len(a["example_ids"])):
            sequences = [
                [
                    c["next_token_id"]
                    for c in trace["calls"]
                    if c["question_index"] == question and c["phase"] != "prefill"
                ]
                for trace in (a, b)
            ]
            first_difference = next(
                (i for i, (x, y) in enumerate(zip(*sequences)) if x != y), None
            )
            if first_difference is None and len(sequences[0]) != len(sequences[1]):
                first_difference = min(map(len, sequences))
            token_agreement.append(
                {
                    "example_id": a["example_ids"][question],
                    "identical_token_ids": sequences[0] == sequences[1],
                    "first_different_generation_step": first_difference,
                }
            )
    differences = []
    for a, b in zip(*tables):
        for name in set(a) | set(b):
            if name != "predicted_answer" and a.get(name) != b.get(name):
                raise ValueError(f"Gold/input result column differs: {name}")
        if a["predicted_answer"] != b["predicted_answer"]:
            differences.append(
                {
                    "example_id": a["example_id"],
                    "left": a["predicted_answer"],
                    "right": b["predicted_answer"],
                }
            )
    metrics = [json.loads((p / "metrics.json").read_text()) for p in (left, right)]
    if any(m != r["metrics"] for m, r in zip(metrics, runs)):
        raise ValueError("Saved metrics differ from the completed run manifest")
    return {
        "backends": [run["backend"] for run in runs],
        "samples": runs[0]["samples"],
        "scores": [m["overall_score"] for m in metrics],
        "identical_answer_texts": runs[0]["samples"] - len(differences),
        "identical_token_sequences": sum(
            x["identical_token_ids"] for x in token_agreement
        ),
        "token_comparison": token_agreement,
        "answer_differences": differences,
        "interpretation": "Aligned quality comparison; exact scores alone do not prove method equivalence",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.left, args.right)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

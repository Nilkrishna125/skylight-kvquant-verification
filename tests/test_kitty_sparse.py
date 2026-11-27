"""Sparse + Kitty: Skylight's own maskers and KittyConfig, question in one call."""

import json

import pandas as pd
import pytest
import torch

from experiment import SEPARATOR, GuardedAdapter
from run_cwe import selected_records
from test_kitty import logits_per_call, long_frozen  # noqa: F401 (fixture)

# Context ~420 tokens > 128 sink + 128 local, so top-k really drops keys here.
DENSITY = 0.1  # 128 + 128 + ~9% of ~440 keys
SPARSE_KITTY = ("skylight-oracle-kitty-fake", "skylight-pq-kitty-fake")


def adapter(manifest, backend, copy_to=None):
    import shutil

    from sparse_attention_hub.adapters.huggingface import ModelAdapterHF

    from backends import is_kitty, skylight_config, sparse_method
    from sdpa_policy import install_sdpa_policy

    if copy_to is not None:  # ModelServer shares one model object per path
        shutil.copytree(manifest["model_path"], copy_to)
        manifest = dict(manifest, model_path=str(copy_to))
    density = DENSITY if sparse_method(backend) else None
    result = ModelAdapterHF(
        manifest["model_path"],
        skylight_config(backend, density),
        device="cpu",
        model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "sdpa",
                      "local_files_only": True},
        tokenizer_kwargs={"local_files_only": True},
    )
    result.random_separator = SEPARATOR
    result.hybrid = is_kitty(backend)
    install_sdpa_policy(result.model)
    return result


@pytest.mark.parametrize("backend, sparse_only", [
    ("skylight-oracle-kitty-fake", "skylight-oracle"),
    ("skylight-pq-kitty-fake", "skylight-pq"),
])
def test_sparse_kitty_is_the_sparse_config_plus_the_unmodified_kitty_preset(backend, sparse_only):
    from backends import is_kitty, skylight_config, sparse_description, uses_kitty

    config = skylight_config(backend, 0.05)
    assert config.masker_configs == skylight_config(sparse_only, 0.05).masker_configs
    assert config.kv_quantization_config == skylight_config("skylight-kitty-fake").kv_quantization_config
    assert uses_kitty(backend) and not is_kitty(backend)  # question in one call
    assert sparse_description(backend, 0.05)["selection_keys"] == "dequantized Kitty 2-bit"


def test_batched_kitty_control_differs_from_kitty_only_in_question_feeding():
    from backends import is_kitty, skylight_config, uses_kitty

    assert skylight_config("skylight-kitty-fake-batched") == skylight_config("skylight-kitty-fake")
    assert uses_kitty("skylight-kitty-fake-batched") and not is_kitty("skylight-kitty-fake-batched")
    assert is_kitty("skylight-kitty-fake") and uses_kitty("reference-kitty")
    assert not uses_kitty("skylight-oracle-kv4-fake") and not uses_kitty("native")


@pytest.mark.parametrize("backend", SPARSE_KITTY)
def test_sparsity_and_kitty_both_change_the_logits(long_frozen, backend):  # noqa: F811
    from sparse_attention_hub.adapters.base import Request

    destination, manifest, _ = long_frozen
    frame = pd.read_parquet(destination / "dataset.parquet")
    request = Request(context=frame.context[0], questions=[frame.question[0]], answer_prefix="")
    base = destination.parent
    sparse_only = backend.replace("-kitty-fake", "")
    both, _ = logits_per_call(adapter(manifest, backend, base / "m-both"), request)
    sparse, _ = logits_per_call(adapter(manifest, sparse_only, base / "m-sparse"), request)
    kitty, _ = logits_per_call(
        adapter(manifest, "skylight-kitty-fake-batched", base / "m-kitty"), request)
    dense, _ = logits_per_call(adapter(manifest, "native", base / "m-dense"), request)
    # Calls: prefill, the whole question, then decode steps (no token-by-token question).
    assert both.shape == sparse.shape == kitty.shape
    calls = min(len(both), len(dense))
    # Prefill is dense and unquantized in every backend: same first logits.
    torch.testing.assert_close(both[0], dense[0])
    for other in (sparse, kitty, dense):
        assert (both[1:calls] - other[1:calls]).abs().max() > 1e-4


@pytest.mark.parametrize("backend", SPARSE_KITTY + ("skylight-kitty-fake-batched",))
def test_pipeline_feeds_the_question_in_one_call(long_frozen, tmp_path, backend):  # noqa: F811
    from benchmark.ruler32k import Ruler32K

    destination, manifest, _ = long_frozen
    frame = pd.read_parquet(destination / "dataset.parquet")
    records = selected_records(manifest, set(frame.example_id))
    wrapped = GuardedAdapter(adapter(manifest, backend), records, tmp_path / "t.jsonl", 12)

    class Frozen(Ruler32K):
        def _load_datasets(self):
            return frame.copy()

    metrics = Frozen(subsets_to_run=["cwe"]).run_benchmark(
        wrapped, str(tmp_path / "results"), {"max_new_tokens": 12}, {"max_requests": 3}
    )
    assert metrics["summary"]["total_samples"] == 3 and wrapped.index == len(records)
    for line in (tmp_path / "t.jsonl").read_text().splitlines():
        row = json.loads(line)
        for q in range(len(row["prompt"]["questions"])):
            phases = [c["phase"] for c in row["calls"] if c["question_index"] == q]
            assert phases[:2] == ["prefill", "question"]
            assert set(phases[2:]) <= {"decode"}

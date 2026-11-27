import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from experiment import SEPARATOR, GuardedAdapter, json_hash, write_json
from prepare_cwe import freeze_protocol, reuse_protocol
from run_cwe import selected_records, validate_protocol


@pytest.fixture
def frozen(tmp_path, tiny_model):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model_path = tmp_path / "model"
    tiny_model.save_pretrained(model_path)
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        **{f"word{i}": i for i in range(2, 127)},
        "[EOS]": 127,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    fast.chat_template = "{{ bos_token or '' }}{% for m in messages %}{{ m['content'] }}{% endfor %} answer:"
    fast.save_pretrained(model_path)
    frame = pd.DataFrame(
        {
            "context": ["word2 word3 ", "word4 word5 ", "word2 word3 "],
            "question": ["word6?", "word7?", "word8?"],
            "answer_prefix": [""] * 3,
            "answer": [["word6"], ["word7"], ["word8"]],
            "task": ["cwe"] * 3,
            "max_new_tokens": [120] * 3,
            "context_length": [32768] * 3,
        }
    )
    from conftest import SKYLIGHT_ROOT as root
    destination = tmp_path / "protocol"
    manifest = freeze_protocol(
        frame, model_path, destination, root, "local-test-fixture"
    )
    return destination, manifest, root


def adapter_for(manifest, backend):
    from sparse_attention_hub.adapters.huggingface import ModelAdapterHF
    from backends import skylight_config, sparse_method
    from reference.qwen3_kv import install_reference

    # Same config builder as the GPU runs. The tiny prompts are shorter than the
    # sink/local windows, so maskers fall back to full attention here; the
    # masker tests below exercise real token dropping.
    density = 0.1 if sparse_method(backend) else None
    config = skylight_config(backend, density)
    adapter = ModelAdapterHF(
        manifest["model_path"],
        config,
        device="cpu",
        model_kwargs={
            "torch_dtype": torch.float32,
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        tokenizer_kwargs={"local_files_only": True},
    )
    adapter.random_separator = SEPARATOR
    if backend.startswith("reference"):
        install_reference(
            adapter.model,
            bits=4 if backend.endswith("kv4") else 16,
            backend="torch-cpu-oracle",
        )
    from sdpa_policy import install_sdpa_policy

    install_sdpa_policy(adapter.model)
    return adapter


@pytest.mark.parametrize(
    "backend",
    [
        "native",
        "reference-fp16",
        "reference-kv4",
        "skylight-fp16",
        "skylight-kv4",
        "skylight-kv4-fake",
        "skylight-oracle",
        "skylight-oracle-kv4-fake",
        "skylight-pq",
        "skylight-pq-kv4-fake",
    ],
)
@pytest.mark.parametrize("sample_count", [2, 3])
def test_real_shared_benchmark_pipeline_and_prompt_guards(
    frozen, tmp_path, backend, sample_count
):
    from benchmark.ruler32k import Ruler32K

    destination, manifest, root = frozen
    assert validate_protocol(destination, root) == manifest
    frame = pd.read_parquet(destination / "dataset.parquet")
    # The 2-example pilot selects prefixes BEFORE context grouping, exactly as
    # the existing benchmark does. The full protocol includes a repeated context.
    selected = frame.head(sample_count)
    records = selected_records(manifest, set(selected.example_id))
    adapter = adapter_for(manifest, backend)
    wrapped = GuardedAdapter(adapter, records, tmp_path / "trace.jsonl", 120)

    class FrozenCWE(Ruler32K):
        def _load_datasets(self):
            return frame.copy()

    metrics = FrozenCWE(subsets_to_run=["cwe"]).run_benchmark(
        wrapped,
        str(tmp_path / "results"),
        {"max_new_tokens": 120},
        {"max_requests": sample_count},
    )
    assert metrics["summary"]["total_samples"] == sample_count
    assert wrapped.index == len(records)
    trace = [
        json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()
    ]
    assert [r["prompt"] for r in trace] == [r["prompt"] for r in records]
    assert {call["phase"] for row in trace for call in row["calls"]} >= {
        "prefill",
        "question",
    }


def test_protocol_refuses_changed_data_and_weights(frozen):
    destination, manifest, root = frozen
    path = destination / "dataset.parquet"
    original = path.read_bytes()
    path.write_bytes(original + b"modified")
    with pytest.raises(RuntimeError, match="dataset was modified"):
        validate_protocol(destination, root)
    path.write_bytes(original)
    weights = Path(manifest["model_path"]) / "model.safetensors"
    with weights.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(RuntimeError, match="model/tokenizer file was modified"):
        validate_protocol(destination, root)


def test_refreezing_keeps_exact_data_and_model_and_records_previous_protocol(
    frozen, tmp_path
):
    from reference.upstream import sha256
    from sdpa_policy import SDPA_POLICY

    destination, manifest, root = frozen
    # Simulate the previous Flash-only harness's manifest, including its old
    # source identity. Refreezing is explicit; the previous file is preserved.
    manifest = dict(manifest, project_source="previous-flash-only-harness")
    manifest.pop("sdpa_policy", None)
    write_json(destination / "manifest.json", manifest)
    next_path = tmp_path / "protocol-v2"
    updated = reuse_protocol(destination, next_path, root)
    assert updated["previous_protocol_sha256"] == json_hash(manifest)
    assert updated["sdpa_policy"] == SDPA_POLICY
    assert updated["records"] == manifest["records"]
    assert updated["model_files"] == manifest["model_files"]
    assert sha256(next_path / "dataset.parquet") == manifest["dataset_sha256"]
    assert validate_protocol(next_path, root) == updated
    assert json.loads((destination / "manifest.json").read_text()) == manifest


def test_refreezing_can_change_only_the_model_dtype(frozen, tmp_path):
    destination, manifest, root = frozen
    assert manifest["dtype"] == "float16"
    bf16 = reuse_protocol(destination, tmp_path / "protocol-bf16", root, dtype="bfloat16")
    assert bf16["dtype"] == "bfloat16"
    assert bf16["previous_protocol_sha256"] == json_hash(manifest)
    for key in ("records", "model_files", "dataset_sha256", "kv_bits", "group_size"):
        assert bf16[key] == manifest[key]
    assert validate_protocol(tmp_path / "protocol-bf16", root) == bf16
    # Without --dtype the previous protocol's dtype is kept, also when chained.
    chained = reuse_protocol(tmp_path / "protocol-bf16", tmp_path / "protocol-bf16-b", root)
    assert chained["dtype"] == "bfloat16"
    with pytest.raises(ValueError, match="Model dtype"):
        reuse_protocol(destination, tmp_path / "protocol-fp32", root, dtype="float32")
    assert not (tmp_path / "protocol-fp32").exists()


def test_any_ruler_task_freezes_with_its_own_generation_cap(frozen, tmp_path):
    destination, manifest, root = frozen
    frame = pd.read_parquet(destination / "dataset.parquet").drop(columns="example_id")
    frame["task"] = "qa_1"
    frame["max_new_tokens"] = 32
    qa = freeze_protocol(
        frame, manifest["model_path"], tmp_path / "qa", root, "local", task="qa_1"
    )
    assert qa["subset"] == "qa_1" and qa["max_new_tokens"] == 32
    assert pd.read_parquet(tmp_path / "qa" / "dataset.parquet").example_id[0] == "qa_1-000"
    assert validate_protocol(tmp_path / "qa", root) == qa

    mixed = frame.copy()
    mixed.loc[0, "max_new_tokens"] = 40
    with pytest.raises(ValueError, match="one generation cap"):
        freeze_protocol(mixed, manifest["model_path"], tmp_path / "x", root, "l", task="qa_1")
    with pytest.raises(ValueError, match="qa_2-only"):
        freeze_protocol(frame, manifest["model_path"], tmp_path / "y", root, "l", task="qa_2")
    with pytest.raises(ValueError, match="Unknown RULER-32K task"):
        freeze_protocol(frame, manifest["model_path"], tmp_path / "z", root, "l", task="qa_9")


def test_protocol_rejects_unknown_task_or_cap(frozen):
    destination, manifest, root = frozen
    for bad in ({"subset": "unknown"}, {"max_new_tokens": 0}, {"max_new_tokens": "120"}):
        write_json(destination / "manifest.json", dict(manifest, **bad))
        with pytest.raises(RuntimeError, match="Protocol settings differ"):
            validate_protocol(destination, root)


def test_protocol_rejects_unsupported_model_dtype(frozen):
    destination, manifest, root = frozen
    write_json(destination / "manifest.json", dict(manifest, dtype="float32"))
    with pytest.raises(RuntimeError, match="Protocol settings differ"):
        validate_protocol(destination, root)


def test_backend_selection_rejects_unsupported_dtype(frozen):
    from backends import build_adapter

    _, manifest, _ = frozen
    with pytest.raises(ValueError, match="model dtype"):
        build_adapter(dict(manifest, dtype="float32"), "native")


def test_probe_forces_identical_inputs_and_preserves_original_logits(frozen):
    from sparse_attention_hub.adapters.base import Request
    from probe_model import collect

    _, manifest, _ = frozen
    adapter = adapter_for(manifest, "native")
    request = Request(context="word2 word3 ", questions=["word4?"], answer_prefix="")
    forced = [10, 11, 12, 13]
    logits, inputs = collect(adapter, request, forced)
    assert logits.shape == (4, 128) and torch.isfinite(logits).all()
    assert len(inputs) == 5
    assert [x["sha256"] for x in inputs[-3:]] == [json_hash([i]) for i in forced[:3]]


def test_guard_rejects_prompt_drift(frozen, tmp_path):
    from sparse_attention_hub.adapters.base import Request

    _, manifest, _ = frozen
    adapter = adapter_for(manifest, "native")
    wrapped = GuardedAdapter(
        adapter, manifest["records"], tmp_path / "trace.jsonl", 120
    )
    with pytest.raises(RuntimeError, match="Frozen prompt mismatch"):
        wrapped.process_request(
            Request(context="changed", questions=["word4?"], answer_prefix=""),
            {"max_new_tokens": 120},
            {},
        )


def test_reference_generation_does_not_use_skylight_quantization_or_attention(
    frozen, monkeypatch
):
    from sparse_attention_hub.adapters.base import Request
    from sparse_attention_hub.kv_quantization import KVQuantizer
    from sparse_attention_hub.sparse_attention.research_attention.base import (
        ResearchAttention,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Reference path called a Skylight quantizer/attention implementation"
        )

    monkeypatch.setattr(KVQuantizer, "create_from_config", forbidden)
    monkeypatch.setattr(ResearchAttention, "custom_attention", forbidden)
    _, manifest, _ = frozen
    adapter = adapter_for(manifest, "reference-kv4")
    response = adapter.process_request(
        Request(context="word2 word3 ", questions=["word4?"], answer_prefix=""),
        {"max_new_tokens": 4},
        {},
    )
    assert len(response.responses) == 1


def test_every_backend_has_a_builder():
    from backends import SKYLIGHT_BACKENDS
    from experiment import BACKENDS

    skylight = {b for b in BACKENDS if b.startswith("skylight")}
    assert skylight == set(SKYLIGHT_BACKENDS)


@pytest.mark.parametrize(
    "backend, maskers, quantized",
    [
        ("skylight-oracle", ["SinkMaskerConfig", "LocalMaskerConfig", "OracleTopKConfig"], False),
        ("skylight-oracle-kv4-fake", ["SinkMaskerConfig", "LocalMaskerConfig", "OracleTopKConfig"], True),
        ("skylight-pq", ["SinkMaskerConfig", "LocalMaskerConfig", "PQCacheConfig"], False),
        ("skylight-pq-kv4-fake", ["SinkMaskerConfig", "LocalMaskerConfig", "PQCacheConfig"], True),
    ],
)
def test_sparse_backend_configs(backend, maskers, quantized):
    from backends import sparse_description, skylight_config

    config = skylight_config(backend, 0.1)
    assert [type(m).__name__ for m in config.masker_configs] == maskers
    sink, local, top = config.masker_configs
    assert sink.sink_size == 128 and local.window_size == 128
    assert top.heavy_size == pytest.approx(0.1 - 256 / 32768)
    if backend.startswith("skylight-pq"):
        assert (top.pq_group_factor, top.pq_bits, top.kmeans_iter, top.init_offset) == (2, 6, 10, 128)
    q = config.kv_quantization_config
    assert (q is not None) == quantized
    if quantized:
        assert q.store_codes is False
    # Sparse-only and sparse+KV4 differ ONLY in quantization.
    other = skylight_config(backend.replace("-kv4-fake", "") if quantized else backend + "-kv4-fake", 0.1)
    assert other.masker_configs == config.masker_configs
    assert sparse_description(backend, 0.1)["heavy_size"] == top.heavy_size


def test_density_is_required_exactly_for_sparse_backends():
    from backends import check_density

    for bad in (None, 0.0, 1.0, 1.5, 256 / 32768):
        with pytest.raises(ValueError):
            check_density("skylight-oracle", bad)
    for dense in ("native", "skylight-fp16", "skylight-kv4-fake", "reference-kv4"):
        assert check_density(dense, None) is None
        with pytest.raises(ValueError, match="only to sparse"):
            check_density(dense, 0.1)


@pytest.mark.parametrize("method", ["oracle", "pq"])
def test_maskers_keep_exactly_sink_local_and_top_k(method):
    from backends import skylight_config
    from sparse_attention_hub.sparse_attention.research_attention import (
        ResearchAttention,
    )
    from sparse_attention_hub.sparse_attention.utils.mask import Mask

    torch.manual_seed(0)
    keys_len, sink, local, density = 4096, 16, 16, 0.1
    config = skylight_config(f"skylight-{method}", density, sink=sink, local=local)
    attention = ResearchAttention.create_from_config(config)
    queries = torch.randn(1, 4, 1, 128)
    keys = torch.randn(1, 2, keys_len, 128)
    values = torch.randn(1, 2, keys_len, 128)
    mask = Mask.create_empty_mask((1, 4, 1, keys_len), dtype=torch.float32, device="cpu")
    meta = {}
    for masker in attention.maskers:
        mask = masker.add_mask(
            keys=keys, queries=queries, values=values, attention_mask=None,
            scaling=128 ** -0.5, dropout=0.0, sparse_meta_data=meta,
            previous_mask=mask, layer_idx=0,
        )
    dense = mask.get_dense_mask()
    heavy = int((density - (sink + local) / 32768) * keys_len)
    kept = (dense != 0).sum(-1)
    assert torch.all(kept == sink + local + heavy), kept
    assert torch.all(dense[..., :sink] != 0) and torch.all(dense[..., -local:] != 0)
    if method == "oracle":
        # The top-k part is exactly the highest q.k scores outside sink/local.
        scores = queries @ keys.repeat_interleave(2, dim=1).transpose(-1, -2)
        scores[..., :sink] = scores[..., -local:] = float("-inf")
        best = scores.topk(heavy, dim=-1).indices
        assert torch.all(dense.gather(-1, best) != 0)

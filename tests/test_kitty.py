"""Kitty backends: the authors' cache behind the HF shim vs Skylight's KittyConfig."""

import json

import pandas as pd
import pytest
import torch

from experiment import SEPARATOR, GuardedAdapter
from prepare_cwe import freeze_protocol
from run_cwe import selected_records, validate_protocol

CONTEXT_WORDS = 420  # > 32 sinks + 2 pages + buffer, so pages are quantized and boosted


@pytest.fixture
def long_frozen(tmp_path, tiny_model):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    model_path = tmp_path / "model"
    tiny_model.save_pretrained(model_path)
    vocab = {"[PAD]": 0, "[UNK]": 1, **{f"word{i}": i for i in range(2, 127)}, "[EOS]": 127}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    fast.chat_template = "{{ bos_token or '' }}{% for m in messages %}{{ m['content'] }}{% endfor %} answer:"
    fast.save_pretrained(model_path)
    generator = torch.Generator().manual_seed(3)

    def text(n):
        return " ".join(f"word{int(i)}" for i in torch.randint(2, 127, (n,), generator=generator)) + " "

    first, second = text(CONTEXT_WORDS), text(CONTEXT_WORDS + 37)
    frame = pd.DataFrame(
        {
            "context": [first, second, first],
            "question": [text(9), text(14), text(5)],
            "answer_prefix": [""] * 3,
            "answer": [["word6"], ["word7"], ["word8"]],
            "task": ["cwe"] * 3,
            "max_new_tokens": [12] * 3,
            "context_length": [32768] * 3,
        }
    )
    from conftest import SKYLIGHT_ROOT as root
    manifest = freeze_protocol(frame, model_path, tmp_path / "protocol", root, "local-test-fixture")
    return tmp_path / "protocol", manifest, root


def kitty_adapter(manifest, backend, copy_to=None):
    """The same pieces build_adapter uses, on CPU in FP32.

    Skylight's ModelServer shares one model object per path; ``copy_to`` gives
    this adapter its own copy (the GPU runs use one backend per process).
    """
    import shutil

    from sparse_attention_hub.adapters.huggingface import ModelAdapterHF

    if copy_to is not None:
        shutil.copytree(manifest["model_path"], copy_to)
        manifest = dict(manifest, model_path=str(copy_to))

    from backends import is_kitty, skylight_config
    from reference.kitty import install_kitty_reference
    from sdpa_policy import install_sdpa_policy

    adapter = ModelAdapterHF(
        manifest["model_path"],
        skylight_config(backend),
        device="cpu",
        model_kwargs={"torch_dtype": torch.float32, "attn_implementation": "sdpa",
                      "local_files_only": True},
        tokenizer_kwargs={"local_files_only": True},
    )
    adapter.random_separator = SEPARATOR
    adapter.hybrid = is_kitty(backend)
    if backend == "reference-kitty":
        install_kitty_reference(adapter.model)
    install_sdpa_policy(adapter.model)
    return adapter


def logits_per_call(adapter, request, max_new_tokens=12):
    rows = []
    hook = adapter.model.register_forward_hook(
        lambda module, args, output: rows.append(output.logits[0, -1].detach().clone())
    )
    try:
        response = adapter.process_request(request, {"max_new_tokens": max_new_tokens}, {})
    finally:
        hook.remove()
    return torch.stack(rows), response.responses


def test_skylight_side_is_the_unmodified_kitty_preset():
    from sparse_attention_hub.kv_quantization import KittyConfig

    from backends import kitty_skylight_config, skylight_config

    assert kitty_skylight_config() == KittyConfig(store_codes=False) == KittyConfig()
    config = skylight_config("skylight-kitty-fake")
    assert config.masker_configs == [] and config.kv_quantization_config == KittyConfig()


def test_authors_and_skylight_kitty_agree_on_a_real_model(long_frozen):
    """Prefill, question token by token, greedy decode: same logits at every call."""
    from sparse_attention_hub.adapters.base import Request

    destination, manifest, _ = long_frozen
    frame = pd.read_parquet(destination / "dataset.parquet")
    request = Request(context=frame.context[0], questions=[frame.question[0]], answer_prefix="")
    base = destination.parent
    reference, ref_text = logits_per_call(
        kitty_adapter(manifest, "reference-kitty", base / "m-ref"), request)
    ours, our_text = logits_per_call(
        kitty_adapter(manifest, "skylight-kitty-fake", base / "m-sky"), request)
    native, _ = logits_per_call(kitty_adapter(manifest, "native", base / "m-nat"), request)
    assert ref_text == our_text
    assert reference.shape == ours.shape
    torch.testing.assert_close(ours, reference, atol=2e-5, rtol=1e-4)
    # Quantization is really active: 2-bit K/V moves the logits clearly.
    calls = min(len(native), len(reference))
    assert (reference[1:calls] - native[1:calls]).abs().max() > 1e-3


@pytest.mark.parametrize("backend", ["reference-kitty", "skylight-kitty-fake"])
def test_kitty_pipeline_feeds_the_question_one_token_per_call(long_frozen, tmp_path, backend):
    from benchmark.ruler32k import Ruler32K

    destination, manifest, root = long_frozen
    assert validate_protocol(destination, root) == manifest
    frame = pd.read_parquet(destination / "dataset.parquet")
    records = selected_records(manifest, set(frame.example_id))
    wrapped = GuardedAdapter(kitty_adapter(manifest, backend), records, tmp_path / "t.jsonl", 12)

    class Frozen(Ruler32K):
        def _load_datasets(self):
            return frame.copy()

    metrics = Frozen(subsets_to_run=["cwe"]).run_benchmark(
        wrapped, str(tmp_path / "results"), {"max_new_tokens": 12}, {"max_requests": 3}
    )
    assert metrics["summary"]["total_samples"] == 3 and wrapped.index == len(records)
    trace = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    for row in trace:
        for q, prompt in enumerate(row["prompt"]["questions"]):
            phases = [c["phase"] for c in row["calls"] if c["question_index"] == q]
            assert phases[0] == "prefill"
            assert phases[1 : 1 + prompt["tokens"]] == ["question"] * prompt["tokens"]
            assert set(phases[1 + prompt["tokens"] :]) <= {"decode"}


def test_guard_rejects_a_changed_token_by_token_question(long_frozen, tmp_path):
    from sparse_attention_hub.adapters.base import Request

    _, manifest, _ = long_frozen
    frame = pd.read_parquet(long_frozen[0] / "dataset.parquet")
    records = selected_records(manifest, {frame.example_id[1]})
    adapter = kitty_adapter(manifest, "reference-kitty")
    wrapped = GuardedAdapter(adapter, records, tmp_path / "t.jsonl", 12)
    original = adapter.tokenizer.encode

    def tampered(text, **kwargs):
        # Change the last question token only inside the adapter (tensor encode),
        # after the guard has checked the prompt record: the model then receives a
        # different question one token at a time.
        ids = original(text, **kwargs)
        if kwargs.get("return_tensors") == "pt" and ids.shape[-1] < 50:
            ids = torch.cat([ids[..., :-1], ids[..., -1:] % 120 + 3], dim=-1)
        return ids

    request = Request(context=frame.context[1], questions=[frame.question[1]], answer_prefix="")
    adapter.tokenizer.encode = tampered
    with pytest.raises(RuntimeError, match="question input differs"):
        wrapped.process_request(request, {"max_new_tokens": 12}, {})


def test_reference_kitty_does_not_use_skylight_quantization_or_attention(long_frozen, monkeypatch):
    from sparse_attention_hub.adapters.base import Request
    from sparse_attention_hub.kv_quantization import KVQuantizer
    from sparse_attention_hub.sparse_attention.research_attention.base import ResearchAttention

    def forbidden(*args, **kwargs):
        raise AssertionError("Reference path called a Skylight quantizer/attention")

    monkeypatch.setattr(KVQuantizer, "create_from_config", forbidden)
    monkeypatch.setattr(ResearchAttention, "custom_attention", forbidden)
    _, manifest, _ = long_frozen
    frame = pd.read_parquet(long_frozen[0] / "dataset.parquet")
    adapter = kitty_adapter(manifest, "reference-kitty")
    response = adapter.process_request(
        Request(context=frame.context[0], questions=[frame.question[0]], answer_prefix=""),
        {"max_new_tokens": 4}, {},
    )
    assert len(response.responses) == 1


def test_shim_refuses_multi_token_updates_after_prefill():
    from reference.kitty import load_kitty, make_cache_class

    cache = make_cache_class()(1, load_kitty())
    k = torch.randn(1, 2, 300, 128)
    cache.update(k[..., :200, :], k[..., :200, :], 0)
    assert cache.get_seq_length() == 200
    assert cache.get_mask_sizes(torch.arange(200, 201), 0) == (201, 0)
    cache.update(k[..., 200:201, :], k[..., 200:201, :], 0)
    assert cache.get_seq_length() == 201
    with pytest.raises(RuntimeError, match="one token per call"):
        cache.update(k[..., 201:205, :], k[..., 201:205, :], 0)


def test_shim_returns_exactly_what_the_authors_cache_returns():
    from reference.kitty import authors_cache, load_kitty, make_cache_class

    kitty = load_kitty()
    shim, plain = make_cache_class()(1, kitty), authors_cache(kitty)
    k, v = torch.randn(1, 2, 460, 128).half(), torch.randn(1, 2, 460, 128).half()
    for start, end in [(0, 300)] + [(t, t + 1) for t in range(300, 460)]:
        a = shim.update(k[..., start:end, :], v[..., start:end, :], 0)
        b = plain.update(k[..., start:end, :], v[..., start:end, :], 0)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_reference_sources_are_pinned(tmp_path):
    import shutil
    import subprocess

    from reference.kitty import ROOT, verify_sources

    verify_sources()
    copy = tmp_path / "Kitty"
    shutil.copytree(ROOT / "upstream-kitty/Kitty", copy, symlinks=True)
    (copy / "src/kitty_sim/utils_quant.py").write_text("changed")
    with pytest.raises(RuntimeError, match="source changed"):
        verify_sources(copy)
    subprocess.run(["git", "-C", str(copy), "checkout", "-q", "--", "."], check=True)
    verify_sources(copy)


def test_gpu_check_passes_on_cpu():
    from verify_kitty import verify

    result = verify("cpu")
    assert result["status"] == "passed" and result["case_count"] == 36

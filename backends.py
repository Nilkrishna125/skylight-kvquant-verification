"""Construct exactly one model backend in this interpreter."""

# Skylight backends: (sparse method or None, KV quantization or None).
# "packed"/"fake" are QuaRot KV4 storages; "kitty-fake" is Kitty (FAKE storage).
SKYLIGHT_BACKENDS = {
    "skylight-fp16": (None, None),
    "skylight-kv4": (None, "packed"),
    "skylight-kv4-fake": (None, "fake"),
    "skylight-oracle": ("oracle", None),
    "skylight-oracle-kv4-fake": ("oracle", "fake"),
    "skylight-pq": ("pq", None),
    "skylight-pq-kv4-fake": ("pq", "fake"),
    "skylight-kitty-fake": (None, "kitty-fake"),
    # Sparse + Kitty (Skylight only; the authors' Kitty has no sparse attention).
    # These feed the question in ONE call, like the sparse runs they are paired
    # with; "skylight-kitty-fake-batched" is the dense Kitty control fed the same way.
    "skylight-kitty-fake-batched": (None, "kitty-fake"),
    "skylight-oracle-kitty-fake": ("oracle", "kitty-fake"),
    "skylight-pq-kitty-fake": ("pq", "kitty-fake"),
}
# Kitty backends feed the question one token per call (the adapter's existing
# hybrid path): the authors' cache quantizes correctly only for single-token
# updates after prefill, and both sides must see the same sequence of updates.
KITTY_BACKENDS = ("reference-kitty", "skylight-kitty-fake")


def is_kitty(backend):
    """Question one token per call (the two backends compared with the authors' code)."""
    return backend in KITTY_BACKENDS


def uses_kitty(backend):
    """Any backend whose KV cache is Kitty-quantized (token-by-token or not)."""
    return backend == "reference-kitty" or SKYLIGHT_BACKENDS.get(backend, (None, None))[1] == "kitty-fake"


def kitty_skylight_config(store_codes=False):
    """Skylight's own KittyConfig preset with the reference's SETTINGS (unmodified recipe)."""
    from sparse_attention_hub.kv_quantization import KittyConfig

    from reference.kitty import SETTINGS

    if SETTINGS["kbits"] != SETTINGS["vbits"] or SETTINGS["channel_selection"] != 1:
        raise ValueError("Kitty settings outside this experiment")
    if SETTINGS["promote_bit"] != 4:
        raise ValueError("Skylight's Kitty preset boosts to 4 bits")
    return KittyConfig.with_settings(
        boost_fraction=SETTINGS["promote_ratio"],
        bits=SETTINGS["kbits"],
        sink_length=SETTINGS["sink_length"],
        buffer_length=SETTINGS["buffer_length"],
        group_size=SETTINGS["group_size"],
        channel_selection="magnitude",
        store_codes=store_codes,
    )
# Sparse settings follow Skylight's own builders (benchmark/raytune/config_builders/
# oracle_topk.py, pqcache.py) and vAttention's RULER-32K setup: 128 sink + 128 local
# tokens, and top-k fills the rest of the density budget at the 32K reference length.
SPARSE_SINK = 128
SPARSE_LOCAL = 128
SPARSE_REFERENCE_LENGTH = 32768
# PQCache paper's LongBench setting (m=2 sub-spaces, b=6 bits); sink tokens not clustered.
PQ_SETTINGS = {
    "pq_group_factor": 2,
    "pq_bits": 6,
    "kmeans_iter": 10,
    "metric": "euclidean",
}


def sparse_method(backend):
    return SKYLIGHT_BACKENDS.get(backend, (None, None))[0]


def check_density(backend, density, sink=SPARSE_SINK, local=SPARSE_LOCAL):
    """Sparse backends need a density in (0, 1); all others must not get one."""
    if sparse_method(backend) is None:
        if density is not None:
            raise ValueError(f"--density applies only to sparse backends, not {backend}")
        return None
    if density is None or not 0 < density < 1:
        raise ValueError(f"{backend} needs --density in (0, 1), got {density!r}")
    heavy = density - (sink + local) / SPARSE_REFERENCE_LENGTH
    if heavy <= 0:
        raise ValueError(f"Density {density} leaves no top-k budget after sink + local")
    return heavy


def sparse_description(backend, density, sink=SPARSE_SINK, local=SPARSE_LOCAL):
    """What run.json records about the sparse attention (None for dense backends)."""
    method = sparse_method(backend)
    heavy = check_density(backend, density, sink, local)
    if method is None:
        return None
    description = {
        "method": method,
        "density": density,
        "sink_size": sink,
        "local_window": local,
        "heavy_size": heavy,
        "reference_length": SPARSE_REFERENCE_LENGTH,
        "selection_keys": {None: "unquantized", "kitty-fake": "dequantized Kitty 2-bit"}.get(
            SKYLIGHT_BACKENDS[backend][1], "dequantized KV4"
        ),
        "prefill": "dense (sparsity applies to question and generated tokens)",
    }
    if method == "pq":
        description["pq"] = dict(PQ_SETTINGS, init_offset=sink)
    return description


def skylight_config(backend, density=None, sink=SPARSE_SINK, local=SPARSE_LOCAL):
    """ResearchAttentionConfig for a Skylight backend; None for the others."""
    if not backend.startswith("skylight"):
        return None
    if backend not in SKYLIGHT_BACKENDS:
        raise ValueError(f"Unknown Skylight backend: {backend}")
    from sparse_attention_hub.kv_quantization import QuaRotKVConfig
    from sparse_attention_hub.sparse_attention.research_attention import (
        ResearchAttentionConfig,
    )
    from sparse_attention_hub.sparse_attention.research_attention.maskers.fixed import (
        LocalMaskerConfig,
        OracleTopKConfig,
        PQCacheConfig,
        SinkMaskerConfig,
    )

    method, storage = SKYLIGHT_BACKENDS[backend]
    heavy = check_density(backend, density, sink, local)
    maskers = []
    if method is not None:
        maskers = [SinkMaskerConfig(sink_size=sink), LocalMaskerConfig(window_size=local)]
        if method == "oracle":
            maskers.append(OracleTopKConfig(heavy_size=heavy))
        else:
            maskers.append(PQCacheConfig(heavy_size=heavy, init_offset=sink, **PQ_SETTINGS))
    quantization = None
    if storage == "kitty-fake":
        quantization = kitty_skylight_config(store_codes=False)
    elif storage is not None:
        quantization = QuaRotKVConfig(store_codes=storage == "packed")
    return ResearchAttentionConfig(
        masker_configs=maskers, kv_quantization_config=quantization
    )


def build_adapter(manifest, backend, density=None):
    import torch
    from sparse_attention_hub.adapters.huggingface import ModelAdapterHF

    from experiment import MODEL_DTYPES

    if manifest["dtype"] not in MODEL_DTYPES:
        raise ValueError(f"Unsupported protocol model dtype: {manifest['dtype']}")
    config = skylight_config(backend, density)
    adapter = ModelAdapterHF(
        model_name=manifest["model_path"],
        sparse_attention_config=config,
        model_kwargs={
            "torch_dtype": getattr(torch, manifest["dtype"]),
            "attn_implementation": "sdpa",
            "local_files_only": True,
        },
        tokenizer_kwargs={"local_files_only": True},
        device="cuda:0",
    )
    adapter.random_separator = manifest["separator"]
    adapter.model.eval()
    if is_kitty(backend):
        adapter.hybrid = True  # question one token per call (see KITTY_BACKENDS)
    if sparse_method(backend) == "pq":
        # Fix B: bounded-memory k-means distance (bit-exact; see pq_memory.py).
        from pq_memory import install_chunked_kmeans

        install_chunked_kmeans()
    reference = None
    if backend == "reference-kitty":
        from reference.kitty import install_kitty_reference

        reference = install_kitty_reference(adapter.model)
    elif backend.startswith("reference"):
        from reference.qwen3_kv import install_reference

        reference = install_reference(
            adapter.model,
            bits=4 if backend == "reference-kv4" else 16,
            backend="cuda",
            fp32_had=manifest["fp32_had"],
        )
    from sdpa_policy import install_sdpa_policy

    install_sdpa_policy(adapter.model)
    return adapter, reference


def configure_cuda(seed):
    import random
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Requires a CUDA compute node; CPU tests are separate")
    if torch.__version__ != "2.8.0+cu128":
        raise RuntimeError(f"Expected Torch 2.8.0+cu128, found {torch.__version__}")
    torch.manual_seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

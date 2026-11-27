"""The authors' Kitty KV cache (Summer-Summer/Kitty), run unchanged inside HF 4.57.1.

No numerical function is rewritten. ``build_promote_mask``,
``fake_quant_groupwise_lastdim``, ``KittyKVCacheConfig`` and ``KittyKVCache`` are
executed from the pinned, hash-checked checkout. Their file imports transformers'
old ``CacheConfig`` and list-based ``DynamicCache`` (the authors used a 4.53.2
fork), which 4.57.1 no longer has. Two stand-ins replace exactly those names: a
name string and two lists, the only base-class state ``KittyKVCache`` touches.

``AuthorsKittyCache`` is the HF ``Cache`` the model sees. Its ``update`` calls the
authors' ``KittyKVCache.update`` and returns its tensors unchanged; the per-layer
bookkeeping only reports sequence lengths (positions and masks) from the authors'
stored tensors, without copying them.

The authors' decode branch assumes ONE new token per call (as in ``generate``):
a page is quantized only when ``(length - sink - buffer) % buffer == 1``. Callers
must therefore feed the question one token at a time; ``update`` enforces it.
"""

import ast
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/Summer-Summer/Kitty"
REVISION = "dfd2c07b407d6b407179359207c612ab631f3ed1"
HASHES = {
    "src/kitty_sim/utils_quant.py": "6bb6df3bbfb702793cff79d712f908f7dee89ada66d3bffc399718b218bfc27a",
    "src/kitty_sim/kitty_simulate.py": "c63d8bff512594a7bd5412b8c201e8a706b2757abbfabd8a95436b9f343ee133",
}
# Paper defaults (arXiv 2511.18643, Fig. 1 and Table 3): S=32, R=G=128, K2V2,
# 12.5% of key channels per page boosted to INT4, magnitude-based selection.
SETTINGS = {
    "sink_length": 32,
    "buffer_length": 128,
    "group_size": 128,
    "kbits": 2,
    "vbits": 2,
    "promote_ratio": 0.125,
    "promote_bit": 4,
    "channel_selection": 1,
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources(root=None):
    root = Path(root or ROOT / "upstream-kitty/Kitty").resolve()
    head = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REVISION:
        raise RuntimeError(f"Kitty upstream must be at {REVISION}, found {head}")
    for name, expected in HASHES.items():
        if _sha256(root / name) != expected:
            raise RuntimeError(f"Kitty upstream source changed: {name}")
    return root


class _CacheConfig:
    """Stand-in for the removed transformers CacheConfig: stores the name only."""

    def __init__(self, cache_implementation):
        self.cache_implementation = cache_implementation


class _ListDynamicCache:
    """Stand-in for the list-based DynamicCache that KittyKVCache subclasses."""

    def __init__(self):
        self.key_cache = []
        self.value_cache = []


def _definitions(path, wanted, namespace):
    nodes = [
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in wanted
    ]
    if {node.name for node in nodes} != set(wanted):
        raise RuntimeError(f"Missing Kitty upstream definitions in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)


def load_kitty(root=None):
    """The authors' functions and classes, exactly as published at REVISION."""
    root = verify_sources(root)
    namespace = {"torch": torch, "Optional": Optional, "Any": Any}
    _definitions(
        root / "src/kitty_sim/utils_quant.py",
        {"build_promote_mask", "fake_quant_groupwise_lastdim"},
        namespace,
    )
    namespace.update(
        dataclass=dataclass, CacheConfig=_CacheConfig, DynamicCache=_ListDynamicCache
    )
    _definitions(
        root / "src/kitty_sim/kitty_simulate.py",
        {"KittyKVCacheConfig", "KittyKVCache"},
        namespace,
    )
    return SimpleNamespace(
        build_promote_mask=namespace["build_promote_mask"],
        fake_quant_groupwise_lastdim=namespace["fake_quant_groupwise_lastdim"],
        KittyKVCacheConfig=namespace["KittyKVCacheConfig"],
        KittyKVCache=namespace["KittyKVCache"],
        root=root,
    )


def authors_cache(kitty, settings=SETTINGS):
    """The cache ``get_kvcache_kitty`` builds (KIVI-style values, PostQuant on)."""
    return kitty.KittyKVCache(
        kitty.KittyKVCacheConfig(
            **settings, VCache_BitDecoding=False, PostQuant=True
        )
    )


def make_cache_class():
    from transformers.cache_utils import Cache, CacheLayerMixin

    class AuthorsLayer(CacheLayerMixin):
        """Length bookkeeping over the authors' stored tensors; stores nothing itself."""

        is_sliding = False

        def lazy_initialization(self, key_states):
            self.is_initialized = True

        def update(self, key_states, value_states, cache_kwargs=None):
            raise RuntimeError("AuthorsKittyCache.update owns all cache updates")

        def get_mask_sizes(self, cache_position):
            return self.get_seq_length() + cache_position.shape[0], 0

        def get_seq_length(self):
            return 0 if self.keys is None else self.keys.shape[-2]

        def get_max_cache_shape(self):
            return -1

    class AuthorsKittyCache(Cache):
        def __init__(self, num_layers, kitty, settings=SETTINGS):
            super().__init__(layers=[AuthorsLayer() for _ in range(num_layers)])
            self.authors = authors_cache(kitty, settings)

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            stored = len(self.authors.key_cache)
            if layer_idx < stored and key_states.shape[-2] != 1:
                raise RuntimeError(
                    "The authors' Kitty cache takes one token per call after prefill; "
                    "feed the question token by token"
                )
            keys, values = self.authors.update(
                key_states, value_states, layer_idx, cache_kwargs
            )
            layer = self.layers[layer_idx]
            layer.keys = self.authors.key_cache[layer_idx]
            layer.values = self.authors.value_cache[layer_idx]
            layer.is_initialized = True
            return keys, values

    return AuthorsKittyCache


@torch.no_grad()
def install_kitty_reference(model, settings=SETTINGS):
    """Give every new request (past_key_values=None) a fresh authors' Kitty cache.

    A pre-hook on the inner decoder supplies the cache exactly where HF would
    create its DynamicCache. Model weights and attention are untouched.
    """
    import transformers

    if transformers.__version__ != "4.57.1":
        raise RuntimeError("The Kitty cache adapter is verified for Transformers 4.57.1 only")
    if getattr(model.config, "model_type", None) != "qwen3":
        raise ValueError("This adapter supports Qwen3 only")
    if getattr(model, "_kitty_reference_installed", False):
        raise RuntimeError("Kitty reference already installed; use a fresh model/process")
    if getattr(model.config, "sliding_window", None) and model.config.use_sliding_window:
        raise ValueError("This experiment requires full-context attention")
    kitty = load_kitty()
    cache_class = make_cache_class()
    num_layers = model.config.num_hidden_layers
    decoder = model.model

    def supply_cache(module, args, kwargs):
        use_cache = kwargs.get("use_cache")
        if use_cache is None:
            use_cache = model.config.use_cache
        if kwargs.get("past_key_values") is None and use_cache:
            kwargs["past_key_values"] = cache_class(num_layers, kitty, settings)
        return args, kwargs

    decoder.register_forward_pre_hook(supply_cache, with_kwargs=True)
    model._kitty_reference_installed = True
    return {
        "repository": REPOSITORY,
        "revision": REVISION,
        "files_sha256": dict(HASHES),
        "settings": dict(settings, VCache_BitDecoding=False, PostQuant=True),
        "question_feeding": "one token per call",
        "adapter": "authors' KittyKVCache.update unchanged behind a 4.57.1 Cache shim",
    }

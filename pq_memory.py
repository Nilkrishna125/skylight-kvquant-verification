"""Fix B: bounded-memory k-means distances for Skylight's PQCache (Skylight untouched).

Skylight's ``kmeans_batched`` calls ``pq_utils.pairwise_distance_batched``, which
materializes ``(X[:, :, None] - C[:, None]) ** 2`` as one ``[b, n, k, d]`` FP32
tensor, twice (the difference and its square). For Qwen3-4B at 32K (b = 16
head-subspaces, n ≈ 32K keys, k = 64 centroids, d = 64) that is 2 × ~8.6 GB per
k-means step, which made PQ+KV4 run out of memory on CWE.

``chunked_pairwise_distance`` computes the SAME expression, element for element,
over slices of the key axis and writes each slice of the ``[b, n, k]`` result.
Every output value is a sum over the same ``d`` products as before, so the result
is expected to be bit-identical; ``verify_pq_kmeans.py`` checks this with
``torch.equal`` on the GPU before every PQ job. The centroid update, the
initialization and the masker are Skylight's own code, unchanged.

``install_chunked_kmeans`` swaps only the module attribute that ``kmeans_batched``
looks up at call time. Nothing else in Skylight is replaced.
"""

import torch

# Elements per temporary [b, chunk, k, d] FP32 tensor: 2**28 floats = 1 GiB.
CHUNK_ELEMENTS = 1 << 28
_ORIGINAL = {}


def _pq_utils():
    from sparse_attention_hub.sparse_attention.research_attention.maskers.fixed.implementations.utils import (
        pq_utils,
    )

    return pq_utils


def original_pairwise_distance():
    """Skylight's own function, whether or not the chunked one is installed."""
    return _ORIGINAL.get("pairwise_distance_batched") or _pq_utils().pairwise_distance_batched


def chunked_pairwise_distance(
    data1, data2, device=torch.device("cpu"), tqdm_flag=False, chunk_elements=None
):
    """Same signature and result as Skylight's ``pairwise_distance_batched``."""
    if tqdm_flag:
        print(f"device is: {device}")
    data1, data2 = data1.to(device), data2.to(device)
    b, n, d = data1.shape
    k = data2.shape[1]
    per_key = max(1, b * k * d)
    step = max(1, (chunk_elements or CHUNK_ELEMENTS) // per_key)
    if n <= step:  # one chunk: exactly the original expression
        return ((data1.unsqueeze(2) - data2.unsqueeze(1)) ** 2.0).sum(dim=-1)
    B = data2.unsqueeze(1)
    out = None
    for start in range(0, n, step):
        part = ((data1[:, start : start + step].unsqueeze(2) - B) ** 2.0).sum(dim=-1)
        if out is None:
            out = part.new_empty((b, n, k))
        out[:, start : start + step] = part
    return out


def install_chunked_kmeans():
    """Route Skylight's k-means distance through the chunked version (idempotent)."""
    pq_utils = _pq_utils()
    if pq_utils.pairwise_distance_batched is not chunked_pairwise_distance:
        _ORIGINAL.setdefault("pairwise_distance_batched", pq_utils.pairwise_distance_batched)
        pq_utils.pairwise_distance_batched = chunked_pairwise_distance
    return description()


def uninstall_chunked_kmeans():
    if "pairwise_distance_batched" in _ORIGINAL:
        _pq_utils().pairwise_distance_batched = _ORIGINAL["pairwise_distance_batched"]


def description():
    return {
        "kmeans_distance": "chunked over keys (pq_memory.py); same arithmetic as Skylight's "
        "pairwise_distance_batched, bit-exactness checked by verify_pq_kmeans.py",
        "chunk_elements": CHUNK_ELEMENTS,
        "centroid_update": "Skylight's own (unchanged)",
    }

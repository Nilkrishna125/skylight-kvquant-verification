#!/usr/bin/env python3
"""Require the chunked k-means distance (Fix B) to be bit-identical to Skylight's.

1. Distance: ``chunked_pairwise_distance`` vs Skylight's ``pairwise_distance_batched``
   on FP32 inputs, with several chunk sizes (including ones that do not divide n).
2. Full k-means: Skylight's ``kmeans_batched_pytorch`` (what PQCache calls) with the
   original distance vs with the chunked one installed, same RNG seed, BF16 keys
   in the real PQ shape (16 head-subspaces × n keys × 64 dims, 64 centroids,
   10 iterations). Codes and centroids must be ``torch.equal``.

On CUDA the full k-means case uses n = 44,800 keys: the CWE OOM asked for
10.88 GiB = 16 × ~44.6K keys × 64 × 64 FP32, so RULER-32K contexts reach ~44.6K
Qwen tokens. The original needs ~22 GB for it, so this runs before the model loads.
"""

import argparse
from pathlib import Path

import torch

from experiment import add_skylight, write_json

SUBSPACES, SUB_DIM, CENTROIDS, ITERATIONS = 16, 64, 64, 10


def _keys(n, device, seed, dtype=torch.bfloat16):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(SUBSPACES, n, SUB_DIM, generator=generator, device=device)
    x[..., [3, 17]] *= 8.0  # outlier dims, as in real keys
    return x.to(dtype)


def distance_cases(device):
    import pq_memory

    original = pq_memory.original_pairwise_distance()
    cases = []
    for n, k, chunk in ((1000, 64, 64 * 64 * 16 * 7), (4097, 64, 1 << 20), (300, 5, 1)):
        x = _keys(n, device, seed=n).float()
        c = _keys(k, device, seed=k + 1).float()
        expected = original(x, c, device=device)
        actual = pq_memory.chunked_pairwise_distance(x, c, device=device, chunk_elements=chunk)
        equal = torch.equal(actual, expected) and actual.dtype == expected.dtype
        if not equal:
            raise AssertionError(f"Chunked distance differs: n={n}, k={k}, chunk={chunk}")
        cases.append({"n": n, "k": k, "chunk_elements": chunk, "identical": True})
    return cases


def kmeans_cases(device, n):
    import pq_memory

    pq_utils = pq_memory._pq_utils()
    keys = _keys(n, device, seed=906)
    results, peaks = [], []
    for chunked in (False, True):
        pq_memory.uninstall_chunked_kmeans()
        if chunked:
            pq_memory.install_chunked_kmeans()
        torch.manual_seed(0)
        if device != "cpu":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        centroids, codes = pq_utils.kmeans_batched_pytorch(keys, CENTROIDS, ITERATIONS)
        if device != "cpu":
            torch.cuda.synchronize()
            peaks.append((torch.cuda.max_memory_allocated() - before) / 2**30)
        results.append((centroids.clone(), codes.clone()))
        del centroids, codes
    pq_memory.uninstall_chunked_kmeans()
    (c0, k0), (c1, k1) = results
    if not (torch.equal(c0, c1) and torch.equal(k0, k1)):
        raise AssertionError(f"Chunked k-means differs from Skylight's (n={n})")
    case = {"n_keys": n, "subspaces": SUBSPACES, "dims": SUB_DIM, "centroids": CENTROIDS,
            "iterations": ITERATIONS, "codes_identical": True, "centroids_identical": True}
    if peaks:
        case.update(peak_extra_gib_original=round(peaks[0], 2), peak_extra_gib_chunked=round(peaks[1], 2))
    return [case]


def verify(device="cpu", n=None):
    n = n or (44800 if device != "cpu" else 3000)
    distance = distance_cases(device)
    kmeans = kmeans_cases(device, n)
    return {
        "status": "passed",
        "device": str(device),
        "distance_cases": distance,
        "kmeans_cases": kmeans,
        "case_count": len(distance) + len(kmeans),
        "scope": "Chunked k-means distance vs Skylight's original; bit-exact (torch.equal)",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skylight-root", type=Path, default=Path("../skylight-research"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    add_skylight(args.skylight_root)
    device = "cuda:0" if args.device == "cuda" else "cpu"
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requires a CUDA node; use --device cpu for the CPU check")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    result = verify(device)
    if args.output:
        write_json(args.output, result)
    extra = result["kmeans_cases"][0]
    memory = ""
    if "peak_extra_gib_original" in extra:
        memory = (f"; k-means peak {extra['peak_extra_gib_original']} GiB -> "
                  f"{extra['peak_extra_gib_chunked']} GiB")
    print(f"PASS: {result['case_count']} bit-exact chunked k-means cases ({device}){memory}")


if __name__ == "__main__":
    main()

# Results

Qwen3-4B-Instruct-2507 · RULER-32K (13 tasks; contexts 29.7K–44.7K tokens) · BF16 ·
NVIDIA L40S · TF32 off · greedy decoding. Skylight `d9eb7ab`; the logits of every
benchmarked setup are identical on the KV-quantization PR branch (checked on CPU).
Scores are RULER's per-sample `string_match_all` (QA: `string_match_part`), 0–100.

Differences are **paired** (same input, two runs), with a 95% paired-bootstrap CI
(20,000 resamples). A CI that contains 0 is not distinguishable from noise. With 20
samples per task, one QA/NIAH sample is 5 points. Every run passed its GPU parity check
and every input matched native token for token. Per-task tables, every comparison and
the run log are in [summary/results.xlsx](summary/results.xlsx).

Names: `<code> <KV cache>`. Native = HF model without Skylight; Authors = the official
code; Skylight = ours; Oracle / PQ = Skylight sparse attention at the stated density
(sink 128 + local 128 + top-k; prefill dense).

## 1. QuaRot KV4: ours vs the authors' code

| 200 per task (2,600 samples) | mean |
|---|---|
| Native BF16 | 92.34 |
| Authors QuaRot-KV4 | 91.95 |
| Skylight QuaRot-KV4 | 92.27 |

| Comparison | Δ | 95% CI |
|---|---|---|
| **Skylight − Authors** | **+0.33** | [−0.20, +0.84] |
| QuaRot cost, Authors (vs Native) | −0.39 | [−0.94, +0.15] |
| QuaRot cost, Skylight (vs Native) | −0.07 | [−0.63, +0.51] |

The codec itself is bit-exact with the authors' quantizer (codes, scales, zero points,
reconstruction; 36 cases on every GPU job). CWE with 200 samples, BF16: QuaRot costs
−1.90 (Authors) and −2.30 (Skylight) points.

## 2. Kitty KV2: ours vs the authors' code

| Comparison | n | Δ | 95% CI |
|---|---|---|---|
| **Skylight − Authors, 200/task** | 2,400 (12 tasks) | **+0.18** | [−0.10, +0.47] |
| Kitty cost, Authors (vs Native), 200/task | 2,600 | −2.48 | [−3.17, −1.81] |
| Kitty cost, Skylight (vs Native), 200/task | 2,400 (12 tasks) | −2.50 | [−3.22, −1.81] |
| Skylight − Authors, 20/task | 260 | +0.52 | [−0.15, +1.48] |
| Question in one call − one token per call (Skylight) | 260 | −1.12 | [−2.62, +0.04] |

Ours matches the authors on every task to within 1.5 points; 82% of answers are
byte-identical. Kitty's loss is concentrated in CWE (about −7), QA (−4 to −8) and
multi-key NIAH (up to −7). Both sides feed the question one token per call (the authors' cache
requires it). Skylight's niah_single_3 at 200/task is pending a re-copy of one output
file (its job completed with score 100.0, equal to the authors').

## 3. Sparse attention × KV quantization (20 per task)

Pooled mean score:

| Attention | BF16 | QuaRot-KV4 | Kitty-KV2 |
|---|---|---|---|
| Dense (Skylight) | 90.60 | 91.28 | 88.19 |
| Oracle 5% | 90.96 | 91.18 | 86.58 |
| PQ 5% | 89.10 | 91.00 | 82.62 |
| Oracle 2% | 89.18 | 90.29 | 83.29 |
| PQ 2% | 83.26 | 83.93 | 67.49 |

Interaction = (KV cost under sparse attention) − (KV cost with dense attention); 0 means
the two losses simply add.

| Interaction | 5% density | 2% density |
|---|---|---|
| Oracle × QuaRot | −0.46 [−3.27, +2.29] | +0.43 [−2.01, +2.90] |
| PQ × QuaRot | +1.22 [−1.40, +3.83] | −0.01 [−3.88, +3.85] |
| Oracle × Kitty | −1.97 [−4.58, +0.45] | −3.47 [−7.38, +0.26] |
| PQ × Kitty | −4.08 [−7.83, −0.53] | **−13.37 [−18.99, −7.75]** |

- QuaRot-KV4 does not interact with either sparse method.
- Kitty-KV2 interacts with PQCache: PQ selects keys from compressed copies of 2-bit keys,
  and at 2% density multi-key retrieval collapses (niah_multikey_2: 85 → 10,
  niah_multikey_3: 95 → 30). The 2% PQ result is the one to confirm at 200 per task.
- Density cost alone: Oracle 2% − 5% = −1.78 [−3.64, −0.22]; PQ 2% − 5% = −5.84
  [−8.69, −3.21].

## 4. Cost (RULER-20, same 260 inputs, one L40S)

| Run | s / sample | peak GPU memory |
|---|---|---|
| Native BF16 | 5.8 | 17.0 GiB |
| Authors QuaRot-KV4 | 7.1 | 17.2 GiB |
| Skylight BF16 | 13.3 | 17.0 GiB |
| Skylight QuaRot-KV4 | 21.1 | 23.7 GiB |
| Authors Kitty-KV2 | 14.1 | 17.0 GiB |
| Skylight Kitty-KV2 (one token per call) | 49.6 | 23.3 GiB |
| Skylight Kitty-KV2 (batched question) | 35.6 | 23.3 GiB |
| PQ 5% BF16 | 43.8 | 36.4 GiB |
| PQ 2% QuaRot-KV4 (with `pq_memory.py`) | 61.8 | 32.0 GiB |

Not speed or memory claims: Skylight's research attention runs in Python, and FAKE
storage keeps Hugging Face's cache plus a reconstructed copy (+~6.7 GiB at 44.6K tokens).
`pq_memory.py` halves PQCache's k-means peak (22.4 → 11.6 GiB at 44.8K keys) with
bit-identical codes and centroids.

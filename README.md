# Skylight KV quantization: verification against the authors' code

This project checks Skylight's KV-cache quantization (`sparse_attention_hub.kv_quantization`)
against the original implementations, and measures how it combines with Skylight's
sparse attention. It is test equipment around Skylight, not part of the library:
Skylight is imported from a separate checkout and never modified.

What it compares, on exactly the same inputs:

| Method | Ours | Authors' code (pinned) |
|---|---|---|
| QuaRot KV4 | `QuaRotKVConfig` | [spcl/QuaRot](https://github.com/spcl/QuaRot) `5008669b` |
| Kitty KV2 (2-bit, 12.5% key channels at 4 bits) | `KittyConfig` | [Summer-Summer/Kitty](https://github.com/Summer-Summer/Kitty) `dfd2c07b` |
| Sparse attention × KV quantization | Oracle top-k and PQCache, each with BF16 / QuaRot-KV4 / Kitty-KV2 KV | (Skylight only) |

Results: [RESULTS.md](RESULTS.md) and [summary/results.xlsx](summary/results.xlsx).

## How the comparison is kept fair

- **Frozen protocols** (`prepare_cwe.py`): the exact dataset rows, model files and Skylight
  source are hashed; every run refuses to start if any of them changed.
- **Identical inputs**: every model call's token IDs are checked against the frozen prompt
  (`experiment.GuardedAdapter`), and every run records per-call token traces.
- **One Hugging Face model, two caches**: the authors' QuaRot quantizer and Kitty cache are
  plugged into the same HF model through small adapters (`reference/`), so the only
  difference between "Authors" and "Skylight" is the quantization code.
- **GPU checks before every job** (it stops if one fails):
  - `verify_numerics.py`: our QuaRot codec vs the authors' `ActQuantizer`, 36 bit-exact cases.
  - `verify_kitty.py`: Kitty codec and cache steps vs the authors' `KittyKVCache`, 36 exact cases.
  - `verify_pq_kmeans.py`: the bounded-memory PQ k-means distance (`pq_memory.py`) vs
    Skylight's original, bit-exact.
- **Pinned attention kernels** (`sdpa_policy.py`), TF32 off, greedy decoding.

## Layout

| Path | What it is |
|---|---|
| `prepare_cwe.py` | freeze a protocol for one RULER-32K task |
| `run_cwe.py`, `backends.py`, `experiment.py` | run one backend on a protocol and record everything |
| `reference/` | adapters around the authors' QuaRot and Kitty code |
| `verify_*.py`, `validate_gpu.py` | GPU parity checks |
| `pq_memory.py` | chunked k-means distance for PQCache (same result, ~half the peak memory) |
| `jobs/` | Slurm scripts (written for IIT Bombay's Prajna cluster, L40S) |
| `scripts/` | clone the authors' repos at the pinned commits; CUDA toolchain helpers |
| `tests/` | CPU tests of all of the above (tiny models, no downloads) |
| `analysis/build_results_xlsx.py` | builds the results workbook from run folders |
| `docs/REPRODUCTION_NOTES.md` | the full step-by-step record of how the runs were set up |

## Setup

```bash
git clone <this repo> && cd skylight-kvquant-verification
bash scripts/bootstrap_upstream.sh      # QuaRot at 5008669b (+ its fast Hadamard kernel source)
bash scripts/bootstrap_kitty.sh         # Kitty at dfd2c07b
export QUAROT_SKYLIGHT_ROOT=/path/to/skylight-research   # the Skylight checkout under test
```

Environment used for all results: Python 3.11, Torch 2.8.0+cu128, Transformers 4.57.1,
NVIDIA L40S. Building QuaRot's CUDA Hadamard kernel is covered in
`docs/REPRODUCTION_NOTES.md` (`jobs/build_fht.sh`).

CPU checks (no GPU, no downloads):

```bash
python -m pytest -q tests
```

## Running

```bash
# Freeze one protocol per RULER-32K task (login node, CPU)
for task in cwe fwe niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery \
            niah_multivalue niah_single_1 niah_single_2 niah_single_3 qa_1 qa_2 vt; do
  python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" --task $task \
    --dtype bfloat16 --output protocols/ruler-bf16-$task || break
done

# One Slurm job per backend: <backend> <protocol prefix> <samples per task> [density]
sbatch jobs/ruler.sh native              protocols/ruler-bf16 200
sbatch jobs/ruler.sh reference-kv4       protocols/ruler-bf16 200
sbatch jobs/ruler.sh skylight-kv4-fake   protocols/ruler-bf16 200
sbatch jobs/ruler.sh reference-kitty     protocols/ruler-bf16 200
sbatch jobs/ruler.sh skylight-kitty-fake protocols/ruler-bf16 200
sbatch jobs/ruler.sh skylight-pq-kitty-fake protocols/ruler-bf16 20 0.02
```

See `docs/REPRODUCTION_NOTES.md` for the exact protocol options, the full backend list and
how each published run was produced. Results go to `results/` (not tracked).

Backend names: `native` = HF model without Skylight; `reference-*` = authors' code;
`skylight-*` = ours; `-fake` = Skylight's FAKE storage (quantize then dequantize; attention
sees the same values as PACKED storage, so it is an accuracy setting, not a memory one).
Kitty backends feed the question one token per call, which the authors' cache requires;
`skylight-kitty-fake-batched` and the sparse backends feed it in one call.

## Scope

These runs measure accuracy. They make no memory or speed claims: FAKE storage keeps
floating-point values, and neither side uses fused kernels.

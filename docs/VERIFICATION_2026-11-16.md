# Verification record

Implemented separately from Skylight on 2026-11-16. Official source checkout:
`5008669b08c1f11f9b64d52d16fddd47ca754c5a`; FHT submodule:
`4ea722e434e3d4f2a14522341959ebdbe62be2de`.

## Performed locally

The machine has no usable CUDA GPU. CPU tests use Torch 2.8.0+cu128 and
Transformers 4.57.1 with explicitly labelled CPU Hadamard algebra. This validates
the compatibility/benchmark code and original quantizer operations, not the
compiled CUDA extension or full Qwen3-4B benchmark results.

Latest complete suite: **40 passed**. This includes 36 numerical cases inside
the exact-parity test, and ten benchmark-flow cases (five backends, two selection
sizes). The independent model-isolation check makes Skylight quantizer and
ResearchAttention calls throw if the reference path accidentally invokes them.

The test suite covers:

- Pinned upstream revision and exact file hashes; executed methods point to the
  actual upstream source paths.
- 36 exact codec cases: FP16/BF16/FP32, keys/values, six input patterns each;
  logical codes are unpacked independently, then compared along with parameter
  dtypes/values, reconstruction, packed-code bytes and input immutability.
- Independent bit-parity Hadamard matrices vs CPU butterfly at dimensions
  4, 32, 128, 512.
- Two-layer Qwen3 with GQA and a projection width different from hidden width.
  Rotation-only FP32 logits match within tight floating-point tolerances.
- Causal prefix independence, batched question ingestion and successive cached
  one-token calls at KV4 and KV16.
- Exact equality between the newly quantized wrapper outputs and HF cache entries;
  old cache entries remain unchanged during a later update.
- Unsupported bias/layout rejection before any model mutation; double-install
  rejection; another model instance remains unchanged.
- Actual existing `Ruler32K.run_benchmark()` and `ModelAdapterHF.process_request()`
  for all five backends on small local model/tokenizer/data fixtures.
- First-N selection before context grouping, duplicate contexts in the full
  fixture, exact prompt hashes, last-token-only logits on every model forward,
  generated-ID tracing, and normal benchmark score serialization.
- Frozen dataset/model mutation rejection and prompt-drift rejection.
- Forced-continuation probes preserve finite original logits and feed identical
  future tokens.
- Comparison rejects incompatible/incomplete runs, reports different generated
  tokens/answers even for equal scores, and rejects probes with different inputs.

## Required on Prajna before accepting benchmark results

Status: steps 1–3 below passed in job 401713. Steps 4–5 remain outstanding.

1. Compile unchanged upstream FHT against the separate Torch/cu128 environment.
2. Pass `validate_gpu.py` with the actual extension; this uses Qwen's real 32
   query heads / 8 KV heads / 128 head dimension on a tiny random model.
3. Pass `verify_numerics.py --backend cuda` with exact equality checks.
4. Run the real Qwen3-4B teacher-forced controls and inspect logit errors/margins.
5. Run and inspect the aligned 3-example CWE pilot, then 20, then 200.

Known arithmetic distinctions are documented in README: projection-weight vs
post-projection V rotation, explicit rotated-query attention vs original-basis
reconstruction, and native vs ResearchAttention accumulation. These must be
measured. There is no evidence yet for bitwise real-model equality or matching
official paper scores on this Qwen/CWE configuration.

The production reference path uses upstream numerical definitions and real FHT,
and does not invoke a Skylight quantizer/store/ResearchAttention. The Skylight
benchmark adapter, prompt formatter and scorer are shared intentionally.

## Toolchain setup follow-up (2026-11-17)

The Prajna discovery log reported GCC/G++ 8.5, no CUDA_HOME/nvcc, and an incomplete
filesystem search (timeout 124). Added an optional private toolchain installer,
environment loader and explicit Linux package lock. A local dependency solve and
explicit-lock dry run both succeeded (118 packages, 1.975 GiB archive downloads).
GCC 12.4, CUDA 12.8.1 and sysroot 2.28 are pinned; no Python package is installed
by this toolchain lock. NVIDIA's compiler activation/header packages were
inspected to configure their actual targets/x86_64-linux paths. Shell syntax and
environment-selection checks cover the new helpers. The full toolchain was not
installed locally, and actual FHT compilation/GPU validation remains required
on Prajna. Quantization/model numerical code is unchanged.

## Python development-header follow-up (build 401709)

Both compilers were available and the CUDA translation unit compiled. The fatal
error was `Python.h: No such file or directory` in the C++ binding. Added a
header-only setup helper and a compile/import preflight before the CUDA build.
The fallback CPython 3.11.7 package SHA256 was verified locally, and the C-API
test passed using CPython 3.11.7 with its copied development headers. The test
also passed with local CPython 3.10.12's native headers. Version/configuration
checks and mismatched-header tests are included. No benchmark/model/quantizer
numerical source was changed. Actual Prajna extension compilation and GPU
verification were still outstanding at that point; see the successful job below.

## Successful CUDA build and component validation (401713, 2026-11-17)

Reviewed both copied logs. The L40S node cn45-l40 ran Python 3.11.7, nvcc
12.8.93 and GCC/G++ 12.4. The Python-header C-API smoke test passed; editable
fast_hadamard_transform 1.0.4.post1 built and installed successfully.
`validate_gpu.py` passed real CUDA Hadamard, Qwen3 shape/GQA, rotation-only FP32,
and cached/batched causal-forward checks. `verify_numerics.py` passed all 36
exact codec cases on CUDA. Stderr contains the editable-install advisory and
pynvml deprecation warnings, with no error or traceback.

These results establish the compiled dependency and tested component flows.
They do not establish full Qwen3-4B FP16 logit agreement or matching CWE scores.
The next checks are the teacher-forced model probes and scored CWE pilot.

## Cached-question SDPA failure (401741, 2026-11-17)

Both CUDA component checks passed again. `numerics.json` reports 36 passed
cases and no false checks; the extension hash is
`f1c220d58cc46d11ce2c032709191331bf7479cde3357310039611e0b1592bd6`.
The job then failed during the first native model's batched question, before
any QuaRot reference model or comparison report was produced. Torch explicitly
reported that FlashAttention cannot accept the supplied non-null attention
mask, and raised `No available kernel`. This was a harness policy error.

Changed both probe and scored runners to use one per-forward dispatch policy.
CUDA prefill requires FlashAttention, preserving protection against quadratic
dense prefill. Cached calls permit Flash/Efficient/Math; the original HF
offset causal mask is passed unchanged. Added a tiny GPU FP16 masked-cache
regression to validate_gpu.py, plus CPU checks for mask identity/causal visibility,
backend-state restoration on success/error, full-vs-cached math outputs, and
the common benchmark flows. Upstream and Skylight numerical code remain unchanged.

The new policy is part of each protocol. `prepare_cwe.py --reuse-protocol`
creates a fresh harness version while preserving exact prior dataset bytes,
model/tokenizer hashes and tokenized input records, with parent provenance.
The corrected real-model GPU probe must still be rerun on Prajna.

Post-fix verification: the complete local suite passed (40 tests, 29.55 seconds).
This includes the cached-question offset mask check, unchanged full-vs-cached
math outputs, kernel-flag restoration and exact preservation of the old frozen
inputs when creating a new protocol. The only pytest warning was the existing
optional fuzzywuzzy accelerator warning. The original Skylight and upstream
QuaRot checkouts have no source changes.

## Completed full-model probe (401830, 2026-11-17)

The corrected job completed all five backends and all comparison reports.
Numerics passed 36/36 cases, and all input/protocol/kernel identities align.
FP16 controls each match 8/8 greedy choices (max logit differences 0.078125 for
reference rotations and 0.046875 for Skylight attention). KV4 matches 7/8 choices,
with maximum difference 7.296875 and per-step relative L2 errors 10.728–23.964%.
This larger gap is not yet explained and must not be called exact reproduction.
The next controlled experiment is a three-example CWE pilot for native,
reference-kv4 and skylight-kv4. Detailed analysis is saved alongside the copied
logs in benchmark_logs/QUAROT_PROBE_401830_REVIEW.md.

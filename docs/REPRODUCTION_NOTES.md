# QuaRot KV comparison on Qwen3 and RULER CWE

This project compares Skylight's QuaRot KV path with the **authors' actual
fake-quantization functions**, using the same Qwen3 checkpoint, tokenized inputs,
generation code, and CWE scorer. It lives alongside `skylight-research` and does
not modify that checkout or its environment.

**Current status:** the CPU tests pass. Prajna job 401713 successfully built the
upstream CUDA extension and passed the tiny-model CUDA checks plus all 36 exact
codec cases. Real Qwen3-4B probe 401830 completed: FP16 controls agree on all eight
greedy choices, while reference/Sky KV4 disagree on one and have sizable logit
differences. A scored pilot is next; full-model KV4 equivalence and matching
benchmark scores have not been established.

## What this experiment establishes

The official QuaRot fake-quant CLI supports Llama/OPT, not Qwen3, and has no ready
CWE evaluation entry point. We therefore adapt its KV path to HF Qwen3 4.57.1.
This is a **KV-only Qwen adaptation**, with ordinary weights and activations in
FP16. It is not a reproduction of the paper's complete rotated W4A4 model, its
reported Llama benchmark scores, or its packed fused inference implementation.

The comparison has three separate pieces of evidence:

1. **Exact component parity:** identical rotated tensors must produce identical
   logical integer codes, scales, zero points, and reconstructed tensors.
2. **Integration controls:** native vs rotation-only, and native vs Skylight
   FP16, expose effects of projection/rotation arithmetic and attention backends.
   Short teacher-forced probes use identical input tokens at every step.
3. **Quality comparison:** run both KV4 backends on the same frozen CWE samples;
   compare scores, answer text, and generated token IDs. Equal scores alone are
   insufficient evidence of correctness.

GPU results must be inspected before declaring equivalence. Different FP16
operation orders can change logits and even greedy tokens; the scripts report
these differences rather than silently accepting a loose equality threshold.

## Pinned reference and exact operations

Upstream: [spcl/QuaRot at 5008669](https://github.com/spcl/QuaRot/tree/5008669b08c1f11f9b64d52d16fddd47ca754c5a).
Its Hadamard submodule is pinned to
`4ea722e434e3d4f2a14522341959ebdbe62be2de`.
`reference/upstream.py` verifies the commit and SHA256 hashes before executing
selected original definitions through Python's AST. Numerical bodies are not
rewritten. Unused CLI imports are omitted; `utils.cleanup_memory()` is a no-op
because it only performs administrative collection/cache cleanup.

| Part | Reference operation | Source |
|---|---|---|
| Q/K | FP32 Hadamard after HF's existing RoPE, cast back to input dtype | `QKRotationWrapper`, `fake_quant/rotation_utils.py` |
| K quantization | Per head, 128 channels, asymmetric INT4, clipping 0.95; upstream head-wise `ActQuantizer` call | Same wrapper |
| V rotation | Rotate V projection weights in FP32, cast weights back to FP16 | `apply_exact_had_to_linear(v_proj, had_dim=128, output=True)` |
| V quantization | `ActQuantWrapper(v_proj).out_quantizer`: 128-channel groups, asymmetric INT4, clipping 0.95 | `fake_quant/main.py`, `quant_utils.py` |
| O compensation | Full Hadamard on O projection weights and the original online cross-head Hadamard before O | `rotate_ov_proj`, `main.py`, `ActQuantWrapper` |
| Cache | HF's own cache receives rotated, fake-quantized K/V before attention | Unchanged HF Qwen3 forward |

The modern HF forward is copied with private globals, replacing only its
`apply_rotary_pos_emb` callable with the upstream Q/K wrapper. No global HF
function is patched. The deprecated-argument decorator is unwrapped for this
version-specific operation. Unknown versions/layouts are rejected.

Qwen3-4B has `hidden_size=2560`, 32 query heads, 8 KV heads, and
**`head_dim=128`**. Inferring the dimension as `2560/32=80` would be wrong.
A private shape-only config proxy supplies the correct dimension to the
Llama-oriented wrapper; the real model config is unchanged. GQA and projection
widths are validated, and biased/sliding-window/previously wrapped layers fail
before model mutation.

Skylight rotates projected V tensors and reconstructs K/V into their original
basis. The upstream path rotates V/O **weights** and rotates Q explicitly. These
are algebraically compatible, but FP16 rounding and GEMM/butterfly accumulation
orders differ. Exact codec parity is asserted on identical inputs; full-model
bitwise equality is not assumed.

## Files

```text
quarot-reproduction/
├── upstream/QuaRot/            unchanged official checkout + pinned FHT submodule
├── reference/
│   ├── upstream.py             source verification and original definition loader
│   └── qwen3_kv.py             explicit Qwen3 KV-only compatibility layer
├── experiment.py              provenance, prompt hashes and actual-forward guards
├── backends.py                one backend/model per interpreter
├── prepare_cwe.py             freeze all 200 examples and the cached snapshot
├── verify_numerics.py          exact component comparisons
├── validate_gpu.py             tiny Qwen3 test with real CUDA Hadamard
├── probe_model.py              same-token real-model diagnostic logits
├── compare_probes.py           logit errors, greedy IDs, and decision margins
├── run_cwe.py                  existing Skylight benchmark and generation pipeline
├── compare_results.py          aligned scores, answers, token sequences
├── tests/                     offline CPU numerical/integration/contract tests
├── scripts/bootstrap_upstream.sh
└── jobs/                      Prajna batch build, probe and scored runs
```

The `benchmark/` package is imported from the explicit Skylight source root
because Skylight's editable distribution packages only `sparse_attention_hub/`.
No benchmark implementation is copied into this project.

## Fixed experiment settings

| Setting | Value |
|---|---|
| Model | Cached `Qwen/Qwen3-4B-Instruct-2507` snapshot |
| Model/tokenizer identity | Resolved directory plus hashes of weights/config/tokenizer files |
| Data | Existing `xAlg-AI/att-hub-ruler-32k`, CWE, all 200 rows frozen to Parquet |
| Evaluation | Existing `benchmark.ruler32k.Ruler32K`, same prompts and scorer |
| Generation | Existing `ModelAdapterHF`, batch 1, greedy, max 120 new tokens |
| KV4 | K4/V4, asymmetric, group 128, clipping 0.95, quantized current tokens/prefill |
| Native attention | SDPA: FlashAttention for prefill; Flash/Efficient/Math permitted for cached calls, preserving HF masks |
| Skylight question/decode | Existing ResearchAttention with no sparse maskers |
| Quantizer | Current Skylight generic `IntQuantizer` with the QuaRot profile |
| Residual/sink | No exact residual or sink region |
| Cache lifetime | Independent question, as in the existing benchmark adapter |
| Diagnostics | Root-model token trace only; no full-cache reconstruction/error metrics |
| Logits | One token's logits on every forward, including prefill |
| Ordinary W/A | FP16, no W/A quantization or global residual/MLP rotation |
| Online O Hadamard | `fp32_had=False`, matching the upstream default |

The prepared “32K” CWE text becomes roughly **44–45K Qwen tokens** in your existing
run. This experiment preserves it exactly to compare the same workload and records
actual token counts. Do not describe these samples as strictly 32,768 Qwen tokens.
Regenerating a tokenizer-specific strict-32K corpus is a separate experiment.

### The five backends

| CLI name | Purpose |
|---|---|
| `native` | HF FP16 with no reference wrappers or Skylight custom attention |
| `reference-fp16` | Upstream rotations with KV quantizers at 16 bits |
| `skylight-fp16` | Skylight ResearchAttention with no quantization/maskers |
| `reference-kv4` | Original upstream KV fake-quant functions adapted to Qwen3 |
| `skylight-kv4` | Current Skylight QuaRot KV configuration |

Each command runs one backend in a **fresh interpreter**. This avoids Skylight's
model-server singleton returning a previously mutated model.

## Prajna setup

These steps leave the current `~/skylight-venv` and running benchmark untouched.
Use `prajna.iitb.ac.in`. Batch directives follow the supplied Prajna manual's
`sbatch` workflow, with the observed `l40` partition/QoS and working Python 3.11
nodes. Do not switch to DGX with this Python venv: `/usr/bin/python3.11` was absent
on the DGX node you tried.

### 1. Copy this separate project

On the laptop, from `~/iitb_courses/sem5/rnd`:

```bash
scp -r quarot-reproduction <user>@prajna.iitb.ac.in:~/
```

If transferring without `upstream/`, recreate the pinned checkouts on the login
node using `bash scripts/bootstrap_upstream.sh`. Do not use upstream's old
`requirements.txt` over either working environment: it pins Transformers 4.38
and Torch 2.2, which do not implement this modern Qwen3 path.

### 2. Create a separate environment on the login node

This harness targets the current merged integer-quantizer API (local Skylight
commit `d9eb7ab918e4fe94cbb86bda1ff871acc7801f59`). **Do not pull/change the checkout
used by your running full benchmark.** Make a detached worktree for comparison:

```bash
git -C ~/skylight-research fetch origin
git -C ~/skylight-research worktree add --detach ~/skylight-quarot-check \
  d9eb7ab918e4fe94cbb86bda1ff871acc7801f59
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
```

This reuses the same Git repository and committed benchmark files without
changing the running checkout. If that commit has not reached the remote, stop
and transfer/push the intended source commit first. The shell variable selects
this worktree in all supplied jobs; re-export it after a new SSH login.

```bash
cd ~/quarot-reproduction
~/skylight-venv/bin/python -m pip freeze --exclude-editable > environment-base.txt
python3.11 -m venv ~/quarot-reference-venv
~/quarot-reference-venv/bin/python -m pip install --upgrade pip
~/quarot-reference-venv/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r environment-base.txt
~/quarot-reference-venv/bin/python -m pip install --no-deps -e "$QUAROT_SKYLIGHT_ROOT"
~/quarot-reference-venv/bin/python -m pip install \
  setuptools==69.5.1 wheel==0.45.1 ninja==1.11.1.4 packaging psutil
~/quarot-reference-venv/bin/python -m pip check
~/quarot-reference-venv/bin/python -c \
  "import torch, transformers; print(torch.__version__, transformers.__version__)"
```

Expected: **`2.8.0+cu128 4.57.1`**. Resolve installation errors before continuing.
Do not upgrade/downgrade the currently running Skylight environment.

### 3. Build and validate the pinned CUDA transform

From the project root:

```bash
sbatch jobs/build_fht.sh
```

The build requires **CUDA 12.8 `nvcc` and a compatible C++ compiler** on the compute
node. `nvidia-smi` displaying “CUDA 12.8” only describes driver capability; it does
not prove `nvcc` exists. The script checks `CUDA_HOME`, `PATH`, then
`/usr/local/cuda-12.8`. It stops with instructions if the compiler is missing.
If the site provides a different toolkit location, submit with that location:

```bash
sbatch --export=ALL,CUDA_HOME=/actual/site/cuda-12.8 jobs/build_fht.sh
```

Do not substitute that placeholder blindly. If compilation fails on this old
upstream extension with modern Torch, keep the build logs for diagnosis. The
project does not patch upstream code or silently substitute another CUDA library.

If Spack reports no `cuda` package and a login-node search is empty, check the
actual L40 compute node before concluding that a new toolkit must be installed:

```bash
sbatch jobs/toolchain_check.sh
```

Read `quarot-toolchain-JOBID.out` and `.err`. This discovery job checks compiler
paths/versions, the site's Spack compiler registry (which may reference NVHPC),
and a time-limited deeper filesystem search. A nine-level search can miss a CUDA
toolkit nested inside an HPC SDK installation. Timeouts and inaccessible paths
are reported as incomplete searches. The job installs nothing. Its `COMPLETED`
state indicates that discovery finished, not that a usable compiler was found.

#### Private toolchain when site discovery is inconclusive

The first L40 discovery exposed GCC 8.5 and no configured `nvcc`; the filesystem
search timed out. This does not prove CUDA is absent, but GCC 8.5 is insufficient
for Torch 2.8's headers (`c10/util/C++17.h` requires GCC >=9).

The project now includes a user-local alternative, without changing the driver,
the Python venv, or upstream QuaRot source:

```bash
# On the login node, from ~/quarot-reproduction:
df -h "$HOME"
bash scripts/install_toolchain.sh
sbatch jobs/build_fht.sh
```

Allow roughly 10 GiB free for downloaded archives, extraction/cache and build
files; check your account quota too if one is imposed. The resolved archive
download is 1.975 GiB. `--dry-run` is available to print the exact transaction
before installing (it only bootstraps the small micromamba executable).

The installer uses micromamba 2.0.5 build 1 (archive SHA256 checked), and the
explicit `toolchain/linux-64.lock`: CUDA Toolkit 12.8.1, nvcc 12.8.93,
GCC/G++ 12.4.0 and sysroot 2.28. The lock was resolved with a glibc 2.28 target,
so it avoids selecting a newer system requirement from the login machine.
The frozen package URLs/checksums avoid a fresh dependency solve on Prajna.

The default installation prefix is `~/quarot-toolchain`. `jobs/common.sh`
automatically loads a successfully installed prefix for build, probe and CWE
jobs. This selects both the compiler and its C++ runtime. The helper configures
NVIDIA's native `targets/x86_64-linux` include/library paths; driver stubs are
never added to runtime paths. Set `QUAROT_TOOLCHAIN_ROOT` before installation and
job submission if a different dedicated shared-filesystem prefix is needed.

Original sources: [NVIDIA's Conda installation instructions](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html#conda-installation),
[micromamba installation](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html),
and [Torch 2.8's GCC requirement](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/util/C%2B%2B17.h).

The package plan and shell environment selection were checked locally. Installing
this toolchain is not evidence of a passing CUDA extension build: rerun
`jobs/build_fht.sh` and require its GPU checks to pass before benchmarking.

#### Python.h missing during extension compilation

Build 401709 successfully found nvcc 12.8.93 and GCC/G++ 12.4, then failed in the
C++ binding with `fatal error: Python.h: No such file or directory`. The CUDA
compiler output was informational; the missing Python development header was
the fatal error. `pip check` does not check these native build prerequisites.

On the login node, after copying the updated `scripts/` and `jobs/` folders:

```bash
bash scripts/install_python_headers.sh
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
sbatch jobs/build_fht.sh
```

Submit the build only after the installer prints its PASS/ready messages. It
prefers readable headers from the reference interpreter's base installation;
otherwise it downloads a checksum-pinned conda-forge CPython 3.11.7 package
(30,830,615 bytes), extracts it into a private cache, and copies only its headers
into `~/quarot-python-headers/include/python3.11`. It does not install another
runtime into your venv or add the cached package's executable/libpython to runtime
search paths. The existing Python/NumPy/Torch packages remain in use.

`scripts/check_python_headers.py` checks exact Python version, pointer width and
debug/trace/pymalloc flags, compiles a small C-API module, and imports/calls it
using the actual reference interpreter. Shared-vs-static interpreter linkage is
not required to match on Linux; it does not change the checked object layouts.
This smoke test is a prerequisite check, not a proof of every ABI property or
of QuaRot's numerical correctness. The full extension import/GPU checks remain
required. Each build now runs this check before starting CUDA compilation.

The fallback is pinned to Linux x86_64 CPython 3.11.7 and rejects other versions.
`QUAROT_PYTHON_INCLUDE` can select an existing compatible development-header
directory; the same preflight checks still apply. Never substitute another
Python major/minor version's headers to make compilation proceed.

The build forces source compilation from the pinned editable checkout, without
network access/dependency updates. It then runs real-kernel model checks and
exact codec parity. Wait for both **PASS** messages and a successful job exit.

```bash
squeue -u "$USER"
cat quarot-build-JOBID.out
cat quarot-build-JOBID.err
sacct -j JOBID --format=JobID,State,ExitCode,Elapsed
```

Replace `JOBID` with the submitted number. A passing CPU oracle test does not
replace this CUDA check.

### 4. Freeze the shared protocol once

The model and CWE data are already in your server HF cache. On the login node:

```bash
cd ~/quarot-reproduction
export OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
~/quarot-reference-venv/bin/python prepare_cwe.py \
  --skylight-root "$QUAROT_SKYLIGHT_ROOT" --output protocols/cwe
```

This loads the dataset/tokenizer, not the model into GPU memory. It hashes the
complete weights once; allow time for shared-disk reads. The snapshot is resolved
from the cache automatically; no manually copied revision SHA is required.
Existing protocols are never overwritten. Each later run verifies source,
packages, data and model bytes. Freeze a new protocol after implementation changes.

After the SDPA fix for job 401741, create a new protocol around the **same frozen
data/model** rather than modifying the previous manifest:

```bash
~/quarot-reference-venv/bin/python prepare_cwe.py \
  --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
  --reuse-protocol protocols/cwe --output protocols/cwe-sdpa-v2
sbatch jobs/probe.sh protocols/cwe-sdpa-v2
```

The reuse option checks the original dataset/model hashes and unchanged Skylight
and package versions, copies the exact dataset bytes/input records, records the
previous protocol hash, and freezes the updated harness/SDPA policy. Use this new
protocol path in subsequent probe/CWE commands. No CUDA rebuild is required.

Job 401741 passed numerical checks but stopped in the first native model's
cached, multi-token question. The original harness forced only FlashAttention;
Torch 2.8's Flash kernel rejects this non-null causal mask. `sdpa_policy.py` now
scopes dispatch to each root model call: long prefill still requires Flash,
while cached question/decode calls allow compatible Efficient/Math fallback.
Masks, positions, Q/K/V and cache objects remain unchanged. In particular, an
offset mask for a question after cached context is not replaced by an ordinary
upper-left triangular mask. CPU math is used only by the explicit local tests.
`validate_gpu.py` now exercises an FP16 prefill + masked batched question +
one-token decode before loading the real model.

The actual worktree state is recorded and checked on each execution, rather than
relying only on the revision name. Keep `QUAROT_SKYLIGHT_ROOT` set for submission.

### 5. Run the short real-model probes before scoring

```bash
sbatch jobs/probe.sh protocols/cwe-fp16-v3
```

Always pass the protocol explicitly (`jobs/cwe.sh` now requires it).
`protocols/cwe` predates the SDPA policy, and `run_cwe.py` rejects it with
"Protocol settings differ from this implemented experiment" (jobs 409288–409290).
`protocols/cwe-sdpa-v2` produced the FP16 CWE-200 results (409302–409304). It
stops validating once the dtype-aware harness (section 8) is installed, so
create `protocols/cwe-fp16-v3` from it as shown there.

Five separate model processes execute the same short prompt and **eight fixed
continuation tokens**. Original logits are captured before forcing those IDs;
this keeps later inputs comparable even when greedy predictions would diverge.
These synthetic forced-output forwards are **diagnostics only**, never CWE scores.

Read these reports under `results/probe-JOBID/`:

- `rotation-control.json`: native vs upstream rotation-only.
- `attention-control.json`: native vs Skylight FP16.
- `kv4-comparison.json`: upstream KV4 vs Skylight KV4.
- `numerics.json`: exact component comparisons using the real kernel.

Reports include maximum absolute/RMS/relative logit errors, greedy-ID agreement,
and the first backend's top-two decision margin. Inspect them before accepting a
pilot. There is deliberately no automatic “same paper results” verdict.

### 6. Run the three-example scored pilot

After the probe results are satisfactory:

```bash
sbatch jobs/cwe.sh native 3 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh reference-fp16 3 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh skylight-fp16 3 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh reference-kv4 3 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh skylight-kv4 3 protocols/cwe-fp16-v3
```

Prajna's l40 QoS permits five submitted jobs per user, with a shared group limit.
Your existing benchmark counts too. Submit remaining pilots after a slot opens;
a QoS rejection is not an implementation failure. Every command uses a separate
interpreter and unique output directory. No results are silently overwritten.

After completion, compare actual paths (replace the job numbers):

```bash
~/quarot-reference-venv/bin/python compare_results.py \
  results/cwe-3/reference-kv4-REFJOB/run \
  results/cwe-3/skylight-kv4-SKYJOB/run \
  --output results/cwe-3/kv4-comparison.json
```

Use the same command for `native` vs `reference-fp16`, and `native` vs
`skylight-fp16`. The tool rejects mismatched protocols, inputs, hardware/kernel
fingerprints, or incomplete runs. It reports the first differing generated token
and preserves differing answers, even when the aggregate scores match.

### 7. Expand only after reviewing the pilot

Run the same fixed first **20 examples**, then all **200 CWE examples**, changing
the `samples` argument. Use fresh result directories/job IDs. Measure the pilot's
wall time before choosing the full job's time limit; the template defaults to
12 hours, and l40's maximum is two days. A manual `sbatch --time=...` override is
available after that estimate. The script intentionally does not launch a full
200-example run automatically.

Full 200-example reference runs (about 14 s per example for the reference
backends, from the CWE-3 pilot):

```bash
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
sbatch jobs/cwe.sh reference-kv4  200 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh reference-fp16 200 protocols/cwe-fp16-v3
sbatch jobs/cwe.sh native         200 protocols/cwe-fp16-v3
```

Skylight KV4 is much slower (about 6 min per CWE example without diagnostics).
200 examples would exceed the 12-hour template, so set `sbatch --time=...` first.

### 8. BF16 runs (dtype-aware harness)

The protocol now records the model dtype (`float16` or `bfloat16`). `backends.py`
loads the model in that dtype, and `run.json` records it. `--dtype` on
`prepare_cwe.py --reuse-protocol` changes ONLY the dtype: data bytes, input
records and model hashes are copied and rechecked. Backend names keep their old
meaning: `*-fp16` = no KV quantization (16-bit KV), so in a BF16 protocol
`reference-fp16` is rotation-only BF16 and `skylight-fp16` is the Skylight BF16
baseline. `skylight-kv4-fake` runs `QuaRotKVConfig(store_codes=False)`: the same
reconstructed values as `skylight-kv4`, without unpacking codes every call.
Results go to `results/<protocol-name>-<samples>/`.

Changing harness code changes its recorded source hash, so freeze new protocols
from the existing frozen data first (login node, no GPU):

```bash
cd ~/quarot-reproduction
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
~/quarot-reference-venv/bin/python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
  --reuse-protocol protocols/cwe-sdpa-v2 --output protocols/cwe-fp16-v3
~/quarot-reference-venv/bin/python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
  --reuse-protocol protocols/cwe-sdpa-v2 --output protocols/cwe-bf16 --dtype bfloat16
```

BF16 CWE-200 (five jobs, the per-user l40 limit):

```bash
sbatch jobs/cwe.sh native         200 protocols/cwe-bf16
sbatch jobs/cwe.sh reference-fp16 200 protocols/cwe-bf16
sbatch jobs/cwe.sh reference-kv4  200 protocols/cwe-bf16
sbatch --time=08:00:00 jobs/cwe.sh skylight-fp16 200 protocols/cwe-bf16
sbatch --time=1-12:00:00 jobs/cwe.sh skylight-kv4-fake 200 protocols/cwe-bf16
```

The FP16 Skylight numbers at 200 examples come from runner job 386108 (old
codec). For a same-harness FP16 comparison with the current codec, later run
`skylight-fp16` and `skylight-kv4-fake` on `protocols/cwe-fp16-v3`.

### 9. Full RULER-32K (all 13 tasks)

`prepare_cwe.py --task <name>` freezes any RULER-32K task. The manifest records
the task (`subset`) and its own generation cap, read from the data (cwe 120,
fwe 50, niah_* 128, qa_* 32, vt 30). `run_cwe.py` generates with that cap and
records `task` in `run.json`. Every other check is unchanged. Each protocol holds
one task. `jobs/ruler.sh BACKEND PREFIX [SAMPLES]` runs one backend over all 13
protocols named `PREFIX-<task>`. It skips tasks whose `run.json` already says
`complete`, so resubmitting the same command resumes. An interrupted task
restarts from its first example.

Freeze the 13 FP16 protocols once (login node, no GPU; each hashes the model
and tokenizes its 200 contexts):

```bash
cd ~/quarot-reproduction
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
for task in cwe fwe niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery \
            niah_multivalue niah_single_1 niah_single_2 niah_single_3 qa_1 qa_2 vt; do
  ~/quarot-reference-venv/bin/python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
    --task "$task" --output "protocols/ruler-fp16-$task" || break
done
```

Run each backend as one job (up to two days; resubmit the same line to resume):

```bash
sbatch jobs/ruler.sh reference-fp16    protocols/ruler-fp16
sbatch jobs/ruler.sh reference-kv4     protocols/ruler-fp16
sbatch jobs/ruler.sh skylight-fp16     protocols/ruler-fp16
sbatch jobs/ruler.sh skylight-kv4-fake protocols/ruler-fp16
sbatch jobs/ruler.sh native            protocols/ruler-fp16   # optional model baseline
```

Results: `results/ruler-fp16-<task>-200/<backend>-<jobid>/run/`.

### 10. Sparse attention + QuaRot KV4 (this copy: `~/quarot-sparse`)

Four Skylight backends combine sparse attention with QuaRot. Each needs a
density, the attended fraction of keys:

| Backend | Maskers | KV |
|---|---|---|
| `skylight-oracle` | sink 128 + local 128 + Oracle top-k | BF16 |
| `skylight-oracle-kv4-fake` | same | QuaRot KV4 (FAKE) |
| `skylight-pq` | sink 128 + local 128 + PQCache top-k (m=2, b=6, 10 k-means iterations) | BF16 |
| `skylight-pq-kv4-fake` | same | QuaRot KV4 (FAKE) |

The top-k size is `density − 256/32768` of the keys, as in Skylight's own config
builders. `quantize_kv` runs before the maskers, so with KV4 the tokens are chosen
using the dequantized keys. Prefill stays dense; sparsity applies to the question
and generated tokens. `run.json` records the full sparse setting under `sparse`.
The dense corners of the 2×2 are `skylight-fp16` and `skylight-kv4-fake` from
section 9.

Keep this copy separate from `~/quarot-reproduction`: protocols store a hash of
the harness code, so editing a copy that has jobs running fails their remaining
tasks. Reuse the same data and model by refreezing (no GPU needed; the first
command checks the copy):

```bash
cd ~/quarot-sparse
OMP_NUM_THREADS=2 ~/quarot-reference-venv/bin/python -m pytest -q tests/test_workflow.py \
  -k "sparse or density or maskers_keep or every_backend"
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
for task in cwe fwe niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery \
            niah_multivalue niah_single_1 niah_single_2 niah_single_3 qa_1 qa_2 vt; do
  ~/quarot-reference-venv/bin/python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
    --reuse-protocol ~/quarot-reproduction/protocols/ruler-bf16-$task \
    --output protocols/ruler-bf16-sparse-$task || break
done
```

Then pass the density as the 4th argument (example: 10%, 20 samples):

```bash
sbatch --time=12:00:00 jobs/ruler.sh skylight-oracle          protocols/ruler-bf16-sparse 20 0.1
sbatch --time=12:00:00 jobs/ruler.sh skylight-oracle-kv4-fake protocols/ruler-bf16-sparse 20 0.1
sbatch --time=12:00:00 jobs/ruler.sh skylight-pq              protocols/ruler-bf16-sparse 20 0.1
sbatch --time=12:00:00 jobs/ruler.sh skylight-pq-kv4-fake     protocols/ruler-bf16-sparse 20 0.1
```

Results: `results/ruler-bf16-sparse-<task>-<samples>/<backend>-d<density>-<jobid>/run/`.
PQCache's first k-means at 32K keys needs about 17 GB of temporary GPU memory;
check the `peak_gpu_allocated_bytes` of the pilot before the full run.

### 11. Kitty 2-bit KV (this copy: `~/kitty-reproduction`)

Kitty (Xia et al., arXiv 2511.18643) with the paper's defaults: K2V2, 12.5% of key
channels per 128-token page boosted to INT4 (magnitude selection), 32 full-precision
sink tokens, a 128-token key buffer and value window, group size 128.

| Backend | What runs |
|---|---|
| `reference-kitty` | The authors' `KittyKVCache` from [Summer-Summer/Kitty](https://github.com/Summer-Summer/Kitty) at `dfd2c07`, SHA-256 checked (`reference/kitty.py`) |
| `skylight-kitty-fake` | Skylight's unmodified `KittyConfig()` preset (FAKE storage) through ResearchAttention |
| `native` (reused) | the BF16 RULER runs of section 9 (20 samples: job 410369) |

**Reference adapter.** The authors' file subclasses the list-based `DynamicCache`
of their Transformers 4.53.2 fork, which 4.57.1 no longer has. `reference/kitty.py`
executes their four definitions unchanged with two stand-ins for exactly those
base names, and puts their cache behind a thin 4.57.1 `Cache` whose `update`
returns their tensors as they are; the per-layer objects only report lengths.

**Question one token per call (both Kitty backends).** The authors' decode branch
assumes one new token per call (as in `generate`): it quantizes a key page only
when `(length − 160) % 128 == 1` and one value per call. Fed a whole question
at once, it would silently skip quantization, so both backends use the adapter's
existing token-by-token path (`hybrid`), and the shim refuses multi-token updates.
The input guard accepts the question in one call or token by token; the joined
ids must equal the frozen ones. `run.json` records `question_feeding`.

**Parity check.** `verify_kitty.py` runs on the job's GPU before any task (instead
of `verify_numerics.py`) and stops the job on any failure. It compares, bit for bit
in FP16 and BF16, Skylight's run configuration against the authors' code:

- 24 codec cases: key pages (12.5% and 25% boost) and values for six input types;
  boosted channels and reconstructions must be identical.
- 10 cache cases: prefill and every following single-token step for prompt lengths
  33 to 332 after the sinks, crossing page boundaries; returned K/V identical.
- 2 boundary cases: with exactly 2 pages after the sinks, the authors quantize the
  last prompt page a second time at the first decode step, Skylight once. The check
  asserts this page is the ONLY difference. In RULER this needs
  `(context − 32) % 128 == 0`, about 1 sample in 128.

On a tiny Qwen3 model (FP32, CPU), the two backends give logits within 4e-7 at
every call and the same answers; native differs by about 0.5
(`tests/test_kitty.py`).

Setup on Prajna (login node, no GPU needed):

```bash
cd ~/kitty-reproduction
ln -s ~/quarot-reproduction/upstream upstream   # the venv's FHT kernel lives there
bash scripts/bootstrap_kitty.sh                 # clone the authors' repo at dfd2c07
git -C ~/skylight-quarot-check log -1 --oneline  # must be d9eb7ab (contains Kitty)
git -C ~/skylight-quarot-check status --short    # must be empty
export QUAROT_SKYLIGHT_ROOT="$HOME/skylight-quarot-check"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=2
~/quarot-reference-venv/bin/python -m pytest -q tests/test_kitty.py
~/quarot-reference-venv/bin/python -m pytest -q tests/test_workflow.py -k every_backend
~/quarot-reference-venv/bin/python verify_kitty.py --device cpu --skylight-root "$QUAROT_SKYLIGHT_ROOT"
for task in cwe fwe niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery \
            niah_multivalue niah_single_1 niah_single_2 niah_single_3 qa_1 qa_2 vt; do
  ~/quarot-reference-venv/bin/python prepare_cwe.py --skylight-root "$QUAROT_SKYLIGHT_ROOT" \
    --reuse-protocol ~/quarot-reproduction/protocols/ruler-bf16-$task \
    --output protocols/ruler-bf16-kitty-$task || break
done
```

Run (20 samples per task, the same first 20 as the RULER-20 native run):

```bash
sbatch --time=12:00:00 jobs/ruler.sh reference-kitty     protocols/ruler-bf16-kitty 20
sbatch --time=12:00:00 jobs/ruler.sh skylight-kitty-fake protocols/ruler-bf16-kitty 20
```

Results: `results/ruler-bf16-kitty-<task>-20/<backend>-<jobid>/run/`; the parity
check: `results/ruler-bf16-kitty-checks/<backend>-<jobid>/kitty.json`.

Before claiming reproduction, retain source/model/data manifests, component
checks, controls, per-example predictions, token traces, scores, and any remaining
numerical differences. If controls show substantial errors, diagnose them before
extending the benchmark.

## Outputs and measurement limits

- `run.json`: backend, protocol/code/package identities, CUDA kernel fingerprint,
  completion/failure state, score, elapsed time and peak GPU allocation.
- `raw_results.csv`, `metrics.json`, `config.json`: existing benchmark outputs.
- `token_trace.jsonl`: actual input hashes/lengths and generated token IDs.
- Probe `logits.pt`/`probe.json`: original teacher-forced logits and exact input
  sequence identities; no corpus text needs to be repeatedly pasted into chat.

The reference's HF cache contains **floating-point fake-quantized tensors**.
Skylight also retains its native HF cache alongside its quantized store. Peak
allocation therefore is not a comparable packed-cache compression ratio. Timing
is descriptive and includes differences in Python/model paths; this is not a
fused-kernel speed or memory-bandwidth reproduction experiment.

Failed scored runs are recorded and must use a new output directory on retry.
Per-example traces are flushed as contexts finish, but scores are finalized only
after all selected examples complete. This version does not implement partial
scored-run resume.

## Local offline checks

From this directory, with a compatible Torch/Transformers environment:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q tests
python verify_numerics.py --backend torch-cpu-oracle
```

The CPU oracle is explicitly labelled and prohibited on CUDA tensors. Production
scripts require the real pinned CUDA extension. See `VERIFICATION.md` for the
performed checks and remaining GPU validation.

## Sparse + Kitty (`kitty-sparse`, a copy of `kitty-reproduction`)

A separate folder so the running Kitty jobs (which re-check `project_state` before
every task) are untouched. Skylight is unchanged: its `ResearchAttention` quantizes
K/V first and the maskers select on the dequantized keys, exactly as for QuaRot KV4.

| Backend | Maskers | KV | Question |
|---|---|---|---|
| `skylight-kitty-fake-batched` | none | Kitty preset | one call |
| `skylight-oracle-kitty-fake` | sink 128 + local 128 + oracle top-k | Kitty preset | one call |
| `skylight-pq-kitty-fake` | sink 128 + local 128 + PQCache top-k (Fix B k-means) | Kitty preset | one call |

The question goes in ONE call, like the sparse runs (`quarot-sparse`) they are
paired with. Token-by-token feeding was needed only for the authors' cache, which
has no sparse version. `skylight-kitty-fake-batched` is the dense Kitty control fed
the same way, so the 2×2 is consistent:
interaction = (sparse+Kitty − sparse) − (Kitty-batched − native). Comparing it
with the token-by-token `skylight-kitty-fake` run also measures the effect of
question feeding alone. Tests: `tests/test_kitty_sparse.py`.

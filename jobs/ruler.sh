#!/bin/bash
#SBATCH --job-name=kitty-sparse
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=kitty-sparse-%j.out
#SBATCH --error=kitty-sparse-%j.err

# One backend over the RULER-32K tasks, one frozen protocol per task named
# <prefix>-<task>. A task whose run.json already says "complete" is skipped, so
# resubmitting the same command resumes after a time limit or a failed task.
# An interrupted task restarts from its first example (run_cwe.py never resumes
# inside a task). Override the task list with QUAROT_TASKS="cwe vt ...".
# Sparse backends (skylight-oracle*, skylight-pq*) need DENSITY as the 4th
# argument; it becomes part of the result folder name (<backend>-d<density>).
# The completion check matches <label>-<jobid> only, so skylight-kv4 never
# mistakes a skylight-kv4-fake folder for its own.
# Sparse + Kitty (skylight-oracle-kitty-fake, skylight-pq-kitty-fake) and the
# dense control skylight-kitty-fake-batched feed the question in one call.
# skylight-pq* backends also run verify_pq_kmeans.py (Fix B, bit-exact k-means).
# Kitty backends (reference-kitty, skylight-kitty-fake) run verify_kitty.py (exact
# Kitty codec + cache parity with the authors' code) instead of verify_numerics.py.
source jobs/common.sh
quarot_backend="${1:?Pass a backend: native, reference-fp16, skylight-fp16, reference-kv4, skylight-kv4, skylight-kv4-fake, skylight-oracle, skylight-oracle-kv4-fake, skylight-pq, skylight-pq-kv4-fake, reference-kitty, skylight-kitty-fake, skylight-kitty-fake-batched, skylight-oracle-kitty-fake, skylight-pq-kitty-fake}"
quarot_prefix="${2:?Pass the protocol prefix, e.g. protocols/ruler-fp16 (protocols named <prefix>-<task>)}"
quarot_samples="${3:-200}"
quarot_density="${4:-}"
quarot_label="$quarot_backend"
quarot_density_args=()
if [[ -n "$quarot_density" ]]; then
    quarot_label="${quarot_backend}-d${quarot_density}"
    quarot_density_args=(--density "$quarot_density")
fi
quarot_tasks="${QUAROT_TASKS:-cwe fwe niah_multikey_1 niah_multikey_2 niah_multikey_3 niah_multiquery niah_multivalue niah_single_1 niah_single_2 niah_single_3 qa_1 qa_2 vt}"

"$quarot_python" validate_gpu.py
quarot_checks="results/$(basename "$quarot_prefix")-checks/${quarot_label}-${SLURM_JOB_ID}"
if [[ "$quarot_backend" == *kitty* ]]; then
    "$quarot_python" verify_kitty.py --device cuda --skylight-root "$quarot_skylight_root" \
        --output "$quarot_checks/kitty.json"
else
    "$quarot_python" verify_numerics.py --backend cuda --skylight-root "$quarot_skylight_root" \
        --output "$quarot_checks/numerics.json"
fi
if [[ "$quarot_backend" == skylight-pq* ]]; then
    # Fix B: chunked k-means distance must equal Skylight's bit for bit on this GPU.
    "$quarot_python" verify_pq_kmeans.py --device cuda --skylight-root "$quarot_skylight_root" \
        --output "$quarot_checks/pq_kmeans.json"
fi

quarot_failed=""
for quarot_task in $quarot_tasks; do
    quarot_protocol="${quarot_prefix}-${quarot_task}"
    quarot_base="results/$(basename "$quarot_protocol")-${quarot_samples}"
    if grep -qs '"status": "complete"' "$quarot_base/${quarot_label}"-[0-9]*/run/run.json; then
        echo "SKIP $quarot_task: already complete under $quarot_base"
        continue
    fi
    echo "RUN $quarot_task -> $quarot_base/${quarot_label}-${SLURM_JOB_ID} ($(date))"
    if ! "$quarot_python" -u run_cwe.py --backend "$quarot_backend" --protocol "$quarot_protocol" \
        --skylight-root "$quarot_skylight_root" --samples "$quarot_samples" \
        ${quarot_density_args[@]+"${quarot_density_args[@]}"} --output "$quarot_base/${quarot_label}-${SLURM_JOB_ID}/run"; then
        echo "FAILED $quarot_task (see its run.json and the .err file)"
        quarot_failed="$quarot_failed $quarot_task"
    fi
done
if [[ -n "$quarot_failed" ]]; then
    echo "FAILED TASKS:$quarot_failed"
    exit 1
fi
echo "ALL TASKS COMPLETE for $quarot_label ($(date))"

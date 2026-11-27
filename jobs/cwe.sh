#!/bin/bash
#SBATCH --job-name=quarot-cwe
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=quarot-cwe-%j.out
#SBATCH --error=quarot-cwe-%j.err

source jobs/common.sh
quarot_backend="${1:?Pass a backend: native, reference-fp16, skylight-fp16, reference-kv4, skylight-kv4, skylight-kv4-fake}"
quarot_samples="${2:-3}"
quarot_protocol="${3:?Pass a protocol directory, e.g. protocols/cwe-fp16-v3 or protocols/cwe-bf16}"
# The protocol name (which encodes its model dtype) keeps FP16/BF16 results apart.
quarot_output="results/$(basename "$quarot_protocol")-${quarot_samples}/${quarot_backend}-${SLURM_JOB_ID}"
"$quarot_python" validate_gpu.py
"$quarot_python" verify_numerics.py --backend cuda --skylight-root "$quarot_skylight_root" \
    --output "$quarot_output/numerics.json"
# run_cwe refuses an already-existing directory; keep gate evidence alongside it.
"$quarot_python" -u run_cwe.py --backend "$quarot_backend" --protocol "$quarot_protocol" \
    --skylight-root "$quarot_skylight_root" --samples "$quarot_samples" --output "$quarot_output/run"

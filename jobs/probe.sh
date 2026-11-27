#!/bin/bash
#SBATCH --job-name=quarot-probe
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=quarot-probe-%j.out
#SBATCH --error=quarot-probe-%j.err

source jobs/common.sh
quarot_protocol="${1:-protocols/cwe}"
quarot_output="results/probe-${SLURM_JOB_ID}"
"$quarot_python" validate_gpu.py
"$quarot_python" verify_numerics.py --backend cuda --skylight-root "$quarot_skylight_root" \
    --output "$quarot_output/numerics.json"
# A fresh interpreter/model for each backend prevents singleton/model mutation
# from leaking across runs. These are probes, not scored CWE generations.
for quarot_backend in native reference-fp16 skylight-fp16 reference-kv4 skylight-kv4; do
    "$quarot_python" -u probe_model.py --backend "$quarot_backend" --protocol "$quarot_protocol" \
        --skylight-root "$quarot_skylight_root" --output "$quarot_output/$quarot_backend"
done
"$quarot_python" compare_probes.py "$quarot_output/native" "$quarot_output/reference-fp16" \
    --output "$quarot_output/rotation-control.json"
"$quarot_python" compare_probes.py "$quarot_output/native" "$quarot_output/skylight-fp16" \
    --output "$quarot_output/attention-control.json"
"$quarot_python" compare_probes.py "$quarot_output/reference-kv4" "$quarot_output/skylight-kv4" \
    --output "$quarot_output/kv4-comparison.json"

# Source only from batch scripts submitted from the project root.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TMPDIR="$HOME/quarot-job-tmp/${SLURM_JOB_ID}"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"
source scripts/toolchain_env.sh
source scripts/python_headers_env.sh
quarot_python="$HOME/quarot-reference-venv/bin/python"
# No default: job 411562 silently fell back to the old ~/skylight-research checkout.
quarot_skylight_root="${QUAROT_SKYLIGHT_ROOT:?export QUAROT_SKYLIGHT_ROOT=\$HOME/skylight-quarot-check before sbatch}"
if [[ ! -x "$quarot_python" ]]; then
    echo "Missing reference venv interpreter: $quarot_python" >&2
    exit 1
fi
hostname
nvidia-smi
"$quarot_python" --version

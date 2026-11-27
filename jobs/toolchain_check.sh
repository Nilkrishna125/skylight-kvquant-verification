#!/bin/bash
#SBATCH --job-name=quarot-toolchain
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=2G
#SBATCH --time=00:03:00
#SBATCH --output=quarot-toolchain-%j.out
#SBATCH --error=quarot-toolchain-%j.err

# Discovery only: no packages are installed and no source files are changed.
# An unsuccessful/timeout search is explicitly inconclusive.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
export TMPDIR="$HOME/quarot-job-tmp/${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" || exit 1
quarot_candidates="$TMPDIR/nvcc-candidates.txt"
: > "$quarot_candidates"

hostname
printf 'CUDA_HOME=%s\nCUDA_PATH=%s\n' "${CUDA_HOME:-unset}" "${CUDA_PATH:-unset}"
printf 'Compiler commands currently available:\n'
for quarot_command in nvcc gcc g++ cc c++ nvc nvc++; do
    if command -v "$quarot_command"; then
        "$quarot_command" --version 2>&1 | head -n 3
    fi
done
if command -v nvcc >/dev/null 2>&1; then
    command -v nvcc >> "$quarot_candidates"
fi

# Inspect likely locations immediately, before a potentially slow shared-disk search.
for quarot_candidate in \
    "${CUDA_HOME:-}/bin/nvcc" \
    "${CUDA_PATH:-}/bin/nvcc" \
    /usr/local/cuda*/bin/nvcc \
    /opt/cuda*/bin/nvcc \
    /opt/nvidia/hpc_sdk/*/*/cuda/bin/nvcc \
    /opt/nvidia/hpc_sdk/*/*/cuda/*/bin/nvcc; do
    if [[ -x "$quarot_candidate" ]]; then
        printf '%s\n' "$quarot_candidate" >> "$quarot_candidates"
    fi
done

# The manual lists NVHPC compilers, whose registered paths may point to an SDK
# containing CUDA even when no separate Spack package named "cuda" exists.
for quarot_registry in \
    /lustre-flash/apps/spack/etc/spack/compilers.yaml \
    /lustre-flash/apps/spack/etc/spack/linux/compilers.yaml \
    /etc/spack/compilers.yaml \
    "$HOME/.spack/compilers.yaml" \
    "$HOME/.spack/linux/compilers.yaml"; do
    if [[ -r "$quarot_registry" ]]; then
        printf 'Compiler registry: %s\n' "$quarot_registry"
        sed -n '1,220p' "$quarot_registry"
    fi
done

printf 'Searching shared and compute-node installations (maximum 60 seconds)...\n'
timeout 60s find /lustre-flash/apps /opt/nvidia /usr/local \
    -maxdepth 14 -name nvcc -print \
    >> "$quarot_candidates" 2> "$TMPDIR/nvcc-find-errors.txt"
quarot_search_status=$?
printf 'Search exit status: %s (124 means timed out; nonzero results are incomplete).\n' "$quarot_search_status"
head -n 12 "$TMPDIR/nvcc-find-errors.txt"

printf 'Discovered compiler paths and versions:\n'
sort -u "$quarot_candidates" > "$TMPDIR/nvcc-paths.txt"
quarot_found=0
while IFS= read -r quarot_candidate; do
    if [[ -x "$quarot_candidate" ]]; then
        quarot_found=1
        printf 'nvcc path: %s\n' "$quarot_candidate"
        "$quarot_candidate" --version
    fi
done < "$TMPDIR/nvcc-paths.txt"
if [[ "$quarot_found" == 0 ]]; then
    printf 'No executable nvcc found by these checks. This does not prove the node has no toolkit.\n'
fi

quarot_python="$HOME/quarot-reference-venv/bin/python"
if [[ -x "$quarot_python" ]]; then
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$quarot_python" - <<'PY'
import torch
from torch.utils.cpp_extension import CUDA_HOME

print("Torch:", torch.__version__)
print("Torch CUDA build:", torch.version.cuda)
print("CUDA_HOME detected by Torch:", CUDA_HOME)
PY
fi
printf 'Discovery finished; no build or package installation was attempted.\n'

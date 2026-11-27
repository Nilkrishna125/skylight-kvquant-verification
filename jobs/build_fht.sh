#!/bin/bash
#SBATCH --job-name=quarot-build
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=quarot-build-%j.out
#SBATCH --error=quarot-build-%j.err

source jobs/common.sh
"$quarot_python" scripts/check_python_headers.py
export PATH="$HOME/quarot-reference-venv/bin:$PATH"
if [[ -n "${CUDA_HOME:-}" && -x "$CUDA_HOME/bin/nvcc" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
elif command -v nvcc >/dev/null 2>&1; then
    quarot_nvcc="$(readlink -f "$(command -v nvcc)")"
    export CUDA_HOME="$(dirname "$(dirname "$quarot_nvcc")")"
elif [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.8
    export PATH="$CUDA_HOME/bin:$PATH"
else
    echo "CUDA compiler nvcc is unavailable. nvidia-smi's CUDA number is driver capability, not a compiler." >&2
    echo "Supply the site's CUDA 12.8 toolkit path via CUDA_HOME; do not alter upstream source to bypass this check." >&2
    exit 2
fi
nvcc --version
"${CC:-gcc}" --version
"${CXX:-g++}" --version
if ! nvcc --version | grep -q 'release 12.8'; then
    echo "This environment is pinned to the CUDA 12.8 compiler to match Torch cu128." >&2
    exit 2
fi
export MAX_JOBS=2
export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
export PIP_NO_INDEX=1
"$quarot_python" -m pip install --no-deps --no-build-isolation -e upstream/QuaRot/third-party/fast-hadamard-transform
"$quarot_python" validate_gpu.py
"$quarot_python" verify_numerics.py --backend cuda --skylight-root "$quarot_skylight_root" \
    --output "build-numerics-${SLURM_JOB_ID}.json"

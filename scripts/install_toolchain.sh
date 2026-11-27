#!/bin/bash
# Install a pinned toolchain into this user's home; no sudo, driver, or venv edits.
set -euo pipefail
quarot_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
quarot_prefix="${QUAROT_TOOLCHAIN_ROOT:-$HOME/quarot-toolchain}"
quarot_tools="$HOME/.local/share/quarot-tools"
quarot_cache="$HOME/.cache/quarot-micromamba"
quarot_lock="$quarot_project/toolchain/linux-64.lock"
quarot_archive="$quarot_tools/micromamba-2.0.5-1.tar.bz2"
quarot_archive_sha=ff1a10b46e9ee673bb672ac464d4787b4e9c3569b75816a56f76dddc0b1f07fc
quarot_dry_run=0
if [[ "${1:-}" == --dry-run ]]; then
    quarot_dry_run=1
elif [[ $# != 0 ]]; then
    echo 'Usage: bash scripts/install_toolchain.sh [--dry-run]' >&2
    exit 2
fi
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'This lock file is for Linux x86_64 only.' >&2
    exit 2
fi
if [[ "$quarot_prefix" != /* || "$quarot_prefix" == / || "$quarot_prefix" == "$HOME" ]]; then
    echo 'Select a dedicated absolute toolchain prefix, not HOME or /.' >&2
    exit 2
fi
mkdir -p "$quarot_tools" "$quarot_cache"
printf 'Destination: %s\nPackage download: about 2 GiB; allow space for extraction/cache too.\n' "$quarot_prefix"
df -h "$HOME"
if [[ ! -f "$quarot_archive" ]]; then
    curl -fL --retry 3 --connect-timeout 20 \
        https://micro.mamba.pm/api/micromamba/linux-64/2.0.5 \
        -o "$quarot_archive.part"
    mv "$quarot_archive.part" "$quarot_archive"
fi
printf '%s  %s\n' "$quarot_archive_sha" "$quarot_archive" | sha256sum --check
tar -xjf "$quarot_archive" -C "$quarot_tools" bin/micromamba
"$quarot_tools/bin/micromamba" --version

quarot_command=create
if [[ -d "$quarot_prefix/conda-meta" ]]; then
    quarot_command=install
elif [[ -e "$quarot_prefix" ]]; then
    printf 'Prefix already exists and is not a Conda environment: %s\n' "$quarot_prefix" >&2
    echo 'Use a fresh dedicated QUAROT_TOOLCHAIN_ROOT; existing files were not removed.' >&2
    exit 2
fi
quarot_flags=()
if [[ "$quarot_dry_run" == 1 ]]; then
    quarot_flags+=(--dry-run)
fi
MAMBA_ROOT_PREFIX="$quarot_cache" "$quarot_tools/bin/micromamba" \
    "$quarot_command" --no-rc --yes --prefix "$quarot_prefix" \
    --file "$quarot_lock" "${quarot_flags[@]}"
if [[ "$quarot_dry_run" == 1 ]]; then
    echo 'Dry run finished; the toolchain was not installed.'
    exit 0
fi

export LD_LIBRARY_PATH="$quarot_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$quarot_prefix/bin/nvcc" --version
"$quarot_prefix/bin/x86_64-conda-linux-gnu-g++" --version
# NVIDIA's native Conda layout is configured by toolchain_env.sh. Validate the
# real target headers rather than inventing compatibility symlinks.
for quarot_header in cuda_runtime.h cublas_v2.h cusparse.h cusolverDn.h; do
    if [[ ! -r "$quarot_prefix/targets/x86_64-linux/include/$quarot_header" ]]; then
        printf 'Toolchain layout needs inspection; missing targets/x86_64-linux/include/%s\n' "$quarot_header" >&2
        exit 2
    fi
done
cp "$quarot_lock" "$quarot_prefix/quarot-packages.lock"
sha256sum "$quarot_lock" > "$quarot_prefix/.quarot-toolchain-ready"
source "$quarot_project/scripts/toolchain_env.sh"
printf 'Toolchain ready: CUDA_HOME=%s\nCC=%s\nCXX=%s\n' "$CUDA_HOME" "$CC" "$CXX"
echo 'Submit jobs/build_fht.sh next. No QuaRot CUDA build or GPU validation has run yet.'

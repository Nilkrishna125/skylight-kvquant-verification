#!/bin/bash
# Obtain exact CPython 3.11.7 development headers without replacing the runtime.
set -euo pipefail
quarot_project="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
quarot_python="${QUAROT_PYTHON:-$HOME/quarot-reference-venv/bin/python}"
quarot_headers_root="${QUAROT_PYTHON_HEADERS_ROOT:-$HOME/quarot-python-headers}"
quarot_headers_cache="${QUAROT_PYTHON_HEADERS_CACHE:-$HOME/.cache/quarot-python-headers}"
quarot_micromamba="$HOME/.local/share/quarot-tools/bin/micromamba"
quarot_python_version="$("$quarot_python" -c 'import platform; print(platform.python_version())')"
if [[ "$quarot_python_version" != 3.11.7 || "$(uname -m)" != x86_64 || "$(uname -s)" != Linux ]]; then
    echo 'The fallback headers are pinned to Linux x86_64 CPython 3.11.7.' >&2
    exit 2
fi
if [[ "$quarot_headers_root" != /* || "$quarot_headers_root" == / || "$quarot_headers_root" == "$HOME" ]]; then
    echo 'Use a dedicated absolute Python-header prefix.' >&2
    exit 2
fi
mkdir -p "$quarot_headers_root/include" "$quarot_headers_cache"
# Prefer headers belonging to the actual base interpreter when readable on login.
quarot_native_include="$("$quarot_python" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
if [[ -r "$quarot_native_include/Python.h" ]]; then
    cp -a "$quarot_native_include/." "$quarot_headers_root/include/python3.11/"
    printf 'Header source: %s\n' "$quarot_native_include" > "$quarot_headers_root/SOURCE.txt"
else
    if [[ ! -x "$quarot_micromamba" ]]; then
        echo 'Missing micromamba extractor from the private toolchain setup.' >&2
        exit 2
    fi
    quarot_archive="$quarot_headers_cache/python-3.11.7-hab00c5b_1_cpython.conda"
    if [[ ! -f "$quarot_archive" ]]; then
        curl -fL --retry 3 --connect-timeout 20 \
            https://conda.anaconda.org/conda-forge/linux-64/python-3.11.7-hab00c5b_1_cpython.conda \
            -o "$quarot_archive.part"
        mv "$quarot_archive.part" "$quarot_archive"
    fi
    printf '%s  %s\n' 8266801d3f21ae3018b997dcd05503b034016a3335aa3ab5b8c3f482af1e6580 "$quarot_archive" | sha256sum --check
    quarot_extracted="$quarot_headers_cache/extracted"
    "$quarot_micromamba" package extract --no-rc "$quarot_archive" "$quarot_extracted"
    cp -a "$quarot_extracted/include/python3.11/." "$quarot_headers_root/include/python3.11/"
    printf '%s\n' 'CPython 3.11.7, conda-forge/linux-64, build hab00c5b_1_cpython' \
        'SHA256: 8266801d3f21ae3018b997dcd05503b034016a3335aa3ab5b8c3f482af1e6580' \
        > "$quarot_headers_root/SOURCE.txt"
fi
source "$quarot_project/scripts/toolchain_env.sh"
"$quarot_python" "$quarot_project/scripts/check_python_headers.py" \
    --include "$quarot_headers_root/include/python3.11"
printf '%s\n' "$quarot_python_version" > "$quarot_headers_root/.quarot-python-headers-ready"
echo 'Python headers ready. Submit jobs/build_fht.sh again.'

# Only expose headers. Never put the extracted package's Python executable or
# libpython directory on PATH/LD_LIBRARY_PATH; keep the reference runtime intact.
quarot_python_headers_root="${QUAROT_PYTHON_HEADERS_ROOT:-$HOME/quarot-python-headers}"
if [[ -n "${QUAROT_PYTHON_INCLUDE:-}" ]]; then
    if [[ ! -r "$QUAROT_PYTHON_INCLUDE/Python.h" ]]; then
        echo "Missing Python.h under QUAROT_PYTHON_INCLUDE=$QUAROT_PYTHON_INCLUDE" >&2
        return 1
    fi
elif [[ -f "$quarot_python_headers_root/.quarot-python-headers-ready" ]]; then
    export QUAROT_PYTHON_INCLUDE="$quarot_python_headers_root/include/python3.11"
fi
if [[ -n "${QUAROT_PYTHON_INCLUDE:-}" ]]; then
    export CPATH="$QUAROT_PYTHON_INCLUDE${CPATH:+:$CPATH}"
    export CPPFLAGS="-I$QUAROT_PYTHON_INCLUDE ${CPPFLAGS:-}"
    export CXXFLAGS="-I$QUAROT_PYTHON_INCLUDE ${CXXFLAGS:-}"
fi

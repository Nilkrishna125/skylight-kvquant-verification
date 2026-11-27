#!/usr/bin/env python3
"""Compile/import a tiny C-API module using this interpreter before a CUDA build.

Require matching version, debug/trace/pymalloc flags and pointer width.
This is a build prerequisite check, not a QuaRot numerical correctness test.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import sysconfig
import tempfile


def flag(name):
    return int(bool(int(sysconfig.get_config_var(name) or 0)))


def check(include=None):
    if sys.implementation.name != "cpython" or sys.platform != "linux":
        raise RuntimeError("This extension preflight supports Linux CPython")
    if include is not None and not (Path(include) / "Python.h").is_file():
        raise RuntimeError(
            f"Python.h is unavailable in the requested include directory: {include}"
        )
    candidates = [
        include,
        os.environ.get("QUAROT_PYTHON_INCLUDE"),
        sysconfig.get_path("include"),
        sysconfig.get_path("platinclude"),
    ]
    candidates.extend(os.environ.get("CPATH", "").split(os.pathsep))
    header = next(
        (
            Path(p) / "Python.h"
            for p in candidates
            if p and (Path(p) / "Python.h").is_file()
        ),
        None,
    )
    if header is None:
        raise RuntimeError(
            "Python.h is unavailable. Run bash scripts/install_python_headers.sh "
            "on the login node, then resubmit this build."
        )
    major, minor, micro = sys.version_info[:3]
    source = "\n".join(
        [
            "#define PY_SSIZE_T_CLEAN",
            "#include <Python.h>",
            f'static_assert(PY_MAJOR_VERSION == {major} && PY_MINOR_VERSION == {minor} && PY_MICRO_VERSION == {micro}, "Python header version differs from interpreter");',
            f'static_assert(SIZEOF_VOID_P == {struct.calcsize("P")}, "Python pointer-width mismatch");',
            *[
                f"#ifndef {name}\n#define {name} 0\n#endif\n"
                f'static_assert({name} == {flag(name)}, "Python build-flag mismatch: {name}");'
                for name in ("Py_DEBUG", "Py_TRACE_REFS", "WITH_PYMALLOC")
            ],
            'static PyObject* probe(PyObject*, PyObject*) { return Py_BuildValue("(sinn)", PY_VERSION, 42, (Py_ssize_t)sizeof(PyObject), (Py_ssize_t)sizeof(PyVarObject)); }',
            'static PyMethodDef methods[] = {{"probe", probe, METH_NOARGS, nullptr}, {nullptr, nullptr, 0, nullptr}};',
            'static PyModuleDef definition = {PyModuleDef_HEAD_INIT, "_quarot_header_probe", nullptr, -1, methods};',
            "PyMODINIT_FUNC PyInit__quarot_header_probe() { return PyModule_Create(&definition); }",
        ]
    )
    with tempfile.TemporaryDirectory(prefix="quarot-python-headers-") as directory:
        directory = Path(directory)
        cpp = directory / "probe.cpp"
        module_path = directory / (
            "_quarot_header_probe" + sysconfig.get_config_var("EXT_SUFFIX")
        )
        cpp.write_text(source)
        compiler = shlex.split(os.environ.get("CXX", "c++"))
        command = [
            *compiler,
            "-std=c++17",
            "-shared",
            "-fPIC",
            "-I",
            str(header.parent),
            str(cpp),
            "-o",
            str(module_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Python header compile check failed:\n{result.stderr}")
        spec = importlib.util.spec_from_file_location(
            "_quarot_header_probe", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        observed = module.probe()
        expected = (
            f"{major}.{minor}.{micro}",
            42,
            object.__basicsize__,
            tuple.__basicsize__,
        )
        if observed != expected:
            raise RuntimeError(
                f"Python C-API smoke test differs: {observed!r} != {expected!r}"
            )
    print(
        f"PASS: Python {major}.{minor}.{micro} headers, build flags and C-API import: {header.parent}"
    )
    return header.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include", type=Path)
    args = parser.parse_args()
    try:
        check(args.include)
    except (OSError, RuntimeError, ImportError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

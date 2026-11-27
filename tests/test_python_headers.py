"""Exercise the actual CPU extension build/import preflight, without CUDA."""

import importlib.util
import shutil
from pathlib import Path
import sysconfig

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/check_python_headers.py"
spec = importlib.util.spec_from_file_location("quarot_header_check", PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_missing_explicit_headers_fail_instead_of_using_unrelated_headers(tmp_path):
    with pytest.raises(RuntimeError, match="requested include directory"):
        module.check(tmp_path / "missing")


def test_native_headers_compile_and_import_a_real_extension():
    include = Path(sysconfig.get_path("include"))
    if not (include / "Python.h").is_file() or shutil.which("c++") is None:
        pytest.skip("Native development headers/compiler not installed")
    assert module.check(include) == include


def test_headers_for_another_python_version_fail_before_import(tmp_path):
    include = Path(sysconfig.get_path("include"))
    if not (include / "Python.h").is_file() or shutil.which("c++") is None:
        pytest.skip("Native development headers/compiler not installed")
    target = tmp_path / "headers"
    shutil.copytree(include, target)
    patchlevel = target / "patchlevel.h"
    text = patchlevel.read_text()
    import re

    text = re.sub(r"(#define\s+PY_MINOR_VERSION\s+)\d+", r"\g<1>99", text)
    patchlevel.write_text(text)
    with pytest.raises(RuntimeError, match="compile check failed"):
        module.check(target)

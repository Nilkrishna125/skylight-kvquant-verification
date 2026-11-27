"""Load verified upstream definitions without importing the old CLI dependencies.

No numerical function is rewritten. Only imports/unused definitions are omitted.
The administrative cleanup callback is a no-op (no effect on tensor values).
The CPU Hadamard is an explicitly labelled algebra oracle, never a GPU fallback.
"""

import ast
import hashlib
import math
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
REVISION = "5008669b08c1f11f9b64d52d16fddd47ca754c5a"
FHT_REVISION = "4ea722e434e3d4f2a14522341959ebdbe62be2de"
HASHES = {
    "fake_quant/quant_utils.py": "de0aa3a7abf0acb6371beadae16cb7dfa5cbdb9db7e3872da41670cfa5dee57e",
    "fake_quant/rotation_utils.py": "e1d24439367b933d0f0b6c6a9ce82c79a0fcb82f6bd4d43f4086348af32d54f3",
    "fake_quant/hadamard_utils.py": "dd3596b49fae635be59398bebb4a87ede2f0b7a72a7b461752fce799262b2d2f",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources(root=None):
    root = Path(root or ROOT / "upstream/QuaRot").resolve()
    head = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != REVISION:
        raise RuntimeError(f"Upstream must be at {REVISION}, found {head}")
    for name, expected in HASHES.items():
        if sha256(root / name) != expected:
            raise RuntimeError(f"Upstream source changed: {name}")
    return root


def torch_hadamard_oracle(x, scale=1.0):
    """Out-of-place Sylvester butterfly, for CPU algebra tests ONLY."""
    if x.device.type != "cpu":
        raise RuntimeError(
            "The torch oracle is CPU-only; GPU runs require the upstream FHT extension"
        )
    n = x.shape[-1]
    if n < 1 or n & (n - 1):
        raise ValueError("The oracle requires a power-of-two last dimension")
    y = x.contiguous().clone()
    width = 1
    while width < n:
        z = y.reshape(*y.shape[:-1], -1, 2, width)
        a, b = z[..., 0, :], z[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape_as(y)
        width *= 2
    return y * scale


def _definitions(path, namespace, names=None):
    tree = ast.parse(path.read_text())
    nodes = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and (names is None or n.name in names)
    ]
    if names is not None and {n.name for n in nodes} != set(names):
        raise RuntimeError(f"Missing upstream definitions in {path}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return SimpleNamespace(**namespace)


def load_upstream(*, backend="cuda", root=None):
    root = verify_sources(root)
    if backend == "cuda":
        import fast_hadamard_transform as fht
        import fast_hadamard_transform_cuda as extension

        # Fail closed if a different installation shadows the pinned checkout.
        expected = root / "third-party/fast-hadamard-transform"
        location = Path(fht.__file__).resolve()
        if not location.is_relative_to(expected.resolve()):
            raise RuntimeError(
                f"FHT is not imported from the pinned editable checkout: {location}"
            )
        binary_location = Path(extension.__file__).resolve()
        if not binary_location.is_relative_to(expected.resolve()):
            raise RuntimeError(
                f"FHT CUDA binary is outside the pinned editable checkout: {binary_location}"
            )
        head = subprocess.check_output(
            ["git", "-C", str(expected), "rev-parse", "HEAD"], text=True
        ).strip()
        if head != FHT_REVISION:
            raise RuntimeError(f"Wrong fast-hadamard-transform revision: {head}")
        subprocess.run(
            ["git", "-C", str(expected), "diff", "--exit-code", "HEAD", "--"],
            check=True,
            capture_output=True,
        )
        kernel = {
            "source_revision": head,
            "extension_sha256": sha256(extension.__file__),
            "interface_sha256": sha256(
                location.parent / "fast_hadamard_transform_interface.py"
            ),
        }
    elif backend == "torch-cpu-oracle":
        fht = SimpleNamespace(hadamard_transform=torch_hadamard_oracle)
        kernel = {"kind": "CPU algebra oracle; not the upstream CUDA kernel"}
    else:
        raise ValueError(f"Unknown Hadamard backend: {backend}")
    common = {"torch": torch, "math": math, "fast_hadamard_transform": fht}
    had = _definitions(root / "fake_quant/hadamard_utils.py", dict(common))
    numerical = {
        "get_minq_maxq",
        "asym_quant",
        "asym_dequant",
        "asym_quant_dequant",
        "sym_quant",
        "sym_dequant",
        "sym_quant_dequant",
        "ActQuantizer",
        "ActQuantWrapper",
    }
    quant = _definitions(
        root / "fake_quant/quant_utils.py",
        {
            **common,
            "hadamard_utils": had,
            "utils": SimpleNamespace(cleanup_memory=lambda **kwargs: None),
        },
        numerical,
    )
    rotation = _definitions(
        root / "fake_quant/rotation_utils.py",
        {
            **common,
            "quant_utils": quant,
            "is_pow2": had.is_pow2,
            "hadamard_transform": fht.hadamard_transform,
        },
        {"QKRotationWrapper"},
    )
    return SimpleNamespace(
        quant=quant,
        had=had,
        rotation=rotation,
        fht=fht,
        backend=backend,
        root=root,
        kernel=kernel,
    )

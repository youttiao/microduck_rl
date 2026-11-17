"""On linux-aarch64 (DGX Spark / GB10) PyPI's torch wheel is CPU-ONLY:
torch.version.cuda is None -> torch.cuda.device_count() == 0 -> mjlab's
select_gpus() indexes an empty list and dies with
`IndexError: list index out of range` BEFORE the first training step
(mjlab/utils/gpu.py:70).

The fix (pyproject.toml) routes torch to PyTorch's CUDA index, on aarch64
only. It has two SILENT break points, locked in by these tests — in both
cases `uv sync` succeeds and you only find out when you launch a run:

1. `torch` must stay a DIRECT dependency: uv applies [tool.uv.sources] to
   direct dependencies only, so deleting the `torch==...` line (which looks
   redundant, since torch already comes in via mjlab/rsl_rl) makes the
   source binding a no-op without any warning.
2. The x86_64 resolution must stay on PyPI, otherwise HF Jobs silently
   switch wheels.

Windows x86_64 has the same CPU-only trap for a different reason: the
nvidia-*-cu12 dependencies that carry CUDA on Linux do not exist on
Windows, where a torch wheel is self-contained — and PyPI's Windows wheel
is the CPU one. win32 therefore gets its own route to the CUDA index, like
aarch64. HF Jobs (linux-x86_64) still resolves from PyPI, which is what
test_x86_64_resolution_stays_on_pypi guards.
"""

import platform
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_CUDA_INDEX = "https://download.pytorch.org/whl/cu"


def _packages(name):
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    return [p for p in lock["package"] if p["name"] == name]


def _registry(pkg):
    return pkg.get("source", {}).get("registry", "")


def _markers(pkg):
    return " ".join(pkg.get("resolution-markers", []))


def _aarch64_entry(pkgs):
    """The entry whose resolution-markers SELECT linux-aarch64."""
    hits = [
        p
        for p in pkgs
        if "platform_machine == 'aarch64'" in _markers(p)
        and "sys_platform == 'linux'" in _markers(p)
    ]
    assert len(hits) == 1, f"expected 1 aarch64 entry, found {len(hits)}"
    return hits[0]


def test_torch_is_a_direct_dependency():
    """Without this, [tool.uv.sources] for torch is a silent no-op."""
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = pyproject["project"]["dependencies"]
    assert any(d.split("=")[0].split("[")[0].strip() == "torch" for d in deps), (
        "torch must stay in [project.dependencies]: uv applies "
        "[tool.uv.sources] to DIRECT dependencies only. Removing it silently "
        "drops aarch64 back onto PyPI's CPU-only wheel."
    )


def test_torch_source_is_pinned_to_a_cuda_index_on_aarch64():
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    uv_cfg = pyproject["tool"]["uv"]
    assert "torch" in uv_cfg.get("sources", {}), (
        "[tool.uv.sources] no longer has a torch entry -> aarch64 falls back "
        "to PyPI's CPU wheel and `train` dies with IndexError in select_gpus()."
    )
    sources = uv_cfg["sources"]["torch"]
    indexes = {p["name"]: p["url"] for p in uv_cfg.get("index", [])}
    # The aarch64 route must still be there — it is the one this file was
    # written for.
    assert any("aarch64" in src["marker"] for src in sources), (
        "the aarch64 torch source is gone -> aarch64 falls back to PyPI's "
        "CPU-only wheel and `train` dies with IndexError in select_gpus()."
    )
    # Every platform-scoped route must name a PyTorch CUDA index. win32 joins
    # aarch64 here for the same reason: PyPI's Windows torch wheel is
    # CPU-ONLY (the nvidia-*-cu12 dependency mechanism that carries CUDA on
    # Linux does not exist on Windows, where a torch wheel is self-contained),
    # so Windows needs its own route to the CUDA index.
    for src in sources:
        assert indexes[src["index"]].startswith(_CUDA_INDEX), (
            f"index {src['index']} is not a PyTorch CUDA index"
        )


def test_lockfile_routes_aarch64_torch_to_cuda_wheels():
    torch_pkgs = _packages("torch")
    aarch64 = _aarch64_entry(torch_pkgs)
    assert _registry(aarch64).startswith(_CUDA_INDEX), (
        f"torch on aarch64 comes from {_registry(aarch64)!r} — a CPU wheel. "
        "Re-run `uv lock` after checking [tool.uv.sources]."
    )
    wheels = " ".join(w["url"] for w in aarch64["wheels"])
    assert "aarch64" in wheels, "no aarch64 wheel in the aarch64 torch entry"
    assert "%2Bcu" in wheels or "+cu" in wheels, (
        "the aarch64 wheel has no +cuXXX local version -> CPU build"
    )


def test_x86_64_resolution_stays_on_pypi():
    """HF Jobs run on linux-x86_64: their resolution must not move.

    Windows x86_64 is a different platform and is deliberately NOT covered
    here: PyPI's Windows torch wheel is CPU-only (Windows has no
    nvidia-*-cu12 dependency mechanism — a torch wheel there is
    self-contained), so win32 is routed to the CUDA index exactly like
    aarch64. This test guards the platforms that must stay on PyPI:
    linux-x86_64 (HF Jobs) and macOS.
    """
    others = [
        p
        for p in _packages("torch")
        if "platform_machine == 'aarch64'" not in _markers(p)
        and "sys_platform == 'win32'" not in _markers(p)
    ]
    assert others, "no torch entry found for the platforms that must stay on PyPI"
    for pkg in others:
        assert _registry(pkg) == "https://pypi.org/simple", (
            f"x86_64 torch moved to {_registry(pkg)!r} — HF Jobs would switch "
            "wheels."
        )
        assert "+cu" not in pkg["version"], "x86_64 torch must not be CUDA-pinned"


def test_win32_resolution_uses_a_cuda_index():
    """Windows must not resolve torch to PyPI's CPU-only wheel.

    `pip install torch` on Windows from PyPI yields 2.9.1+cpu with
    torch.version.cuda is None, so torch.cuda.device_count() == 0 and
    mjlab's select_gpus() indexes an empty list -> IndexError before
    training starts (mjlab/utils/gpu.py:70). The same failure mode as
    aarch64, for the same reason, with a different cause: Linux carries
    CUDA in the nvidia-*-cu12 dependencies, Windows carries it inside the
    torch wheel itself — and PyPI's Windows wheel is the CPU one.
    """
    win32 = [
        p for p in _packages("torch") if "sys_platform == 'win32'" in _markers(p)
    ]
    assert win32, "no win32-scoped torch entry -> Windows gets PyPI's CPU-only wheel"
    for pkg in win32:
        assert _registry(pkg).startswith(_CUDA_INDEX), (
            f"win32 torch comes from {_registry(pkg)!r} — a CPU wheel. "
            "Re-run `uv lock` after checking [tool.uv.sources]."
        )
        assert "+cu" in pkg["version"], "the win32 wheel has no +cuXXX local version"
    # torchvision must follow torch onto the CUDA index, or a CPU torchvision
    # ends up next to a CUDA torch.
    tv = [
        p
        for p in _packages("torchvision")
        if "sys_platform == 'win32'" in _markers(p)
    ]
    assert tv, "no win32-scoped torchvision entry"
    for pkg in tv:
        assert _registry(pkg).startswith(_CUDA_INDEX), (
            f"win32 torchvision comes from {_registry(pkg)!r} — a CPU wheel."
        )


def test_torch_version_identical_across_platforms():
    """The fix changes only the wheel's SOURCE, not its version: the CUDA
    index carries newer builds than the PyPI pin, so a `>=` drags torch
    2.9.1 -> 2.13.0 with nothing having validated that bump."""
    versions = {p["version"].split("+")[0] for p in _packages("torch")}
    assert len(versions) == 1, f"torch versions diverge across platforms: {versions}"


def _on_spark():
    return (
        sys.platform == "linux"
        and platform.machine() == "aarch64"
        and shutil.which("nvidia-smi") is not None
        and subprocess.run(["nvidia-smi"], capture_output=True).returncode == 0
    )


@pytest.mark.skipif(not _on_spark(), reason="not a linux-aarch64 machine with a GPU")
def test_installed_torch_actually_sees_the_gpu():
    """Direct reproduction of the crash: this is exactly what select_gpus() reads."""
    import torch

    assert torch.cuda.device_count() > 0, (
        f"torch {torch.__version__} (cuda={torch.version.cuda}) sees no GPU "
        "although nvidia-smi reports one -> select_gpus() will raise IndexError."
    )

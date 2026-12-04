"""Startup tolerates an absent sgl-kernel-npu but not a broken install.

Importing the HTTP entrypoint reached modules that imported ``sgl_kernel_npu``
at module level without a guard, so an Ascend image without the package could
not start the server. The guards added there accept only a missing root
package: a package that is installed but fails to import, or that lacks a
symbol a guarded import names, still raises at import time.
"""

import os
import subprocess
import sys

import pytest

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=120, suite="extra-a-test-npu")

BLOCK_PACKAGE = """
import importlib.abc
import sys


class _Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "sgl_kernel_npu" or name.startswith("sgl_kernel_npu."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, _Block())
"""


def _has_npu() -> bool:
    try:
        import torch
        import torch_npu  # noqa: F401

        return torch.npu.is_available()
    except Exception:
        return False


def _run(code: str, pythonpath: str | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if pythonpath is not None:
        env["PYTHONPATH"] = os.pathsep.join(
            part for part in (pythonpath, env.get("PYTHONPATH")) if part
        )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


pytestmark = pytest.mark.skipif(
    not _has_npu(), reason="the guarded imports only run when torch_npu is active"
)


def test_http_server_imports_without_the_package() -> None:
    proc = _run(BLOCK_PACKAGE + "\nimport sglang.srt.entrypoints.http_server\n")
    assert proc.returncode == 0, proc.stderr[-3000:]


def test_missing_package_raises_at_the_call_site() -> None:
    code = (
        BLOCK_PACKAGE
        + """
from sglang.srt.mem_cache.memory_pool_host import transfer_kv_all_layer_kv_split

try:
    transfer_kv_all_layer_kv_split()
except RuntimeError as exc:
    assert "transfer_kv_all_layer_kv_split" in str(exc), exc
    assert "sgl_kernel_npu" in str(exc), exc
else:
    raise AssertionError("the stub did not raise")
"""
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-3000:]


def test_missing_package_reports_no_vendor_arch() -> None:
    """Architecture probes fall back to False instead of raising.

    The scheduler runs this probe from a torch_npu lazy call, so the missing
    package used to abort startup after the HTTP server had already imported.
    """
    code = (
        BLOCK_PACKAGE
        + """
import sys
import types

acl = types.ModuleType("acl")
acl.rt = types.SimpleNamespace(
    get_device_info=lambda *args: (_ for _ in ()).throw(RuntimeError("no 601"))
)
sys.modules["acl"] = acl

from sglang.srt.hardware_backend.npu.utils import _is_npu_arch

assert _is_npu_arch(3510) is False
assert _is_npu_arch(2201) is False
"""
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-3000:]


def test_installed_package_binds_its_operators(tmp_path) -> None:
    package = tmp_path / "sgl_kernel_npu"
    operators = package / "operators"
    operators.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (operators / "__init__.py").write_text("")
    (operators / "norm.py").write_text(
        "def rms_norm(*args, **kwargs):\n"
        "    raise AssertionError('the guard bound a stub over a real module')\n"
        "\n"
        "def gemma_rmsnorm(*args, **kwargs):\n"
        "    raise AssertionError('the guard bound a stub over a real module')\n"
    )
    code = (
        "import sglang.srt.layers.layernorm as m\n"
        "assert m.npu_norm_ops is not None, m.npu_norm_ops\n"
    )
    proc = _run(code, pythonpath=str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-3000:]


def test_installed_package_failing_to_import_still_raises(tmp_path) -> None:
    package = tmp_path / "sgl_kernel_npu"
    package.mkdir()
    (package / "__init__.py").write_text("import missing_third_party_dep\n")
    proc = _run("import sglang.srt.layers.layernorm\n", pythonpath=str(tmp_path))
    assert proc.returncode != 0
    assert "missing_third_party_dep" in proc.stderr


def test_installed_package_missing_a_symbol_still_raises(tmp_path) -> None:
    package = tmp_path / "sgl_kernel_npu"
    operators = package / "operators"
    operators.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (operators / "__init__.py").write_text("")
    (operators / "mem_cache.py").write_text("")
    proc = _run(
        "import sglang.srt.mem_cache.memory_pool_host\n", pythonpath=str(tmp_path)
    )
    assert proc.returncode != 0
    assert "cannot import name" in proc.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

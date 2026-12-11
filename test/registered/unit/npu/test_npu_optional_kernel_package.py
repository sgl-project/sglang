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
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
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


requires_npu = pytest.mark.skipif(
    not _has_npu(), reason="the guarded imports only run when torch_npu is active"
)


@requires_npu
def test_http_server_imports_without_the_package() -> None:
    proc = _run(BLOCK_PACKAGE + "\nimport sglang.srt.entrypoints.http_server\n")
    assert proc.returncode == 0, proc.stderr[-3000:]


@requires_npu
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
    assert "SoC" in str(exc), exc
    assert "torch_npu" in str(exc), exc
else:
    raise AssertionError("the stub did not raise")
"""
    )
    proc = _run(code)
    assert proc.returncode == 0, proc.stderr[-3000:]


@requires_npu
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


@requires_npu
def test_installed_package_binds_its_operators(tmp_path) -> None:
    package = tmp_path / "sgl_kernel_npu"
    operators = package / "operators"
    operators.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (operators / "__init__.py").write_text("")
    (operators / "norm.py").write_text(
        "def rms_norm(*args, **kwargs):\n"
        "    raise AssertionError('binding the module must not call rms_norm')\n"
        "\n"
        "def gemma_rmsnorm(*args, **kwargs):\n"
        "    raise AssertionError('binding the module must not call gemma_rmsnorm')\n"
    )
    code = (
        "from pathlib import Path\n"
        "import sglang.srt.layers.layernorm as m\n"
        f"assert Path(m.npu_norm_ops.__file__).is_relative_to({str(tmp_path)!r}), m.npu_norm_ops\n"
    )
    proc = _run(code, pythonpath=str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-3000:]


@requires_npu
def test_installed_package_failing_to_import_still_raises(tmp_path) -> None:
    package = tmp_path / "sgl_kernel_npu"
    package.mkdir()
    (package / "__init__.py").write_text("import missing_third_party_dep\n")
    proc = _run("import sglang.srt.layers.layernorm\n", pythonpath=str(tmp_path))
    assert proc.returncode != 0
    assert "missing_third_party_dep" in proc.stderr


@requires_npu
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


class TestNpuOpBinding(CustomTestCase):
    def test_situ_and_mul_npu_dispatch_without_package(self):
        proc = _run(
            BLOCK_PACKAGE
            + """
blocker = sys.meta_path[0]
from unittest.mock import patch

import torch
from sglang.kernels import fused_op
from sglang.srt.layers.activation import SituAndMul

x = torch.tensor([[1., 2., 3., 4.]])
fused_op.enable_fused_op_trace()
with patch.object(blocker, "find_spec", wraps=blocker.find_spec) as find:
    with patch.object(fused_op, "_platform_key", return_value="npu"):
        for beta in (1., 2.):
            op = SituAndMul(beta=beta)
            expected = op.forward_native(x)
            torch.testing.assert_close(SituAndMul.forward_npu(op, x), expected)
            torch.testing.assert_close(op(x), expected)
    attempts = [c for c in find.call_args_list if c.args[0] == "sgl_kernel_npu"]
    assert len(attempts) == 1, attempts
labels = [r.backend for r in fused_op.get_fused_op_trace()]
assert labels == ["npu", "npu"], labels
"""
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_partial_wheel_preserves_from_import_error(self):
        """One absent tuple member must not hide a real op or lose the import error."""
        with TemporaryDirectory() as tmp:
            operators = Path(tmp) / "sgl_kernel_npu" / "operators"
            operators.mkdir(parents=True)
            (operators.parent / "__init__.py").touch()
            (operators / "__init__.py").touch()
            (operators / "sample.py").write_text("def row_argmax(x): return x\n")
            proc = _run(
                """
from functools import partial

from sglang.kernels.npu_ops import optional_npu_ops, required_npu_ops
from sgl_kernel_npu.operators.sample import row_argmax

try:
    from sgl_kernel_npu.operators.sample import row_argmax, missing_op
except ImportError as exc:
    expected = (str(exc), exc.name, exc.path)

attrs = ("row_argmax", "missing_op")
for bind in (optional_npu_ops, partial(required_npu_ops, feature="Sampling")):
    try:
        bind("sample", attrs)
    except ImportError as exc:
        assert (str(exc), exc.name, exc.path) == expected, exc
    else:
        raise AssertionError("the partial wheel did not fail a strict tuple import")

assert optional_npu_ops("sample", ("row_argmax",)) == (row_argmax,)
""",
                pythonpath=tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_argmax_does_not_retry_missing_package(self):
        proc = _run(
            BLOCK_PACKAGE
            + """
import torch
from unittest.mock import patch
from sglang.kernels.ops.sampling import PlatformInfo, argmax


class NpuLogits(torch.Tensor):
    is_cuda = True


logits = torch.zeros(2, 4096)
logits[0, 29] = logits[1, 73] = 1
logits = logits.as_subclass(NpuLogits)
with patch.object(sys.meta_path[0], "find_spec", wraps=sys.meta_path[0].find_spec) as find:
    with patch.object(PlatformInfo, "detect", return_value=PlatformInfo(device_type="npu")):
        for _ in range(2):
            assert argmax(logits).tolist() == [29, 73]
    attempts = [c for c in find.call_args_list if c.args[0] == "sgl_kernel_npu"]
    assert len(attempts) == 1, attempts
"""
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_argmax_reads_npu_op_from_module_each_call(self):
        with TemporaryDirectory() as tmp:
            operators = Path(tmp) / "sgl_kernel_npu" / "operators"
            operators.mkdir(parents=True)
            (operators.parent / "__init__.py").touch()
            (operators / "__init__.py").touch()
            (operators / "sample.py").write_text(
                "import torch\n"
                "\n"
                "def row_argmax(logits):\n"
                "    return torch.argmax(logits, dim=-1)\n"
            )
            proc = _run(
                """
import torch
from unittest.mock import patch

import sgl_kernel_npu.operators.sample as sample
from sglang.kernels.ops.sampling import PlatformInfo, argmax


class NpuLogits(torch.Tensor):
    is_cuda = True


logits = torch.zeros(2, 4096)
logits[0, 29] = logits[1, 73] = 1
logits = logits.as_subclass(NpuLogits)
with patch.object(PlatformInfo, "detect", return_value=PlatformInfo(device_type="npu")):
    assert argmax(logits).tolist() == [29, 73]
    for values in ([101, 202], [303, 404]):
        expected = torch.tensor(values, dtype=torch.int64)
        with patch.object(sample, "row_argmax", return_value=expected) as row_argmax:
            actual = argmax(logits)
            row_argmax.assert_called_once_with(logits)
            assert actual.dtype == torch.int64
            torch.testing.assert_close(actual, expected)
""",
                pythonpath=tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_argmax_resolves_installed_package_once(self):
        with TemporaryDirectory() as tmp:
            operators = Path(tmp) / "sgl_kernel_npu" / "operators"
            operators.mkdir(parents=True)
            (operators.parent / "__init__.py").touch()
            (operators / "__init__.py").touch()
            (operators / "sample.py").write_text(
                "import torch\n"
                "\n"
                "def row_argmax(logits):\n"
                "    return torch.argmax(logits, dim=-1)\n"
            )
            proc = _run(
                """
import torch
from unittest.mock import patch

from sglang.kernels import npu_ops
from sglang.kernels.ops.sampling import PlatformInfo, argmax


class NpuLogits(torch.Tensor):
    is_cuda = True


logits = torch.zeros(2, 4096)
logits[0, 29] = logits[1, 73] = 1
logits = logits.as_subclass(NpuLogits)
with patch.object(npu_ops, "_import_ops", wraps=npu_ops._import_ops) as resolve:
    with patch.object(PlatformInfo, "detect", return_value=PlatformInfo(device_type="npu")):
        for _ in range(3):
            assert argmax(logits).tolist() == [29, 73]
    assert resolve.call_count == 1, resolve.call_args_list
""",
                pythonpath=tmp,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])

    def test_situ_and_mul_resolves_once(self):
        proc = _run(
            """
import types

import torch
from unittest.mock import patch

from sglang.kernels import npu_ops


def situ_and_mul(x):
    half = x.shape[-1] // 2
    return x[..., :half] * x[..., half:]


def fake_import(submodule, attr):
    if attr is None:
        return types.SimpleNamespace()
    if isinstance(attr, tuple):
        return tuple(situ_and_mul for _ in attr)
    return situ_and_mul


# activation.py pulls in the quantization chain, which resolves every NPU op at
# module level; a real install makes those imports succeed.
with patch.object(npu_ops, "_import_ops", side_effect=fake_import):
    from sglang.srt.layers.activation import SituAndMul

op = SituAndMul()
x = torch.tensor([[1., 2., 3., 4.]])
expected = torch.tensor([[3., 8.]])
with patch.object(npu_ops, "_import_ops", side_effect=fake_import) as resolve:
    for _ in range(3):
        torch.testing.assert_close(op.forward_npu(x), expected)
    assert resolve.call_count == 1, resolve.call_args_list
"""
        )
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

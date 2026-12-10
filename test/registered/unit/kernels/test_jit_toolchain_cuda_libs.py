"""CPU-only tests for how the JIT toolchain finds libcudart under a CUDA root."""

import pathlib
import sys

import pytest

from sglang.kernels.jit.utils.compile import toolchain
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def cuda_root(tmp_path, monkeypatch):
    """Point the toolchain at ``tmp_path`` as the CUDA root, uncached."""
    monkeypatch.setattr(toolchain, "cuda_home", lambda: str(tmp_path))
    monkeypatch.setattr(toolchain, "cuda_lib_dir", toolchain.cuda_lib_dir.__wrapped__)
    return tmp_path


def _touch(path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_system_toolkit_uses_lib64(cuda_root):
    _touch(cuda_root / "lib64" / "libcudart.so")
    assert toolchain.cuda_lib_dir() == str(cuda_root / "lib64")


def test_pip_wheel_uses_lib(cuda_root):
    _touch(cuda_root / "lib" / "libcudart.so.13")
    assert toolchain.cuda_lib_dir() == str(cuda_root / "lib")


def test_lib64_preferred_when_both_exist(cuda_root):
    _touch(cuda_root / "lib64" / "libcudart.so")
    _touch(cuda_root / "lib" / "libcudart.so.13")
    assert toolchain.cuda_lib_dir() == str(cuda_root / "lib64")


def test_empty_root_falls_back_to_lib64(cuda_root):
    assert toolchain.cuda_lib_dir() == str(cuda_root / "lib64")


def test_system_toolkit_links_plain_cudart(cuda_root):
    _touch(cuda_root / "lib64" / "libcudart.so")
    assert toolchain._cudart_link_flag() == "-lcudart"


def test_pip_wheel_links_versioned_file(cuda_root):
    _touch(cuda_root / "lib" / "libcudart.so.13")
    assert toolchain._cudart_link_flag() == "-l:libcudart.so.13"


def test_missing_cudart_keeps_plain_flag(cuda_root):
    assert toolchain._cudart_link_flag() == "-lcudart"


def test_versioned_cudart_prefers_the_soname(cuda_root):
    _touch(cuda_root / "lib" / "libcudart.so.13")
    _touch(cuda_root / "lib" / "libcudart.so.13.0.96")
    assert toolchain._cudart_link_flag() == "-l:libcudart.so.13"


def test_dangling_cudart_symlink_is_skipped(cuda_root):
    # The soname still points at a patch release that has since been removed.
    _touch(cuda_root / "lib" / "libcudart.so.13.0.96")
    (cuda_root / "lib" / "libcudart.so.13").symlink_to("libcudart.so.13.0.48")
    assert toolchain._cudart_link_flag() == "-l:libcudart.so.13.0.96"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

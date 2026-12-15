"""Launch policies of the Muse Spark communication kernels, on faked architectures."""

import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.ops.communication import muse_spark_all_gather_norm_residual as agn
from sglang.kernels.ops.communication import (
    muse_spark_moe_finalize_all_reduce_cutedsl as fin,
)
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    norm_residual_launch_config,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture
def fake_sm(monkeypatch):
    def install(major: int, minor: int) -> None:
        arch = CudaArch()
        arch.props = SimpleNamespace(major=major, minor=minor)
        monkeypatch.setattr(arch_module, "_DEVICE_ARCH", arch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (major, minor)
        )

    return install


def test_all_gather_wide_rows_only_on_sm103_window(fake_sm):
    """96..512 rows at H=8192 take one 1024-thread CTA on SM103; every other
    shape and architecture keeps the shared norm/residual policy."""
    fake_sm(10, 3)
    for m in (96, 150, 191, 192, 384, 512):
        assert agn.all_gather_norm_residual_launch_config(8192, m) == (1, 1024, True)
    for hidden, m in ((8192, 95), (8192, 513), (4096, 256), (8192, 8)):
        assert agn.all_gather_norm_residual_launch_config(
            hidden, m
        ) == norm_residual_launch_config(hidden_size=hidden, num_tokens=m)
    for major, minor in ((10, 0), (9, 0)):
        fake_sm(major, minor)
        for m in (96, 256, 512):
            assert agn.all_gather_norm_residual_launch_config(
                8192, m
            ) == norm_residual_launch_config(hidden_size=8192, num_tokens=m)


@pytest.mark.parametrize("two_shot", [False, True])
@pytest.mark.parametrize("multicast", [False, True])
@pytest.mark.parametrize("num_threads", [256, 512, 1024])
@pytest.mark.parametrize("controller_count", [132, 148])
def test_runtime_m_build_structures(two_shot, multicast, num_threads, controller_count):
    """A run-time-M build is shared by every M with the same launch structure, so
    the structure must take few values over 1..RUNTIME_NUM_TOKENS_MAX and the grid
    must never need more epoch controllers than the workspace has."""
    keys = set()
    for m in range(1, fin.RUNTIME_NUM_TOKENS_MAX + 1):
        rows, group_width, _, persistent = fin._finalize_block_structure(
            num_tokens=m,
            num_threads=num_threads,
            cluster_size=1,
            ar_world_size=8,
            ar_controller_count=controller_count,
            ar_multicast=multicast,
            ar_two_shot=two_shot,
        )
        keys.add((rows, group_width, persistent))
        blocks = fin._finalize_num_blocks(
            num_tokens=m,
            rows=rows,
            cluster_size=1,
            is_persistent=persistent,
            ar_controller_count=controller_count,
        )
        assert blocks <= controller_count
        assert blocks * rows >= m or persistent
    assert len(keys) <= 3


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

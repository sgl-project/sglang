"""SM90 arch gate and parity tests for fused MoE SiLU+mul blockwise FP8 quant."""

import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


def _hip_arch(gcn_arch: str, major: int = 9, minor: int = 0) -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch, major=major, minor=minor)
    return arch


@pytest.mark.parametrize(
    "arch,expected",
    [
        (_cuda_arch(8, 0), False),
        (_cuda_arch(8, 9), False),
        (_cuda_arch(9, 0), True),
        (_cuda_arch(10, 0), False),
        (_cuda_arch(10, 3), False),
        (_cuda_arch(12, 0), False),
        (_hip_arch("gfx90a", major=9, minor=0), False),
        (_hip_arch("gfx950", major=9, minor=5), False),
        (DeviceArch(), False),
    ],
)
def test_sm90_fused_silu_quant_arch_gate(monkeypatch, arch, expected):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", arch)
    monkeypatch.setattr(fused_moe, "is_batch_invariant_mode_enabled", lambda: False)
    result = fused_moe._use_sm90_fused_silu_quant(
        fuse_swiglu_interleaved=False,
        filter_expert=False,
        activation="silu",
        is_gated=True,
        gemm1_alpha=None,
        gemm1_limit=None,
        swiglu_limit=None,
        hooks=None,
        dtype=torch.bfloat16,
        use_fp8_w8a8=True,
        down_block_shape=[128, 128],
        a2_scale=None,
        intermediate_size=256,
    )
    assert result is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

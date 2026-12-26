"""Architecture gates of kernel entry points, on faked architectures (no GPU)."""

import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.attention import (
    inkling2_decode_attention_sm90,
    inkling2_rel_verify_mxfp8_sm120,
)
from sglang.kernels.ops.gemm import bf16_fp32, hopper_bf16_gemv
from sglang.kernels.ops.moe import inkling2_moe_lowm_sm120
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


def _hip_arch(gcn_arch: str) -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch)
    return arch


# What torch.cuda.get_device_capability() reports next to each architecture;
# ROCm answers too, and gfx950 answers (9, 5).
_ARCHS = {
    "sm90": (_cuda_arch(9, 0), (9, 0)),
    "sm100": (_cuda_arch(10, 0), (10, 0)),
    "sm103": (_cuda_arch(10, 3), (10, 3)),
    "sm120": (_cuda_arch(12, 0), (12, 0)),
    "sm121": (_cuda_arch(12, 1), (12, 1)),
    "sm122": (_cuda_arch(12, 2), (12, 2)),
    "sm130": (_cuda_arch(13, 0), (13, 0)),
    "gfx950": (_hip_arch("gfx950"), (9, 5)),
    "cpu": (DeviceArch(), None),
}


@pytest.fixture
def fake_arch(monkeypatch):
    def install(name: str) -> None:
        arch, capability = _ARCHS[name]
        monkeypatch.setattr(arch_module, "_DEVICE_ARCH", arch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: capability is not None)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: capability
        )

    return install


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", True),
        ("sm100", False),
        ("sm120", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_hpc_bf16xfp32_gemm_needs_nvidia_sm9x(fake_arch, monkeypatch, arch, expected):
    """HPC-Ops ships sm90a kernels only: an installed ``hpc`` package must not
    enable them on gfx950, whose torch capability also has major 9."""
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *args: object() if name == "hpc" else real_find_spec(name, *args),
    )
    fake_arch(arch)
    bf16_fp32._hpc_gemm_bf16xfp32_available.cache_clear()
    try:
        assert bf16_fp32._hpc_gemm_bf16xfp32_available() is expected
    finally:
        bf16_fp32._hpc_gemm_bf16xfp32_available.cache_clear()


def _swa_launch_config(batch: int, qlen: int, sms: int):
    # Inkling-2-Mini's SWA layers: 24 query heads over 8 KV heads, 128-token pages,
    # and a 1023-key window ahead of the qlen queries.
    heads_k, group = 8, 3
    return inkling2_decode_attention_sm90._sm12x_swa_launch_config(
        batch=batch,
        heads_k=heads_k,
        qlen=qlen,
        rows=max(16, 1 << (qlen * group - 1).bit_length()),
        head_dim=128,
        page_size=128,
        span=1023 + qlen,
        sms=sms,
        max_splits=max(1, min(2 * sms // (batch * heads_k), 64)),
    )


@pytest.mark.parametrize("arch", ["sm90", "sm100", "sm130", "gfx950", "cpu"])
def test_inkling2_swa_single_wave_tiles_are_family_12_only(fake_arch, arch):
    """The single-wave SWA tiles were sized for SM12x SM counts: SM90, which
    shares the kernel, keeps its own schedule."""
    fake_arch(arch)
    assert _swa_launch_config(batch=1, qlen=1, sms=132) is None


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm120", True),
        ("sm121", True),
        ("sm130", False),
        ("gfx950", False),
    ],
)
def test_hopper_bf16_gemv_sm12x_tuning_is_family_12_only(fake_arch, arch, expected):
    """The SM12x tile and thresholds were tuned on SM120; a later family must
    not inherit them through a ``major >= 12`` test."""
    fake_arch(arch)
    assert hopper_bf16_gemv._is_sm12x() is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", False),
        ("sm120", True),
        ("sm121", True),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_inkling2_low_m_moe_is_family_12_only(fake_arch, arch, expected):
    """The low-M MoE kernels are SM12x-only JIT sources: every other
    architecture has to stay on its general expert path."""
    fake_arch(arch)
    usable = inkling2_moe_lowm_sm120.can_use_lowm_moe(
        tokens=8,
        experts=128,
        top_k=8,
        hidden_size=2304,
        intermediate_size=1152,
        device=torch.device("cuda"),
    )
    assert usable is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", False),
        ("sm120", True),
        ("sm121", True),
        ("sm122", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_inkling2_rel_verify_mxfp8_is_sm120_sm121_only(fake_arch, arch, expected):
    fake_arch(arch)
    assert inkling2_rel_verify_mxfp8_sm120._is_supported_arch() is expected
    if not expected:
        with pytest.raises(RuntimeError, match="SM120 or SM121"):
            inkling2_rel_verify_mxfp8_sm120._require_sm12x()


@pytest.mark.parametrize(
    "arch,expected_sm90,expected_sm10x",
    [
        ("sm90", True, False),
        ("sm100", False, True),
        ("sm103", False, True),
        ("sm120", False, False),
        ("gfx950", False, False),
        ("cpu", False, False),
    ],
)
def test_glm_moe_and_norm_arch_gates(
    fake_arch, monkeypatch, arch, expected_sm90, expected_sm10x
):
    from sglang.kernels.ops.layernorm import norm as norm_mod
    from sglang.kernels.ops.moe import fp8_block_decode_moe
    from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe

    fake_arch(arch)
    is_hip = arch == "gfx950"
    is_avail = arch != "cpu"
    monkeypatch.setattr(
        torch.version, "cuda", None if (is_hip or not is_avail) else "13.0"
    )
    monkeypatch.setattr(
        torch.version, "hip", "6.3.0" if is_hip else None, raising=False
    )
    monkeypatch.setattr(fused_moe, "is_batch_invariant_mode_enabled", lambda: False)
    assert (
        fused_moe._use_sm90_fused_silu_quant(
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
        is expected_sm90
    )

    monkeypatch.setattr(norm_mod, "is_hip_runtime", lambda: is_hip)
    monkeypatch.setattr(norm_mod, "is_musa_runtime", lambda: False)
    monkeypatch.setattr(
        norm_mod, "_schedule_rmsnorm", norm_mod._schedule_rmsnorm.__wrapped__
    )
    assert norm_mod.can_use_rmsnorm_mega_g32(6144, torch.bfloat16) is (not is_hip)
    assert not norm_mod.can_use_rmsnorm_mega_g32(256, torch.bfloat16)
    assert fp8_block_decode_moe.is_supported_arch() is expected_sm10x


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

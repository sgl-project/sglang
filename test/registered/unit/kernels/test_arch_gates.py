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
from sglang.kernels.ops.layernorm import norm as rmsnorm_ops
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


def test_rmsnorm_schedule_tile_invariants_and_arch_split():
    """Every supported hidden size must satisfy RMSNormTile's C++ static_asserts on both
    16 B (SM89/SM90) and 32 B (SM100) schedules, 16 B must avoid register-pressure blowups
    at D = 3072..16384, and 32 B must preserve SM100 schedules."""
    dtype_bytes = 2
    for vec_bytes in (16, 32):
        vec_elems = vec_bytes // dtype_bytes
        for dim in range(32, 16385, 16):
            assert rmsnorm_ops.is_supported_rmsnorm_hidden_size(dim)
            num_vecs = dim // vec_elems
            for fused_add in (False, True):
                dec, pref, thr = rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(
                    dim, dtype_bytes, fused_add, vec_bytes
                )
                assert thr > 0
                for sched in (dec, pref):
                    t, r = sched.threads_per_row, sched.rows_per_cta
                    assert sched.vec_bytes == vec_bytes
                    assert t % 32 == 0 or (32 % t == 0 and (t & (t - 1)) == 0)
                    assert (t * r) % 32 == 0 and t * r <= 1024
                    vecs_per_thread = -(-num_vecs // t)
                    assert vecs_per_thread <= 16

    # 16 B derived bounds: aligned 512-multiple rows through D=8192 stay at <= 2 vecs/thread
    # with exact alignment (no 256-thread clamp at D=5120/7168, no B200 64-thread leak at D=3072),
    # D=16384 stays at <= 4 vecs/thread, and D <= 256 / plain D=512 stay barrier-free (<= 1 warp).
    for dim in (512, 1024, 1536, 2048, 3072, 4096, 5120, 6144, 7168, 8192):
        num_vecs = dim // 8
        for fused_add in (False, True):
            dec, pref, _ = rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(
                dim, dtype_bytes, fused_add, 16
            )
            for sched in (dec, pref):
                assert num_vecs % sched.threads_per_row == 0
                assert num_vecs // sched.threads_per_row <= 2
    for fused_add in (False, True):
        dec, pref, _ = rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(
            16384, dtype_bytes, fused_add, 16
        )
        assert dec.threads_per_row == 512 and pref.threads_per_row == 512
        dec256, pref256, _ = rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(
            256, dtype_bytes, fused_add, 16
        )
        assert dec256 == pref256 == rmsnorm_ops.RMSNormSchedule(16, 32, 4)
    dec512, pref512, _ = rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(
        512, dtype_bytes, False, 16
    )
    assert dec512 == pref512 == rmsnorm_ops.RMSNormSchedule(16, 32, 4)

    # 32 B SM100 schedules remain unchanged (including B200 overrides and 256/512 caps).
    assert rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(3072, 2, False, 32) == (
        rmsnorm_ops.RMSNormSchedule(32, 192, 1),
        rmsnorm_ops.RMSNormSchedule(32, 64, 1),
        512,
    )
    assert rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(7168, 2, False, 32) == (
        rmsnorm_ops.RMSNormSchedule(32, 224, 1),
        rmsnorm_ops.RMSNormSchedule(32, 224, 1),
        512,
    )
    assert rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(16384, 2, False, 32) == (
        rmsnorm_ops.RMSNormSchedule(32, 256, 1),
        rmsnorm_ops.RMSNormSchedule(32, 256, 1),
        512,
    )
    assert rmsnorm_ops._schedule_rmsnorm_for_vec_bytes(16384, 2, True, 32) == (
        rmsnorm_ops.RMSNormSchedule(32, 512, 1),
        rmsnorm_ops.RMSNormSchedule(32, 512, 1),
        512,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

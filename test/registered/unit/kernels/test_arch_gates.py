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
from sglang.kernels.jit.utils import occupancy
from sglang.kernels.ops.attention import (
    inkling2_decode_attention_sm90,
    inkling2_rel_verify_mxfp8_sm120,
)
from sglang.kernels.ops.attention.dsv4 import topk as dsv4_topk
from sglang.kernels.ops.gemm import bf16_fp32, hopper_bf16_gemv
from sglang.kernels.ops.moe import inkling2_moe_lowm_sm120
from sglang.srt.environ import envs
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


def _topk_v2_flags(monkeypatch, probe):
    monkeypatch.setattr(occupancy, "get_max_active_clusters", probe)
    flags = []
    monkeypatch.setattr(
        dsv4_topk,
        "load_jit",
        lambda *args, extra_cuda_cflags, **kwargs: flags.extend(extra_cuda_cflags),
    )
    with envs.SGLANG_JIT_CUDA_ARCH_POLICY.override("family"):
        dsv4_topk._jit_topk_v2_module.__wrapped__()
    return flags


# B300 capacities: C8 at one / two CTAs per SM, C16 at one.
_B300_CLUSTERS = {(8, 1): 15, (8, 2): 33, (16, 1): 7}


@pytest.mark.parametrize(
    "arch,expected,expected_sm103", [("sm100", 1, 0), ("sm103", 0, 1)]
)
def test_topk_v2_b200_plan_policy_follows_the_device(
    fake_arch, monkeypatch, arch, expected, expected_sm103
):
    """The family target compiles sm_103 as sm_100 and its C8 probe can also
    report 33 clusters; only an sm_100 device may get the B200 plan policy,
    and only an sm_103 device the B300 small-batch split, whose C8 capacity at
    one CTA per SM is probed on sm_103 alone."""
    fake_arch(arch)
    flags = _topk_v2_flags(
        monkeypatch,
        lambda *, cluster_size, occupancy: _B300_CLUSTERS[(cluster_size, occupancy)],
    )
    assert f"-DSGL_TOPK_V2_DEVICE_SM100={expected}" in flags
    assert f"-DSGL_TOPK_V2_DEVICE_SM103={expected_sm103}" in flags
    assert "-DSGL_TOPK_V2_MAX_C8_OCC2=33" in flags
    assert "-DSGL_TOPK_V2_MAX_C16_OCC1=7" in flags
    occ1 = [f for f in flags if f.startswith("-DSGL_TOPK_V2_MAX_C8_OCC1=")]
    assert occ1 == (["-DSGL_TOPK_V2_MAX_C8_OCC1=15"] if expected_sm103 else [])


def test_topk_v2_sm103_split_capacity_zero_when_unschedulable(fake_arch, monkeypatch):
    """No schedulable C8 cluster at one CTA per SM gives a zero capacity, which
    disables the sm_103 small-batch split; the other probes are unaffected."""
    fake_arch("sm103")
    unschedulable = occupancy.NoSchedulableClustersError

    def probe(*, cluster_size, occupancy):
        if (cluster_size, occupancy) == (8, 1):
            raise unschedulable("no C8 cluster at one CTA per SM")
        return _B300_CLUSTERS[(cluster_size, occupancy)]

    flags = _topk_v2_flags(monkeypatch, probe)
    assert "-DSGL_TOPK_V2_MAX_C8_OCC1=0" in flags
    assert "-DSGL_TOPK_V2_MAX_C8_OCC2=33" in flags
    assert "-DSGL_TOPK_V2_DEVICE_SM103=1" in flags


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

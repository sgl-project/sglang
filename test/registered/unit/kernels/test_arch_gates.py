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
from sglang.kernels.ops.diffusion.gemm import magi2_moe_triton
from sglang.kernels.ops.diffusion.modulate import indexed_modulation_triton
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
    "sm120": (_cuda_arch(12, 0), (12, 0)),
    "sm121": (_cuda_arch(12, 1), (12, 1)),
    "sm122": (_cuda_arch(12, 2), (12, 2)),
    "sm130": (_cuda_arch(13, 0), (13, 0)),
    "gfx942": (_hip_arch("gfx942"), (9, 4)),
    "gfx950": (_hip_arch("gfx950"), (9, 5)),
    "gfx1030": (_hip_arch("gfx1030"), (10, 3)),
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
    "arch,hip,has_gluon,expected",
    [
        ("sm90", None, True, True),
        ("sm90", None, False, False),
        ("sm100", None, False, True),
        ("sm120", None, True, False),
        ("gfx942", "6.3.0", True, False),
        ("gfx950", "6.3.0", True, False),
        ("gfx1030", "6.3.0", False, False),
        ("cpu", None, True, False),
    ],
)
def test_magi2_moe_ranked_supported_rejects_hip(
    fake_arch, monkeypatch, arch, hip, has_gluon, expected
):
    fake_arch(arch)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(
        torch.version, "cuda", "12.4" if (hip is None and arch != "cpu") else None
    )
    monkeypatch.setattr(magi2_moe_triton, "_HAS_GLUON", has_gluon)
    dev = torch.device("cpu" if arch == "cpu" else "cuda")
    assert magi2_moe_triton.magi2_moe_ranked_supported(dev, 256, 384) is expected
    fake_a = SimpleNamespace(is_cuda=arch != "cpu", shape=(128, 256), device=dev)
    fake_w13 = SimpleNamespace(shape=(1, 512, 256))
    expected_gluon = arch == "sm90" and hip is None and has_gluon
    assert magi2_moe_triton._gluon_up_ok(fake_a, fake_w13, 128) is expected_gluon


@pytest.mark.parametrize("arch", ["gfx942", "gfx1030"])
def test_magi2_moe_bf16_ranked_and_grouped_experts_reject_hip(
    fake_arch, monkeypatch, arch
):
    fake_arch(arch)
    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    monkeypatch.setattr(magi2_moe_triton, "_HAS_GLUON", True)

    tokens = torch.empty((1, 256), dtype=torch.bfloat16)
    ids = torch.zeros((1, 1), dtype=torch.int32)
    ranks = torch.zeros((1, 1), dtype=torch.int32)
    counts = torch.ones((1,), dtype=torch.int32)
    weights = torch.ones((1, 1), dtype=torch.float32)
    w13 = torch.empty((1, 512, 256), dtype=torch.bfloat16)
    w2 = torch.empty((1, 256, 256), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="magi2_moe_ranked_supported"):
        magi2_moe_triton.magi2_moe_bf16_ranked(
            tokens, ids, ranks, counts, weights, w13, w2, alpha=1.7, limit=7.0
        )

    a = torch.empty((128, 256), dtype=torch.bfloat16)
    blk_e = torch.zeros((1,), dtype=torch.int32)
    npp = torch.tensor([128], dtype=torch.int32)
    pos = torch.zeros((1,), dtype=torch.int32)
    with pytest.raises(ValueError, match="magi2_moe_ranked_supported"):
        magi2_moe_triton._grouped_experts(
            a,
            blk_e,
            npp,
            pos,
            weights,
            w13,
            w2,
            1,
            torch.bfloat16,
            1.7,
            7.0,
            128,
            256,
            64,
            (8, 3),
        )


def test_indexed_fp32_modulation_rejects_hip_while_bf16_stays_enabled(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    x = torch.zeros((2, 16), dtype=torch.bfloat16)
    t_fp32 = torch.zeros((1, 16), dtype=torch.float32)
    idx = torch.zeros((2,), dtype=torch.int64)

    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        indexed_modulation_triton.indexed_scale_shift_fp32_(x, t_fp32, t_fp32, idx)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        indexed_modulation_triton.indexed_gate_fp32_(x, t_fp32, x, idx)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        indexed_modulation_triton.indexed_gate_fp32(x, t_fp32, x, idx)

    empty_x = torch.empty((0, 16), dtype=torch.bfloat16)
    t_bf16 = torch.empty((1, 16), dtype=torch.bfloat16)
    empty_idx = torch.empty((0,), dtype=torch.int64)
    assert (
        indexed_modulation_triton.indexed_scale_shift_bf16_(
            empty_x, t_bf16, t_bf16, empty_idx
        )
        is empty_x
    )
    assert (
        indexed_modulation_triton.indexed_gate_bf16_(
            empty_x, t_bf16, empty_x, empty_idx
        )
        is empty_x
    )
    assert (
        indexed_modulation_triton.indexed_gate_bf16(
            empty_x, t_bf16, empty_x, empty_idx
        ).shape
        == empty_x.shape
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

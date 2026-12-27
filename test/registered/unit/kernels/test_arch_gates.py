"""Architecture gates of kernel entry points, on faked architectures (no GPU)."""

import importlib.util
import math
import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.attention import (
    glm_loop_swa_window,
    inkling2_decode_attention_sm90,
    inkling2_rel_verify_mxfp8_sm120,
)
from sglang.kernels.ops.elementwise import glm_loop_region_entry
from sglang.kernels.ops.gemm import (
    bf16_bmm_small_m,
    bf16_fp32,
    bf16_gemv_small_m,
    hopper_bf16_gemv,
)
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
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_small_m_gemm_sm100_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_small_m_gemm_sm100 as mx

    fake_arch(arch)
    assert mx.is_supported_arch() is expected

    dev = torch.device("cuda:0")
    x = _FakeTensor((4, 6144), dtype=torch.float8_e4m3fn, device=dev)
    w = _FakeTensor((2624, 6144), dtype=torch.float8_e4m3fn, device=dev)
    x_sf = _FakeTensor((48 * 512,), dtype=torch.uint8, device=dev)
    w_sf = _FakeTensor((21 * 48 * 512,), dtype=torch.uint8, device=dev)
    assert (
        mx.can_use_mxfp8_small_m_gemm_sm100(x, x_sf, w, w_sf) is not None
    ) is expected
    w_other = _FakeTensor(
        (2624, 6144), dtype=torch.float8_e4m3fn, device=torch.device("cuda:1")
    )
    assert mx.can_use_mxfp8_small_m_gemm_sm100(x, x_sf, w_other, w_sf) is None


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
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_small_m_gemm_push_sm100_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_small_m_gemm_push_sm100 as mx_push

    fake_arch(arch)
    assert mx_push.is_supported_arch() is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_cp_meta_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_cp_meta

    fake_arch(arch)
    assert mxfp8_cp_meta.is_supported_arch() is expected
    dev = torch.device("cuda:0")
    sf = _FakeTensor((128, 192), dtype=torch.uint8, device=dev)
    tw = _FakeTensor((128, 8), dtype=torch.float32, device=dev)
    ti = _FakeTensor((128, 8), dtype=torch.int32, device=dev)
    pk = _FakeTensor((128, 8), dtype=torch.int32, device=dev)
    assert mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf, tw, ti, pk) is expected
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((120, 192), dtype=torch.uint8, device=dev), tw, ti
        )
        is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((128, 0), dtype=torch.uint8, device=dev), tw, ti
        )
        is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf, _FakeTensor((128, 4), dtype=torch.float32, device=dev), ti
        )
        is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf, tw, ti, _FakeTensor((128, 4), dtype=torch.int32, device=dev)
        )
        is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((128, 192), dtype=torch.uint8, device=torch.device("cpu")),
            tw,
            ti,
        )
        is False
    )


def test_mxfp8_cp_meta_domain_bounds_and_direct_guards(fake_arch, monkeypatch):
    from sglang.kernels.ops.gemm import mxfp8_cp_meta

    fake_arch("sm103")
    dev = torch.device("cuda:0")
    max_rows = 65535 * 128

    # Scalar / non-2D tensors must return False without raising IndexError.
    sf_ok = _FakeTensor((128, 192), dtype=torch.uint8, device=dev)
    tw_ok = _FakeTensor((128, 8), dtype=torch.float32, device=dev)
    ti_ok = _FakeTensor((128, 8), dtype=torch.int32, device=dev)
    for bad_shape in ((), (128,), (1, 128, 192)):
        assert (
            mxfp8_cp_meta.can_use_mxfp8_cp_meta(
                _FakeTensor(bad_shape, dtype=torch.uint8, device=dev), tw_ok, ti_ok
            )
            is False
        )
        assert (
            mxfp8_cp_meta.can_use_mxfp8_cp_meta(
                sf_ok, _FakeTensor(bad_shape, dtype=torch.float32, device=dev), ti_ok
            )
            is False
        )

    # Ordinary top-k / dtype matrix remains admitted.
    for topk, tw_dtype, ti_dtype, pk_dtype in (
        (2, torch.bfloat16, torch.int32, None),
        (4, torch.float32, torch.int32, torch.int32),
        (8, torch.float32, torch.int64, torch.int32),
        (16, torch.bfloat16, torch.int64, torch.int64),
    ):
        tw_m = _FakeTensor((128, topk), dtype=tw_dtype, device=dev)
        ti_m = _FakeTensor((128, topk), dtype=ti_dtype, device=dev)
        pk_m = (
            _FakeTensor((128, topk), dtype=pk_dtype, device=dev)
            if pk_dtype is not None
            else None
        )
        assert mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_ok, tw_m, ti_m, pk_m) is True

    # Gathered row bounds: largest legal multiple vs next multiple, and CP8 local-valid/global-invalid.
    sf_max = _FakeTensor((max_rows, 192), dtype=torch.uint8, device=dev)
    tw_max = _FakeTensor((max_rows, 8), dtype=torch.float32, device=dev)
    ti_max = _FakeTensor((max_rows, 8), dtype=torch.int32, device=dev)
    assert mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_max, tw_max, ti_max) is True

    sf_over = _FakeTensor((max_rows + 128, 192), dtype=torch.uint8, device=dev)
    tw_over = _FakeTensor((max_rows + 128, 8), dtype=torch.float32, device=dev)
    ti_over = _FakeTensor((max_rows + 128, 8), dtype=torch.int32, device=dev)
    assert mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_over, tw_over, ti_over) is False

    cp8_over_local = 1_048_576  # 8192 * 128 -> 8 * local = 65536 * 128 > max_rows
    sf_cp8_over = _FakeTensor((cp8_over_local, 192), dtype=torch.uint8, device=dev)
    tw_cp8_over = _FakeTensor((cp8_over_local, 8), dtype=torch.float32, device=dev)
    ti_cp8_over = _FakeTensor((cp8_over_local, 8), dtype=torch.int32, device=dev)
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_cp8_over, tw_cp8_over, ti_cp8_over)
        is True
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf_cp8_over, tw_cp8_over, ti_cp8_over, total_rows=cp8_over_local * 8
        )
        is False
    )

    cp8_ok_local = 1_048_448  # 8191 * 128 -> 8 * local = 65528 * 128 <= max_rows
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((cp8_ok_local, 192), dtype=torch.uint8, device=dev),
            _FakeTensor((cp8_ok_local, 8), dtype=torch.float32, device=dev),
            _FakeTensor((cp8_ok_local, 8), dtype=torch.int32, device=dev),
            total_rows=cp8_ok_local * 8,
        )
        is True
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_ok, tw_ok, ti_ok, total_rows=64) is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_ok, tw_ok, ti_ok, total_rows=192)
        is False
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(sf_ok, tw_ok, ti_ok, total_rows=True)
        is False
    )

    # Auxiliary loop uint32 bound: 128 * aux_words <= 2**32 - 256 (max aux_words = 33_554_430).
    aux_half_ok = 16_777_215
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf_ok,
            _FakeTensor((128, aux_half_ok), dtype=torch.float32, device=dev),
            _FakeTensor((128, aux_half_ok), dtype=torch.int32, device=dev),
        )
        is True
    )
    aux_half_over = 16_777_216  # 128 * (2**24 + 2**24) == 2**32 -> wraps uint32 to 0
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf_ok,
            _FakeTensor((128, aux_half_over), dtype=torch.float32, device=dev),
            _FakeTensor((128, aux_half_over), dtype=torch.int32, device=dev),
        )
        is False
    )
    aux_third_ok = 11_184_810  # 3 * 11_184_810 = 33_554_430
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf_ok,
            _FakeTensor((128, aux_third_ok), dtype=torch.float32, device=dev),
            _FakeTensor((128, aux_third_ok), dtype=torch.int32, device=dev),
            _FakeTensor((128, aux_third_ok), dtype=torch.int32, device=dev),
        )
        is True
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            sf_ok,
            _FakeTensor((128, aux_third_ok + 1), dtype=torch.float32, device=dev),
            _FakeTensor((128, aux_third_ok + 1), dtype=torch.int32, device=dev),
            _FakeTensor((128, aux_third_ok + 1), dtype=torch.int32, device=dev),
        )
        is False
    )

    # Unpack gridDim.x bound (sf_words + 1 <= 2**31 - 1).
    max_sf_words = (1 << 31) - 2
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((128, max_sf_words * 4), dtype=torch.uint8, device=dev),
            tw_ok,
            ti_ok,
        )
        is True
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((128, (max_sf_words + 1) * 4), dtype=torch.uint8, device=dev),
            tw_ok,
            ti_ok,
        )
        is False
    )

    # Pack gridDim.x bound: ceil(M_local * row_words / 256) <= 2**31 - 1.
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((max_rows, 65500 * 4), dtype=torch.uint8, device=dev),
            tw_max,
            ti_max,
        )
        is True
    )
    assert (
        mxfp8_cp_meta.can_use_mxfp8_cp_meta(
            _FakeTensor((max_rows, 65536 * 4), dtype=torch.uint8, device=dev),
            tw_max,
            ti_max,
        )
        is False
    )

    # Direct wrappers must reject out-of-domain shapes before allocation or JIT load.
    def _forbid(*args, **kwargs):
        raise AssertionError("must not allocate or load JIT for invalid domain")

    monkeypatch.setattr(torch, "empty", _forbid)
    monkeypatch.setattr(mxfp8_cp_meta, "_jit_module", _forbid)

    with pytest.raises(ValueError, match="kernel domain"):
        mxfp8_cp_meta.pack_cp_mxfp8_meta(sf_over, tw_over, ti_over)
    with pytest.raises(ValueError, match="kernel domain"):
        mxfp8_cp_meta.pack_cp_mxfp8_meta(
            sf_ok,
            _FakeTensor((128, aux_half_over), dtype=torch.float32, device=dev),
            _FakeTensor((128, aux_half_over), dtype=torch.int32, device=dev),
        )
    with pytest.raises(ValueError, match="2D uint8"):
        mxfp8_cp_meta.pack_cp_mxfp8_meta(
            _FakeTensor((), dtype=torch.uint8, device=dev), tw_ok, ti_ok
        )

    packed_over = _FakeTensor(
        (max_rows + 128, 192 + 8 * 4 + 8 * 4), dtype=torch.uint8, device=dev
    )
    with pytest.raises(ValueError, match="kernel domain"):
        mxfp8_cp_meta.unpack_cp_mxfp8_meta_swizzle(
            packed_over, 192, 8, torch.float32, torch.int32
        )
    packed_aux_over = _FakeTensor(
        (128, 192 + aux_half_over * 4 + aux_half_over * 4),
        dtype=torch.uint8,
        device=dev,
    )
    with pytest.raises(ValueError, match="kernel domain"):
        mxfp8_cp_meta.unpack_cp_mxfp8_meta_swizzle(
            packed_aux_over, 192, aux_half_over, torch.float32, torch.int32
        )
    packed_bad_width = _FakeTensor((128, 192), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="does not match expected"):
        mxfp8_cp_meta.unpack_cp_mxfp8_meta_swizzle(
            packed_bad_width, 192, 8, torch.float32, torch.int32
        )


@pytest.mark.parametrize("last_stride", [0, 1, 2, 16])
def test_mxfp8_cp_meta_singleton_stride_byte_view_and_pack(monkeypatch, last_stride):
    from sglang.kernels.ops.gemm import mxfp8_cp_meta

    sf = (torch.arange(128 * 4) % 256).to(torch.uint8).reshape(128, 4)
    tw_base = torch.arange(128, dtype=torch.float32)
    ti_base = torch.arange(1000, 1128, dtype=torch.int32)
    pk_base = torch.arange(2000, 2128, dtype=torch.int32)
    tw = tw_base.as_strided((128, 1), (1, last_stride))
    ti = ti_base.as_strided((128, 1), (1, last_stride))
    pk = pk_base.as_strided((128, 1), (1, last_stride))

    for t, ref_base in ((tw, tw_base), (ti, ti_base), (pk, pk_base)):
        assert t.is_contiguous()
        u8 = mxfp8_cp_meta._as_u8_2d(t)
        assert u8.shape == (128, 4)
        assert u8.dtype == torch.uint8
        assert u8.is_contiguous()
        assert u8.data_ptr() == t.data_ptr()
        assert torch.equal(u8, ref_base.view(torch.uint8).reshape(128, 4))

    captured = {}

    class _StubMod:
        def pack(self, sf_u8, tw_u8, ti_u8, pk_u8, out):
            captured["sf"] = sf_u8
            captured["tw"] = tw_u8
            captured["ti"] = ti_u8
            captured["pk"] = pk_u8
            captured["out_shape"] = tuple(out.shape)

    monkeypatch.setattr(mxfp8_cp_meta, "_jit_module", lambda: _StubMod())
    out = mxfp8_cp_meta.pack_cp_mxfp8_meta(sf, tw, ti, pk)
    assert out.shape == (128, 16)
    assert captured["out_shape"] == (128, 16)
    assert torch.equal(captured["sf"], sf)
    assert torch.equal(captured["tw"], tw_base.view(torch.uint8).reshape(128, 4))
    assert torch.equal(captured["ti"], ti_base.view(torch.uint8).reshape(128, 4))
    assert torch.equal(captured["pk"], pk_base.view(torch.uint8).reshape(128, 4))


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype,
        device: torch.device,
        strides: tuple[int, ...] | None = None,
        data_ptr: int = 1024,
        contiguous: bool = True,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = device
        self.is_cuda = device.type == "cuda"
        if strides is None:
            s: list[int] = []
            acc = 1
            for dim in reversed(shape):
                s.append(acc)
                acc *= dim
            strides = tuple(reversed(s))
        self._strides = strides
        self._data_ptr = data_ptr
        self._contiguous = contiguous

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def data_ptr(self) -> int:
        return self._data_ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        return math.prod(self.shape)


_CUDA_RUNTIMES = {
    "sm80": ("12.8", None, True, (8, 0), torch.device("cuda:0")),
    "sm89": ("12.8", None, True, (8, 9), torch.device("cuda:0")),
    "hip": (None, "6.2", True, (9, 5), torch.device("cuda:0")),
    "cpu_tensor": ("12.8", None, True, (10, 0), torch.device("cpu")),
    "sm90": ("12.8", None, True, (9, 0), torch.device("cuda:0")),
    "sm90_unindexed": ("12.8", None, True, (9, 0), torch.device("cuda")),
    "sm100": ("12.8", None, True, (10, 0), torch.device("cuda:0")),
    "sm103": ("13.0", None, True, (10, 3), torch.device("cuda:0")),
    "sm120": ("12.8", None, True, (12, 0), torch.device("cuda:0")),
    "sm130": ("13.0", None, True, (13, 0), torch.device("cuda:0")),
}


def _install_cuda_runtime(monkeypatch, name: str) -> torch.device:
    cuda_ver, hip_ver, avail, cap, dev = _CUDA_RUNTIMES[name]
    monkeypatch.setattr(torch.version, "cuda", cuda_ver)
    monkeypatch.setattr(torch.version, "hip", hip_ver, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: avail)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    return dev


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", True),
        ("sm90_unindexed", True),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_glm_loop_small_m_selectors_require_cuda_sm90(monkeypatch, runtime, expected):
    dev = _install_cuda_runtime(monkeypatch, runtime)

    x_bmm = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev)
    w_bmm = _FakeTensor(
        (8, 192, 512), dtype=torch.bfloat16, device=dev, strides=(98304, 1, 192)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m(x_bmm, w_bmm) is expected

    x_bmm_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev)
    w_bmm_mx = _FakeTensor(
        (16, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert (
        bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_bmm_mx, w_bmm_mx) is expected
    )

    hidden = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    residual = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    cycle_input = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    beta_in = _FakeTensor((4, 1), dtype=torch.bfloat16, device=dev)
    gate_w = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    gate_b = _FakeTensor((1,), dtype=torch.bfloat16, device=dev)
    assert (
        glm_loop_region_entry.can_use_glm_loop_region_entry(
            hidden, residual, cycle_input, beta_in, gate_w, gate_b
        )
        is expected
    )

    assert (
        glm_loop_swa_window.can_use_glm_loop_swa_window(
            req_to_token=_FakeTensor((16, 512), dtype=torch.int32, device=dev),
            req_pool_indices=_FakeTensor((4,), dtype=torch.int32, device=dev),
            positions=_FakeTensor((4,), dtype=torch.int64, device=dev),
            out_cache_loc=_FakeTensor((4,), dtype=torch.int64, device=dev),
            dtype=torch.int32,
            full_to_swa_map=_FakeTensor((4097,), dtype=torch.int32, device=dev),
        )
        is expected
    )


def test_bf16_bmm_small_m_rejects_non_cuda_or_mismatched_weight_device(monkeypatch):
    dev0 = _install_cuda_runtime(monkeypatch, "sm100")
    x = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev0)
    w_cpu = _FakeTensor(
        (8, 192, 512),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        strides=(98304, 1, 192),
    )
    w_other = _FakeTensor(
        (8, 192, 512),
        dtype=torch.bfloat16,
        device=torch.device("cuda:1"),
        strides=(98304, 1, 192),
    )
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m(x, w_cpu)
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m(x, w_other)

    x_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev0)
    w_mx_cpu = _FakeTensor(
        (16, 512, 256),
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        strides=(131072, 1, 512),
    )
    w_mx_other = _FakeTensor(
        (16, 512, 256),
        dtype=torch.bfloat16,
        device=torch.device("cuda:1"),
        strides=(131072, 1, 512),
    )
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_mx, w_mx_cpu)
    assert not bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_mx, w_mx_other)


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", True),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_bf16_bmm_small_m_mxfp8_h8_cluster_requires_cuda_sm90(
    monkeypatch, runtime, expected
):
    dev = _install_cuda_runtime(monkeypatch, runtime)
    x = _FakeTensor((1, 8, 512), dtype=torch.bfloat16, device=dev)
    w = _FakeTensor(
        (8, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x, w) is expected


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("hip", False),
        ("cpu_tensor", False),
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
    ],
)
def test_bf16_gemv_small_m_requires_cuda_sm100(monkeypatch, runtime, expected):
    dev = _install_cuda_runtime(monkeypatch, runtime)
    x = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    w = _FakeTensor((19360, 6144), dtype=torch.bfloat16, device=dev)
    assert bf16_gemv_small_m.can_use_bf16_gemv_small_m(x, w) is expected


@pytest.mark.parametrize(
    "current_cap,tensor_cap,expected",
    [
        ((10, 0), (8, 0), False),
        ((8, 0), (10, 3), True),
    ],
    ids=["current_sm100_tensor_sm80", "current_sm80_tensor_sm103"],
)
def test_glm_loop_small_m_selectors_query_tensor_device_not_current(
    monkeypatch, current_cap, tensor_cap, expected
):
    """Selectors must check the input tensor's device capability rather than a
    process-global or current-device snapshot."""
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: tensor_cap if device == 1 else current_cap,
    )
    dev = torch.device("cuda:1")

    x_bmm = _FakeTensor((1, 8, 192), dtype=torch.bfloat16, device=dev)
    w_bmm = _FakeTensor(
        (8, 192, 512), dtype=torch.bfloat16, device=dev, strides=(98304, 1, 192)
    )
    assert bf16_bmm_small_m.can_use_bf16_bmm_small_m(x_bmm, w_bmm) is expected

    x_bmm_mx = _FakeTensor((1, 16, 512), dtype=torch.bfloat16, device=dev)
    w_bmm_mx = _FakeTensor(
        (16, 512, 256), dtype=torch.bfloat16, device=dev, strides=(131072, 1, 512)
    )
    assert (
        bf16_bmm_small_m.can_use_bf16_bmm_small_m_mxfp8(x_bmm_mx, w_bmm_mx) is expected
    )

    hidden = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    residual = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    cycle_input = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    beta_in = _FakeTensor((4, 1), dtype=torch.bfloat16, device=dev)
    gate_w = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    gate_b = _FakeTensor((1,), dtype=torch.bfloat16, device=dev)
    assert (
        glm_loop_region_entry.can_use_glm_loop_region_entry(
            hidden, residual, cycle_input, beta_in, gate_w, gate_b
        )
        is expected
    )

    assert (
        glm_loop_swa_window.can_use_glm_loop_swa_window(
            req_to_token=_FakeTensor((16, 512), dtype=torch.int32, device=dev),
            req_pool_indices=_FakeTensor((4,), dtype=torch.int32, device=dev),
            positions=_FakeTensor((4,), dtype=torch.int64, device=dev),
            out_cache_loc=_FakeTensor((4,), dtype=torch.int64, device=dev),
            dtype=torch.int32,
            full_to_swa_map=_FakeTensor((4097,), dtype=torch.int32, device=dev),
        )
        is expected
    )

    x_gemv = _FakeTensor((1, 6144), dtype=torch.bfloat16, device=dev)
    w_gemv = _FakeTensor((19360, 6144), dtype=torch.bfloat16, device=dev)
    assert bf16_gemv_small_m.can_use_bf16_gemv_small_m(x_gemv, w_gemv) is expected


def test_glm_loop_small_m_jit_guards_reflect_current_device_switch(monkeypatch):
    """Switching current device from SM100 to SM80 must cause all six JIT guards
    to reject cold specializations rather than reading a cached SM100 probe."""
    state = {"cap": (10, 0)}
    loaded: list[str] = []

    def fake_load_jit(name, *args, **kwargs):
        loaded.append(name)
        return SimpleNamespace(name=name)

    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: state["cap"],
    )
    for mod in (
        glm_loop_swa_window,
        glm_loop_region_entry,
        bf16_bmm_small_m,
        bf16_gemv_small_m,
    ):
        monkeypatch.setattr(mod, "load_jit", fake_load_jit)
        monkeypatch.setattr(mod, "is_arch_support_pdl", lambda: True)

    calls = [
        lambda: glm_loop_swa_window._jit_swa_window_module.__wrapped__(
            False, False, False
        ),
        lambda: glm_loop_region_entry._jit_region_entry_module.__wrapped__(
            False, False, False
        ),
        lambda: bf16_bmm_small_m._jit_bmm_module.__wrapped__(1, 192, 6, 1, 1),
        lambda: bf16_bmm_small_m._jit_bmm_with_decode_prep_module.__wrapped__(
            1, 192, 6, 1, 1
        ),
        lambda: bf16_bmm_small_m._jit_bmm_mxfp8_module.__wrapped__(1, 512, 8, 2, False),
        lambda: bf16_gemv_small_m._jit_bf16_gemv_module.__wrapped__(1, 4, 2, False),
    ]

    for call in calls:
        call()
    assert len(loaded) == len(calls)

    state["cap"] = (8, 0)
    for call in calls:
        with pytest.raises(RuntimeError, match="requires SM90\\+"):
            call()
    assert len(loaded) == len(calls)


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_mxfp8_quant_dual_requires_cuda_sm100(fake_arch, arch, expected):
    from sglang.kernels.ops.gemm import mxfp8_quant_dual as mqd

    fake_arch(arch)
    assert mqd.is_supported_arch() is expected
    x = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=torch.device("cuda:0"))
    assert mqd.can_use_mxfp8_quant_dual(x) is expected


@pytest.mark.parametrize(
    "is_sm100,is_sm90,expected",
    [
        (False, True, False),
        (True, False, True),
    ],
)
def test_dsa_indexer_bf16_logits_requires_sm100(
    monkeypatch, is_sm100, is_sm90, expected
):
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import utils as dsa_utils
    from sglang.srt.runtime_context import override_platform

    monkeypatch.setattr(dsa_utils, "is_cuda", lambda: True)
    with (
        envs.SGLANG_DSA_INDEXER_BF16_LOGITS.override(True),
        override_platform(is_sm100=is_sm100, is_sm90=is_sm90),
    ):
        assert dsa_utils.use_bf16_indexer_logits() is expected
        # Explicit BF16 logits override always disables MX logits.
        assert dsa_utils.use_mx_indexer_logits() is False


@pytest.mark.parametrize(
    "cuda,is_sm100,is_sm90,bf16_override,torch_backend,dcp_size,has_dg_mx,expected",
    [
        (True, True, False, False, False, 1, True, True),
        (True, False, True, False, False, 1, True, False),
        (False, True, False, False, False, 1, True, False),
        (True, True, False, True, False, 1, True, False),
        (True, True, False, False, True, 1, True, False),
        (True, True, False, False, False, 2, True, False),
        (True, True, False, False, False, 1, False, False),
    ],
)
def test_dsa_indexer_mx_logits_default_gates(
    monkeypatch,
    cuda,
    is_sm100,
    is_sm90,
    bf16_override,
    torch_backend,
    dcp_size,
    has_dg_mx,
    expected,
):
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa import utils as dsa_utils
    from sglang.srt.runtime_context import get_parallel, override_platform

    monkeypatch.setattr(dsa_utils, "is_cuda", lambda: cuda)
    monkeypatch.setattr(dsa_utils, "_use_torch_mqa_logits", lambda: torch_backend)
    monkeypatch.setattr(
        dsa_utils, "_deep_gemm_supports_mx_mqa_logits", lambda: has_dg_mx
    )
    with (
        envs.SGLANG_DSA_INDEXER_BF16_LOGITS.override(bf16_override),
        override_platform(is_sm100=is_sm100, is_sm90=is_sm90),
        get_parallel().override(attn_dcp_size=dcp_size),
    ):
        assert dsa_utils.use_mx_indexer_logits() is expected


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("sm90", True),
        ("sm100", True),
        ("sm103", True),
        ("gfx950", False),
        ("cpu", False),
    ],
)
def test_sigmoid_topk_mega_pre_dispatch_requires_cuda(fake_arch, arch, expected):
    from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused

    fake_arch(arch)
    dev = torch.device("cuda:0")
    scores = _FakeTensor((4, 256), dtype=torch.float32, device=dev)
    bias = _FakeTensor((256,), dtype=torch.float32, device=dev)
    x = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    assert fused.covered(scores, bias, 8, x, None) is expected


@pytest.mark.parametrize(
    "platform_kwargs,expected",
    [
        (dict(is_cuda=True, is_hip=False, is_sm90=True, device_sm=90), True),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=90), True),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=80), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=89), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=100), False),
        (dict(is_cuda=True, is_hip=False, is_sm90=False, device_sm=103), False),
        (dict(is_cuda=False, is_hip=True, is_sm90=False, device_sm=90), False),
        (dict(is_cuda=False, is_hip=False, is_sm90=False, device_sm=90), False),
    ],
)
def test_glm_loop_hopper_sm90_requires_cuda_not_rocm_cap90(platform_kwargs, expected):
    from sglang.srt.arg_groups.model_overrides import glm_loop as glm_loop_overrides
    from sglang.srt.runtime_context import override_platform

    with override_platform(is_npu=False, is_xpu=False, **platform_kwargs):
        assert glm_loop_overrides._is_hopper_sm90() is expected


def _install_jit_compile_target(
    monkeypatch,
    cached_cap: tuple[int, int] | None,
    *,
    cache_resolver: bool = False,
) -> None:
    from sglang.kernels.jit.utils import arch as jit_arch
    from sglang.kernels.jit.utils.common import cache_once

    if cached_cap is None:
        monkeypatch.setattr(arch_module, "_DEVICE_ARCH", DeviceArch())
    else:
        monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(*cached_cap))
    monkeypatch.setattr(jit_arch, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(jit_arch, "is_musa_runtime", lambda: False)
    monkeypatch.setattr(jit_arch, "is_sail_runtime", lambda: False)
    monkeypatch.setattr(jit_arch, "jit_cuda_version", lambda: (13, 0))
    resolver = (
        cache_once(jit_arch.get_compile_arch.__wrapped__)
        if cache_resolver
        else jit_arch.get_compile_arch.__wrapped__
    )
    monkeypatch.setattr(jit_arch, "get_compile_arch", resolver)


@pytest.mark.parametrize(
    "runtime,expected",
    [
        ("sm80", False),
        ("sm89", False),
        ("sm90", False),
        ("sm100", True),
        ("sm103", True),
        ("sm120", False),
        ("sm130", False),
        ("hip", False),
        ("cpu_tensor", False),
    ],
)
def test_mxfp8_quantize_swizzled_requires_cuda_sm100(monkeypatch, runtime, expected):
    from sglang.kernels.ops.quantization import mxfp8_quantize_swizzled as mqs

    dev = _install_cuda_runtime(monkeypatch, runtime)
    cap = _CUDA_RUNTIMES[runtime][3]
    _install_jit_compile_target(monkeypatch, cap if runtime != "hip" else None)
    assert mqs.is_supported_arch(dev) is expected
    x = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=dev)
    assert mqs.can_use_mxfp8_quantize_swizzled(x, True, 32) is expected
    if not expected:
        with pytest.raises(RuntimeError, match="SM100 or SM103"):
            mqs._jit_module(dev)


def test_mxfp8_quantize_swizzled_selector_rejects_invalid_inputs(monkeypatch):
    from sglang.kernels.ops.quantization import mxfp8_quantize_swizzled as mqs

    dev = _install_cuda_runtime(monkeypatch, "sm103")
    _install_jit_compile_target(monkeypatch, (10, 3))
    valid = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=dev)
    assert mqs.can_use_mxfp8_quantize_swizzled(valid, True, 32) is True
    assert mqs.can_use_mxfp8_quantize_swizzled(valid, True, 128) is True
    assert mqs.can_use_mxfp8_quantize_swizzled(valid, False, 32) is False
    assert mqs.can_use_mxfp8_quantize_swizzled(valid, True, 256) is False
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor((128, 6144), dtype=torch.float16, device=dev), True, 32
        )
        is False
    )
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor((128, 192), dtype=torch.bfloat16, device=dev), True, 32
        )
        is False
    )
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor((0, 6144), dtype=torch.bfloat16, device=dev), True, 32
        )
        is False
    )
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor(
                (128, 6144), dtype=torch.bfloat16, device=dev, contiguous=False
            ),
            True,
            32,
        )
        is False
    )
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor((128, 6144), dtype=torch.bfloat16, device=dev, data_ptr=1032),
            True,
            32,
        )
        is False
    )
    assert (
        mqs.can_use_mxfp8_quantize_swizzled(
            _FakeTensor((128, 6144), dtype=torch.bfloat16, device=torch.device("cpu")),
            True,
            32,
        )
        is False
    )

    # Launch grid_x / grid_y upper bounds prevent uint32 narrowing and CUDA grid_y overflow.
    for shape, accepted in (
        ((1, mqs._MAX_K_V8), True),
        ((1, mqs._MAX_K_V8 + 128), False),
        ((1, 134_217_728), False),
        ((1, (1 << 32) + 128), False),
        ((511, mqs._MAX_K_V8 + 128), False),
        ((512, mqs._MAX_K_V8 + 128), True),
        ((512, mqs._MAX_K_V32), True),
        ((512, mqs._MAX_K_V32 + 128), False),
        ((mqs._CUDA_MAX_GRID_X, 128), True),
        ((mqs._CUDA_MAX_GRID_X + 1, 128), False),
    ):
        t = _FakeTensor(shape, dtype=torch.bfloat16, device=dev)
        assert mqs.can_use_mxfp8_quantize_swizzled(t, True, 32) is accepted, shape
        if not accepted:
            with pytest.raises(ValueError):
                mqs.mxfp8_quantize_swizzled(t)


@pytest.mark.parametrize(
    "cached_cap,current_cap,tensor_cap,supported_dev,accepted",
    [
        ((10, 0), (10, 0), (9, 0), False, False),
        ((10, 0), (10, 0), (12, 0), False, False),
        ((9, 0), (9, 0), (10, 3), True, False),
        ((10, 0), (10, 0), (10, 3), True, False),
        ((10, 0), (10, 3), (10, 3), True, False),
        ((10, 3), (10, 3), (10, 3), True, True),
    ],
    ids=[
        "current_sm100_tensor_sm90",
        "current_sm100_tensor_sm120",
        "current_sm90_tensor_sm103",
        "current_sm100_tensor_sm103",
        "cached_sm100_active_and_tensor_sm103",
        "homogeneous_sm103",
    ],
)
def test_mxfp8_quantize_swizzled_queries_input_device_not_cached_arch(
    monkeypatch, cached_cap, current_cap, tensor_cap, supported_dev, accepted
):
    """Selector and JIT guard must validate input device, active device, and
    the real resolved JIT compile target."""
    from sglang.kernels.ops.quantization import mxfp8_quantize_swizzled as mqs

    _install_jit_compile_target(monkeypatch, cached_cap)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: tensor_cap if device == 1 else current_cap,
    )
    dev = torch.device("cuda:1")
    x = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=dev)

    assert mqs.is_supported_arch(dev) is supported_dev
    assert mqs.can_use_mxfp8_quantize_swizzled(x, True, 32) is accepted
    if not accepted:
        with pytest.raises(RuntimeError):
            mqs._jit_module(dev)
        with pytest.raises(RuntimeError):
            mqs.mxfp8_quantize_swizzled(x)


def test_mxfp8_quantize_swizzled_jit_guard_reflects_device_switch(monkeypatch):
    """Switching current device from SM100 to unsupported GPUs or to SM103 under
    cached SM100a must reject before touching the warm module cache; family policy
    (sm_100f) accepts SM103."""
    from sglang.kernels.jit.utils import arch as jit_arch
    from sglang.kernels.ops.quantization import mxfp8_quantize_swizzled as mqs
    from sglang.srt.environ import envs

    state = {"cap": (10, 0)}
    cached: dict[tuple[str, bool], SimpleNamespace] = {}

    def fake_load_cached(target_name, use_pdl):
        key = (target_name, use_pdl)
        if key not in cached:
            cached[key] = SimpleNamespace(target_name=target_name, use_pdl=use_pdl)
        return cached[key]

    _install_jit_compile_target(monkeypatch, (10, 0), cache_resolver=True)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: state["cap"]
    )
    monkeypatch.setattr(mqs, "_load_jit_module", fake_load_cached)
    monkeypatch.setattr(mqs, "is_arch_support_pdl", lambda: True)

    with envs.SGLANG_JIT_CUDA_ARCH_POLICY.override("specific"):
        mod = mqs._jit_module()
        assert mod.target_name == "10.0a"
        assert (
            jit_arch.resolve_compile_arch(None, mqs._KERNEL_NAME).target_name == "10.0a"
        )

        for unsupported in ((9, 0), (8, 0), (12, 0)):
            state["cap"] = unsupported
            with pytest.raises(RuntimeError, match="SM100 or SM103"):
                mqs._jit_module()

        # Supported SM103 still disagrees with cached specific target 10.0a.
        state["cap"] = (10, 3)
        dev = torch.device("cuda:1")
        x = _FakeTensor((128, 6144), dtype=torch.bfloat16, device=dev)
        assert mqs.is_supported_arch(dev) is True
        assert mqs.can_use_mxfp8_quantize_swizzled(x, True, 32) is False
        with pytest.raises(RuntimeError, match="10.0a.*SM103"):
            mqs._jit_module(dev)
        with pytest.raises(RuntimeError, match="10.0a.*SM103"):
            mqs._jit_module()

    # Family target 10.0f is binary-compatible with both SM100 and SM103.
    with envs.SGLANG_JIT_CUDA_ARCH_POLICY.override("family"):
        assert (
            jit_arch.resolve_compile_arch(None, mqs._KERNEL_NAME).target_name == "10.0f"
        )
        assert mqs.can_use_mxfp8_quantize_swizzled(x, True, 32) is True
        family_mod = mqs._jit_module(dev)
        assert family_mod.target_name == "10.0f"


@pytest.mark.parametrize(
    ("cap", "is_hip", "has_cuda", "expected"),
    [
        ((10, 0), False, True, True),
        ((10, 3), False, True, True),
        ((9, 0), False, True, False),
        ((10, 7), False, True, False),
        ((12, 0), False, True, False),
        ((10, 3), True, True, False),
        ((10, 0), False, False, False),
        ((10, 3), False, False, False),
    ],
)
def test_dsa_fp4_sm100_sm103_arch_guard(monkeypatch, cap, is_hip, has_cuda, expected):
    """dsa_fp4 CUDA JIT gather and dsa_loop SM100/SM103 helper accept only CUDA
    SM100 and SM103, rejecting SM90, SM107, SM120, ROCm, and non-CUDA."""
    from sglang.kernels.jit.utils.arch import CompileArch
    from sglang.kernels.ops._cuda_arch_guard import (
        SM100_SM103_CAPABILITIES,
        is_cuda_sm_in,
    )
    from sglang.kernels.ops.kvcache import dsa_fp4
    from sglang.srt.layers.attention.dsa import dsa_loop

    monkeypatch.setattr(torch.version, "cuda", "13.0" if has_cuda else None)
    monkeypatch.setattr(torch.version, "hip", "6.2" if is_hip else None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: has_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    monkeypatch.setattr(
        dsa_fp4,
        "resolve_compile_arch",
        lambda policy=None, kernel_name="": CompileArch(10, 0, "f"),
    )

    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cuda:0")) is expected

    backend = SimpleNamespace(device_capability=cap, device_is_cuda=has_cuda)
    assert dsa_loop._is_sm100_or_sm103_backend(backend) is expected

    # Verify gather_dsa_fp4 dispatches to CUDA JIT module iff expected is True.
    called = {"cuda": 0, "triton": 0}
    fake_cache = SimpleNamespace(
        dtype=torch.uint8,
        shape=(16, 1, dsa_fp4.DSA_FP4_ROW_BYTES),
        device=torch.device("cuda:0"),
        stride=lambda d: 512 if d == 0 else 1,
        storage_offset=lambda: 0,
        is_contiguous=lambda: True,
        data_ptr=lambda: 64,
    )
    fake_slots = SimpleNamespace(
        ndim=1,
        dtype=torch.int32,
        device=torch.device("cuda:0"),
        numel=lambda: 8192,
        stride=lambda d: 1,
    )
    monkeypatch.setattr(
        torch,
        "empty",
        lambda shape, dtype=None, device=None: SimpleNamespace(shape=shape),
    )
    monkeypatch.setattr(
        dsa_fp4,
        "_cuda_gather_module",
        lambda: SimpleNamespace(
            gather_slots=lambda c, s, o: called.__setitem__("cuda", called["cuda"] + 1)
        ),
    )
    monkeypatch.setattr(
        dsa_fp4,
        "_gather_kernel",
        {
            (1024, 8): lambda *a, **kw: called.__setitem__(
                "triton", called["triton"] + 1
            )
        },
    )

    dsa_fp4.gather_dsa_fp4(fake_cache, fake_slots)
    assert called["cuda"] == (1 if expected else 0)
    assert called["triton"] == (0 if expected else 1)


def test_dsa_fp4_arch_guard_heterogeneous_device_switch(monkeypatch):
    """Per-device capability and compile-arch compatibility checks prevent
    launching an incompatible JIT cubin across heterogeneous GPUs."""
    from sglang.kernels.jit.utils.arch import CompileArch
    from sglang.kernels.ops._cuda_arch_guard import (
        SM100_SM103_CAPABILITIES,
        is_cuda_sm_in,
    )
    from sglang.kernels.ops.kvcache import dsa_fp4
    from sglang.srt.layers.attention.dsa import dsa_loop

    caps = {0: (10, 3), 1: (9, 0), 2: (12, 0), 3: (10, 7), 4: (10, 0)}
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: caps[
            device.index if isinstance(device, torch.device) else (device or 0)
        ],
    )

    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cuda:0")) is True
    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cuda:1")) is False
    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cuda:2")) is False
    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cuda:3")) is False
    assert is_cuda_sm_in(SM100_SM103_CAPABILITIES, torch.device("cpu")) is False

    # Family target sm_100f serves both SM100 (cuda:4) and SM103 (cuda:0).
    monkeypatch.setattr(
        dsa_fp4,
        "resolve_compile_arch",
        lambda policy=None, kernel_name="": CompileArch(10, 0, "f"),
    )
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:0")) is True
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:4")) is True
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:1")) is False

    # Arch-specific sm_100a (e.g. CUDA < 12.9) must reject SM103 and accept SM100.
    monkeypatch.setattr(
        dsa_fp4,
        "resolve_compile_arch",
        lambda policy=None, kernel_name="": CompileArch(10, 0, "a"),
    )
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:4")) is True
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:0")) is False

    # Wrong-device compile target (sm_90a) must reject SM103 rather than launch.
    monkeypatch.setattr(
        dsa_fp4,
        "resolve_compile_arch",
        lambda policy=None, kernel_name="": CompileArch(9, 0, "a"),
    )
    assert dsa_fp4._can_use_cuda_gather(torch.device("cuda:0")) is False

    # Backend helper returns strict bool on stub/partial backends.
    assert (
        dsa_loop._is_sm100_or_sm103_backend(
            SimpleNamespace(device_capability=(10, 3), device_is_cuda=None)
        )
        is False
    )
    assert (
        dsa_loop._is_sm100_or_sm103_backend(SimpleNamespace(device_is_cuda=True))
        is False
    )


@pytest.mark.parametrize(
    "cap,is_hip,is_avail,dev_str,expected_sm90_plus,expected_sm10,expected_sm100_103",
    [
        ((8, 0), False, True, "cuda:0", False, False, False),
        ((9, 0), False, True, "cuda:0", True, False, False),
        ((10, 0), False, True, "cuda:0", True, True, True),
        ((10, 3), False, True, "cuda:0", True, True, True),
        ((10, 7), False, True, "cuda:0", True, True, False),
        ((12, 0), False, True, "cuda:0", True, False, False),
        ((10, 3), True, True, "cuda:0", False, False, False),
        ((10, 0), False, False, "cpu", False, False, False),
    ],
)
def test_standardized_arch_guards_r2_sites(
    monkeypatch,
    cap,
    is_hip,
    is_avail,
    dev_str,
    expected_sm90_plus,
    expected_sm10,
    expected_sm100_103,
):
    from sglang.kernels.ops.gemm import fp8_block_gemv
    from sglang.kernels.ops.moe import trtllm_local_rows
    from sglang.srt.layers.attention.dsa import dsa_indexer
    from sglang.srt.layers.communication import dp_collective

    monkeypatch.setattr(
        torch.version, "cuda", None if (is_hip or not is_avail) else "13.0"
    )
    monkeypatch.setattr(
        torch.version, "hip", "6.3.0" if is_hip else None, raising=False
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: is_avail)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: cap)
    dev = torch.device(dev_str)

    monkeypatch.setattr(dsa_indexer, "_is_cuda", is_avail and not is_hip)
    monkeypatch.setattr(
        dsa_indexer, "can_use_tiny_gemm", lambda n, k: True, raising=False
    )
    expected_max_m = (
        dsa_indexer._WK_WEIGHTS_TINY_GEMM_MAX_M if expected_sm90_plus else -1
    )
    assert dsa_indexer._wk_weights_tiny_gemm_max_m(160, 6144) == expected_max_m

    monkeypatch.setattr(
        dp_collective,
        "v2_push_slot_bytes",
        lambda group: 1024 * 1024 * 16,
    )
    monkeypatch.setattr(
        dp_collective.sp_collective, "register_comm", lambda *a, **k: None
    )

    class _FakeAR(dp_collective.CustomAllReduceV2):
        def __init__(self):
            self.disabled = False
            self.has_multicast = True
            self.group = None
            self.obj = object()
            self._ipc_manager = None

        def __del__(self):
            pass

    group = SimpleNamespace(
        world_size=4,
        ca_comm=_FakeAR(),
        _dp_collective_key="k",
        unique_name="tp",
    )
    src = _FakeTensor((4, 6144), dtype=torch.bfloat16, device=dev)
    dst = _FakeTensor((16, 6144), dtype=torch.bfloat16, device=dev)
    src.untyped_storage = lambda: SimpleNamespace(data_ptr=lambda: 0x1000)
    dst.untyped_storage = lambda: SimpleNamespace(data_ptr=lambda: 0x2000)
    src.element_size = lambda: 2
    dst.element_size = lambda: 2
    tuning = dp_collective._prepare(group, src, dst, src, gather=True)
    assert (tuning is not None) is expected_sm10

    monkeypatch.setattr(
        fp8_block_gemv,
        "load_jit",
        lambda *a, **k: SimpleNamespace(ok=True),
    )
    monkeypatch.setattr(fp8_block_gemv, "is_arch_support_pdl", lambda: True)
    if expected_sm10:
        assert fp8_block_gemv._jit_module.__wrapped__(1, 2048, 4, 2, 1, 0).ok is True
    else:
        with pytest.raises(RuntimeError, match="fp8_block_gemv targets SM100"):
            fp8_block_gemv._jit_module.__wrapped__(1, 2048, 4, 2, 1, 0)

    fake_fi = SimpleNamespace(__version__="0.7.3")
    monkeypatch.setitem(sys.modules, "flashinfer", fake_fi)
    monkeypatch.setitem(sys.modules, "flashinfer.fused_moe", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.fused_moe.core",
        SimpleNamespace(_build_trtllm_moe_namespace=lambda *a, **k: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit",
        SimpleNamespace(env=SimpleNamespace(FLASHINFER_CSRC_DIR=None)),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit.core",
        SimpleNamespace(gen_jit_spec=lambda *a, **k: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit.fused_moe",
        SimpleNamespace(trtllm_gen_fused_moe_build_inputs=lambda *a, **k: None),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.jit.utils",
        SimpleNamespace(write_if_different=lambda *a, **k: None),
    )
    if not expected_sm100_103:
        with pytest.raises(RuntimeError, match="requires SM100 or SM103"):
            trtllm_local_rows._local_rows_module.__wrapped__()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

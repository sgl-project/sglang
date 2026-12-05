# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.kernels.ops.quantization.fp8_quantize import fp8_quantize
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _requires_fp8_gpu():
    if not torch.cuda.is_available():
        return True
    return torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9)


pytestmark = pytest.mark.skipif(
    _requires_fp8_gpu(),
    reason="requires FP8-capable GPU (CUDA SM89+ or ROCm)",
)


def _reference_fp8(
    x: torch.Tensor, scale_inv: float, fp8_dtype: torch.dtype
) -> torch.Tensor:
    finfo = torch.finfo(fp8_dtype)
    scaled = (x.to(torch.float32) * scale_inv).clamp(min=finfo.min, max=finfo.max)
    return scaled.to(fp8_dtype)


@pytest.mark.parametrize("n", [1, 17, 64, 192, 384, 576, 768, 1536, 3072, 4096])
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("scale_inv", [1.0, 0.5])
@torch.inference_mode()
def test_fp8_quantize_shapes_and_non_pow2(
    n: int, in_dtype: torch.dtype, fp8_dtype: torch.dtype, scale_inv: float
):
    torch.manual_seed(0)
    x = torch.randn((13, n), dtype=in_dtype, device="cuda") * 10.0
    out = fp8_quantize(x, scale_inv=scale_inv, fp8_dtype=fp8_dtype)
    ref = _reference_fp8(x, scale_inv, fp8_dtype)
    assert out.shape == x.shape
    assert out.dtype == fp8_dtype
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.parametrize("n_slice", [64, 192])
@torch.inference_mode()
def test_fp8_quantize_strided_and_singleton_leading_views(n_slice: int):
    torch.manual_seed(1)
    # Last-dim slice view with a size-1 middle dimension, e.g. single-head MLA V.
    kv = torch.randn((7, 4, 128 + n_slice), dtype=torch.bfloat16, device="cuda")
    v_single_head = kv[:, 1:2, 128:]
    out = fp8_quantize(v_single_head)
    ref = _reference_fp8(v_single_head, 1.0, torch.float8_e4m3fn)
    assert out.shape == v_single_head.shape
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))

    # Pre-allocated strided output with singleton leading dim must preserve
    # untouched backing-buffer entries.
    sentinel = 0x5A
    out_backing = torch.full(
        (7, 4, 128 + n_slice), sentinel, dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    out_view = out_backing[:, 1:2, 128:]
    ret = fp8_quantize(v_single_head, out=out_view)
    assert ret.data_ptr() == out_view.data_ptr()
    assert torch.equal(out_view.view(torch.uint8), ref.view(torch.uint8))
    mask = torch.ones_like(out_backing.view(torch.uint8), dtype=torch.bool)
    mask[:, 1:2, 128:] = False
    assert torch.all(out_backing.view(torch.uint8)[mask] == sentinel)

    # 4D view with multiple singleton leading dimensions and uniform outer stride.
    x4 = torch.randn((3, 1, 2, 1, n_slice), dtype=torch.bfloat16, device="cuda")
    out4 = fp8_quantize(x4)
    ref4 = _reference_fp8(x4, 1.0, torch.float8_e4m3fn)
    assert torch.equal(out4.view(torch.uint8), ref4.view(torch.uint8))

    # 1D input.
    x1 = torch.randn((n_slice,), dtype=torch.bfloat16, device="cuda")
    out1 = fp8_quantize(x1)
    ref1 = _reference_fp8(x1, 1.0, torch.float8_e4m3fn)
    assert torch.equal(out1.view(torch.uint8), ref1.view(torch.uint8))


@torch.inference_mode()
def test_fp8_quantize_empty_tensors():
    for shape in [(0, 192), (4, 0, 192), (4, 0), (2, 3, 0)]:
        x = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
        out = fp8_quantize(x)
        assert out.shape == shape
        assert out.dtype == torch.float8_e4m3fn
        assert out.device == x.device


@torch.inference_mode()
def test_fp8_quantize_rejects_invalid_layouts():
    # Non-uniform leading strides across non-singleton dimensions.
    buf = torch.randn((2, 4, 3, 64), dtype=torch.bfloat16, device="cuda")
    non_uniform = buf[:, :1, :, :]  # shape (2, 1, 3, 64), stride (768, 192, 64, 1)
    with pytest.raises(ValueError, match="cannot flatten"):
        fp8_quantize(non_uniform)

    # Broadcast / overlapping output rows.
    x = torch.randn((4, 64), dtype=torch.bfloat16, device="cuda")
    out_broadcast = torch.empty(
        (1, 64), dtype=torch.float8_e4m3fn, device="cuda"
    ).expand(4, 64)
    with pytest.raises(ValueError, match="overlap"):
        fp8_quantize(x, out=out_broadcast)

    # 0D scalar input.
    with pytest.raises(ValueError, match="1D"):
        fp8_quantize(torch.tensor(1.0, dtype=torch.bfloat16, device="cuda"))

    # Input/output memory aliasing across tiles must be rejected.
    x_alias = torch.randn((2048,), dtype=torch.bfloat16, device="cuda")
    out_alias = x_alias.view(torch.float8_e4m3fn)[:2048]
    with pytest.raises(ValueError, match="overlap"):
        fp8_quantize(x_alias, out=out_alias)

    # Disjoint interleaved strided views in the same backing buffer whose
    # bounding intervals overlap must still be allowed.
    interleaved = torch.empty((2, 3072), dtype=torch.uint8, device="cuda")
    x_interleaved = interleaved[:, :2048].view(torch.float16)
    x_interleaved.normal_()
    out_interleaved = interleaved[:, 2048:].view(torch.float8_e4m3fn)
    ret_interleaved = fp8_quantize(x_interleaved, out=out_interleaved)
    assert torch.equal(
        ret_interleaved.view(torch.uint8),
        _reference_fp8(x_interleaved, 1.0, torch.float8_e4m3fn).view(torch.uint8),
    )

    # Interleaved views that overlap by even a single byte must be rejected.
    out_overlap_1b = interleaved[:, 2047 : 2047 + 1024].view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="overlap"):
        fp8_quantize(x_interleaved, out=out_overlap_1b)

    # Distinct-stride disjoint views whose bounding boxes intersect must be
    # allowed, while colliding rows must be rejected.
    mixed = torch.empty((4096,), dtype=torch.uint8, device="cuda")
    x_mixed = mixed.view(torch.bfloat16).as_strided((2, 64), (512, 1))
    x_mixed.normal_()
    # x occupies bytes [0, 128) and [1024, 1152); out occupies [256, 320) and [512, 576).
    out_mixed_ok = mixed.view(torch.float8_e4m3fn).as_strided(
        (2, 64), (256, 1), storage_offset=256
    )
    ret_mixed = fp8_quantize(x_mixed, out=out_mixed_ok)
    assert torch.equal(
        ret_mixed.view(torch.uint8),
        _reference_fp8(x_mixed, 1.0, torch.float8_e4m3fn).view(torch.uint8),
    )
    # Row 1 of out at [1024, 1088) collides with row 1 of x at [1024, 1152).
    out_mixed_bad = mixed.view(torch.float8_e4m3fn).as_strided(
        (2, 64), (768, 1), storage_offset=256
    )
    with pytest.raises(ValueError, match="overlap"):
        fp8_quantize(x_mixed, out=out_mixed_bad)

    # Disjoint contiguous slices of the same backing storage must still be allowed.
    storage = torch.empty((4096,), dtype=torch.uint8, device="cuda")
    x_disjoint = storage[:2048].view(torch.bfloat16)
    x_disjoint.normal_()
    out_disjoint = storage[2048 : 2048 + 1024].view(torch.float8_e4m3fn)
    ret = fp8_quantize(x_disjoint, out=out_disjoint)
    assert torch.equal(
        ret.view(torch.uint8),
        _reference_fp8(x_disjoint, 1.0, torch.float8_e4m3fn).view(torch.uint8),
    )


@pytest.mark.parametrize(
    ("m", "n"),
    [
        # BLOCK_M=16, BLOCK_N=256 (non-pow2 single tile)
        (2049, 192),
        # BLOCK_M=32, BLOCK_N=256 (large M, non-pow2 single tile)
        (16385, 192),
        # BLOCK_M capped to 16 with BLOCK_N=1024 and partial final column tile
        (16385, 1536),
    ],
)
@torch.inference_mode()
def test_fp8_quantize_large_m_and_multi_tile_regimes(m: int, n: int):
    torch.manual_seed(3)
    x = torch.randn((m, n), dtype=torch.bfloat16, device="cuda")
    out = fp8_quantize(x, scale_inv=0.75)
    ref = _reference_fp8(x, 0.75, torch.float8_e4m3fn)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


@torch.inference_mode()
def test_fp8_quantize_wide_1d_exceeds_grid_y_limit():
    # 65,536 tiles of width 1024 (> CUDA's 65,535 grid.y limit).
    n = 65_535 * 1024 + 1
    x = torch.full((n,), 1.5, dtype=torch.bfloat16, device="cuda")
    x[0] = -3.25
    x[65_535 * 1024 - 1] = 12.5
    x[-1] = 200.0
    out = fp8_quantize(x)
    out_bytes = out.view(torch.uint8)
    fill_byte = _reference_fp8(
        torch.tensor([1.5], dtype=torch.bfloat16, device="cuda"),
        1.0,
        torch.float8_e4m3fn,
    ).view(torch.uint8)[0]
    assert torch.all(out_bytes[1 : 65_535 * 1024 - 1] == fill_byte)
    check_idx = torch.tensor([0, 65_535 * 1024 - 1, n - 1], device="cuda")
    ref_spots = _reference_fp8(x[check_idx], 1.0, torch.float8_e4m3fn).view(torch.uint8)
    assert torch.equal(out_bytes[check_idx], ref_spots)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@torch.inference_mode()
def test_fp8_quantize_saturation(fp8_dtype: torch.dtype):
    vals = torch.tensor(
        [[-1e5, -1000.0, -0.5, 0.0, 0.5, 1000.0, 1e5]],
        dtype=torch.bfloat16,
        device="cuda",
    )
    out = fp8_quantize(vals, fp8_dtype=fp8_dtype)
    ref = _reference_fp8(vals, 1.0, fp8_dtype)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() < (9, 0),
    reason="PDL requires CUDA Hopper+ (SM90+)",
)
@pytest.mark.parametrize("n_slice", [192, 1536])
@torch.inference_mode()
def test_fp8_quantize_enable_pdl_non_pow2(n_slice: int):
    torch.manual_seed(2)
    kv = torch.randn((8, 2, 128 + n_slice), dtype=torch.bfloat16, device="cuda")
    v = kv[:, :1, 128:]
    out = fp8_quantize(v, scale_inv=0.25, enable_pdl=True)
    ref = _reference_fp8(v, 0.25, torch.float8_e4m3fn)
    assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

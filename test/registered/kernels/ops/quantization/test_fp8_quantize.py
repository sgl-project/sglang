import sys

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_quantize import fp8_quantize
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=16, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference_fp8_quantize(
    x: torch.Tensor, scale_inv: float, fp8_dtype: torch.dtype
) -> torch.Tensor:
    return (x.to(torch.float32) * scale_inv).to(fp8_dtype)


def _require_free_cuda_vram(min_bytes: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < min_bytes:
        pytest.skip(
            f"Requires at least {min_bytes / (1024**3):.1f} GiB free VRAM, "
            f"got {free_bytes / (1024**3):.1f} GiB"
        )


@pytest.mark.parametrize(
    ("shape", "dtype", "fp8_dtype", "scale_inv", "prealloc_out"),
    [
        ((33, 128), torch.bfloat16, torch.float8_e4m3fn, 1.0, False),
        ((64, 512), torch.float16, torch.float8_e4m3fn, 0.5, False),
        ((4, 17, 256), torch.bfloat16, torch.float8_e5m2, 0.25, True),
    ],
)
def test_fp8_quantize_matches_torch_reference(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    fp8_dtype: torch.dtype,
    scale_inv: float,
    prealloc_out: bool,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=dtype, device="cuda")
    out = torch.empty(shape, dtype=fp8_dtype, device="cuda") if prealloc_out else None

    actual = fp8_quantize(x, scale_inv=scale_inv, out=out, fp8_dtype=fp8_dtype)
    expected = _reference_fp8_quantize(x, scale_inv=scale_inv, fp8_dtype=fp8_dtype)

    if prealloc_out:
        assert actual is out
    assert actual.shape == x.shape
    assert actual.dtype == fp8_dtype
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_fp8_quantize_strided_last_dim_slice() -> None:
    torch.manual_seed(0)
    kv = torch.randn((16, 8, 256), dtype=torch.bfloat16, device="cuda")
    v = kv[..., 128:]

    actual = fp8_quantize(v, scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn)
    expected = _reference_fp8_quantize(v, scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn)

    assert actual.shape == v.shape
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


def test_fp8_quantize_large_contiguous_int64_offsets() -> None:
    """Offsets past 2^31 elements must not wrap in signed int32."""
    M, N = 524300, 4096  # 524300 * 4096 = 2,147,532,800 > 2^31 - 1
    _require_free_cuda_vram(9 * 1024**3)

    x = None
    out = None
    try:
        x = torch.zeros((M, N), dtype=torch.bfloat16, device="cuda")
        sentinel_rows = [0, 1, 524287, 524288, 524289, M - 1]
        for idx, row in enumerate(sentinel_rows, start=1):
            x[row].fill_(float(idx) * 0.75)

        out = fp8_quantize(x, scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn)
        torch.cuda.synchronize()

        for row in sentinel_rows:
            expected = _reference_fp8_quantize(
                x[row], scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn
            )
            assert torch.equal(out[row].view(torch.uint8), expected.view(torch.uint8))
        assert torch.count_nonzero(out[2].view(torch.uint8)).item() == 0
        assert torch.count_nonzero(out[524286].view(torch.uint8)).item() == 0
    finally:
        del out, x
        torch.cuda.empty_cache()


def test_fp8_quantize_large_strided_slice_int64_offsets() -> None:
    """Strided slice views crossing 2^31 row-stride offsets must stay 64-bit."""
    M, full_dim, qk_nope = 524300, 4096, 2048
    _require_free_cuda_vram(9 * 1024**3)

    kv = None
    out_contig = None
    out_buf = None
    try:
        kv = torch.zeros((M, full_dim), dtype=torch.bfloat16, device="cuda")
        v = kv[..., qk_nope:]
        sentinel_rows = [0, 1, 524287, 524288, 524289, M - 1]
        for idx, row in enumerate(sentinel_rows, start=1):
            kv[row, :qk_nope].fill_(9.0)
            v[row].fill_(float(idx) * 0.5)

        # Input row-stride offsets cross 2^31 even though v.numel() < 2^31.
        out_contig = fp8_quantize(v, scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn)
        torch.cuda.synchronize()
        for row in sentinel_rows:
            expected = _reference_fp8_quantize(
                v[row], scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn
            )
            assert torch.equal(
                out_contig[row].view(torch.uint8), expected.view(torch.uint8)
            )
        assert torch.count_nonzero(out_contig[2].view(torch.uint8)).item() == 0

        del out_contig
        out_contig = None

        # Pre-allocated strided output also crosses 2^31 in out_row_stride.
        out_buf = torch.zeros((M, full_dim), dtype=torch.float8_e4m3fn, device="cuda")
        out_view = out_buf[..., qk_nope:]
        returned = fp8_quantize(
            v, scale_inv=0.5, out=out_view, fp8_dtype=torch.float8_e4m3fn
        )
        torch.cuda.synchronize()
        assert returned is out_view
        for row in sentinel_rows:
            expected = _reference_fp8_quantize(
                v[row], scale_inv=0.5, fp8_dtype=torch.float8_e4m3fn
            )
            assert torch.equal(
                out_view[row].view(torch.uint8), expected.view(torch.uint8)
            )
            assert (
                torch.count_nonzero(out_buf[row, :qk_nope].view(torch.uint8)).item()
                == 0
            )
    finally:
        del out_buf, out_contig, kv
        torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

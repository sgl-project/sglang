"""MiniMax-M3 SwiGLU-OAI kernels must match the fp32 PyTorch formula and must
address rows whose element offset is past signed int32.

``swiglu_oai_split`` and ``swiglu_oai_mxfp8_quant`` compute
``gate * sigmoid(alpha * gate) * (up + beta)`` (optional clamp) on a split
``[*, 2I]`` layout. A 32-bit ``row * stride`` wraps once that product exceeds
``2**31 - 1``, so a strided view whose later rows sit past that boundary must
still read and write the intended elements. The fused MXFP8 quant kernel is
plain Triton (fp32 activation math and an e4m3 store); it does not use SM100
block-scaled MMA and is expected to run on Ada SM89 as well as newer GPUs.
"""

import sys

import pytest
import torch
import triton

from sglang.kernels.ops.activation.minimax_m3_swiglu import (
    _swiglu_oai_mxfp8_quant_kernel,
    swiglu_oai_mxfp8_quant,
    swiglu_oai_split,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=45, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA/ROCm GPU required"
)

DEVICE = "cuda"
ALPHA = 1.702
BETA = 1.0
LIMIT = 7.0
# Row 2 starts at 2 * stride elements, just past signed int32.
OVERFLOW_ROWS = 3
OVERFLOW_ROW = 2
# Live payload is tiny; the gap is what pushes the last row past 2**31.
SPLIT_INTER = 64
MXFP8_INTER = 32
# bf16 input + bf16 output backings, plus a little headroom.
OVERFLOW_BYTES = 2 * (2 * (2**30 + 256) * 2) + (512 << 20)


def _swiglu_oai_ref(
    gate_up: torch.Tensor,
    alpha: float,
    beta: float,
    limit: float | None,
) -> torch.Tensor:
    n_inter = gate_up.shape[-1] // 2
    gate = gate_up[..., :n_inter].float()
    up = gate_up[..., n_inter:].float()
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up + beta)


def _mxfp8_quant_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """OCP MXFP8: per-32 E8M0 scale with ceil(log2(amax / 448)) rounding."""
    orig_shape = x.shape
    n_inter = orig_shape[-1]
    blocked = x.float().reshape(*orig_shape[:-1], n_inter // 32, 32)
    amax = blocked.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    scale_biased = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    descale = torch.exp2(scale_biased - 127.0)
    quantized = (blocked / descale.unsqueeze(-1)).clamp(-448.0, 448.0)
    values = quantized.reshape(orig_shape).to(torch.float8_e4m3fn)
    scales = scale_biased.to(torch.uint8)
    return values, scales


def _dequant_mxfp8(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    n_inter = values.shape[-1]
    blocked = values.float().reshape(*values.shape[:-1], n_inter // 32, 32)
    descale = torch.exp2(scales.float() - 127.0)
    return (blocked * descale.unsqueeze(-1)).reshape(*values.shape)


def _relerr(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual_f = actual.float()
    expected_f = expected.float()
    return ((actual_f - expected_f).norm() / (expected_f.norm() + 1e-8)).item()


def _require_overflow_memory() -> None:
    free, _ = torch.cuda.mem_get_info()
    if free < OVERFLOW_BYTES:
        pytest.skip(
            f"needs ~{OVERFLOW_BYTES / 2**30:.1f} GiB free GPU memory for the "
            "int32-overflow strided views"
        )


def _strided_rows(
    backing: torch.Tensor, rows: int, cols: int, stride: int, offset: int = 0
) -> torch.Tensor:
    view = backing.as_strided((rows, cols), (stride, 1), offset)
    # Row OVERFLOW_ROW must sit past signed int32 so a 32-bit offset wraps.
    assert OVERFLOW_ROW * stride >= 2**31
    assert view.stride(0) == stride
    return view


def _fill_live_rows(view: torch.Tensor, generator: torch.Generator) -> None:
    for row in (0, OVERFLOW_ROW):
        view[row].copy_(
            torch.randn(view.shape[1], device=view.device, generator=generator).to(
                view.dtype
            )
            * 2
        )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("limit", [None, LIMIT])
@pytest.mark.parametrize(
    "shape,inter",
    [
        ((1, 64), 32),
        ((7, 128), 64),
        ((4, 3, 256), 128),
        ((33, 4096), 2048),
    ],
)
def test_swiglu_oai_split_matches_torch(dtype, limit, shape, inter):
    torch.manual_seed(0)
    gate_up = torch.randn(*shape[:-1], 2 * inter, device=DEVICE, dtype=dtype)
    expected = _swiglu_oai_ref(gate_up, ALPHA, BETA, limit).to(dtype)
    actual = swiglu_oai_split(gate_up, ALPHA, BETA, limit)
    assert actual.shape == (*shape[:-1], inter)
    torch.testing.assert_close(actual.float(), expected.float(), rtol=1.6e-2, atol=1e-2)


def test_swiglu_oai_split_writes_provided_out_and_fp32():
    torch.manual_seed(1)
    inter = 96
    gate_up = torch.randn(11, 2 * inter, device=DEVICE, dtype=torch.bfloat16)
    out = torch.empty(11, inter, device=DEVICE, dtype=torch.bfloat16)
    result = swiglu_oai_split(gate_up, ALPHA, BETA, LIMIT, out=out)
    assert result.data_ptr() == out.data_ptr()
    expected = _swiglu_oai_ref(gate_up, ALPHA, BETA, LIMIT)
    torch.testing.assert_close(out.float(), expected, rtol=1.6e-2, atol=1e-2)

    fp32 = swiglu_oai_split(gate_up, ALPHA, BETA, None, out_dtype=torch.float32)
    torch.testing.assert_close(
        fp32, _swiglu_oai_ref(gate_up, ALPHA, BETA, None), rtol=1e-5, atol=1e-5
    )


def _skip_unless_mxfp8() -> None:
    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("torch.float8_e4m3fn is required")
    # Ada SM89 supports e4m3fn tensors; this kernel is a Triton store, not SM100 MMA.
    try:
        torch.empty(1, device=DEVICE, dtype=torch.float8_e4m3fn)
    except (RuntimeError, TypeError) as exc:
        pytest.skip(f"float8_e4m3fn is not usable on this device: {exc}")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("limit", [None, LIMIT])
@pytest.mark.parametrize("m,inter", [(1, 32), (8, 64), (65, 256), (17, 2048)])
def test_swiglu_oai_mxfp8_quant_matches_unfused(dtype, limit, m, inter):
    _skip_unless_mxfp8()
    torch.manual_seed(2)
    gate_up = torch.randn(m, 2 * inter, device=DEVICE, dtype=dtype) * 0.5
    activated = _swiglu_oai_ref(gate_up, ALPHA, BETA, limit)
    q_ref, s_ref = _mxfp8_quant_ref(activated)
    q, s = swiglu_oai_mxfp8_quant(gate_up, ALPHA, BETA, limit)

    assert q.dtype == torch.float8_e4m3fn
    assert s.dtype == torch.uint8
    assert q.shape == (m, inter)
    assert s.shape == (m, inter // 32)
    # Last-bit amax differences can move the E8M0 exponent by one step.
    assert (s.int() - s_ref.int()).abs().max().item() <= 1
    assert _relerr(_dequant_mxfp8(q, s), _dequant_mxfp8(q_ref, s_ref)) < 1e-2
    # Fused path must stay close to the fp32 activation, not just to a requant.
    assert _relerr(_dequant_mxfp8(q, s), activated) < 5e-2


def test_swiglu_oai_split_row_offset_past_int32():
    """A row whose gate_up / output offset is past 2**31 must match PyTorch."""
    _require_overflow_memory()
    generator = torch.Generator(device=DEVICE).manual_seed(3)
    two_i = 2 * SPLIT_INTER
    in_stride = 2**30 + two_i
    out_stride = 2**30 + SPLIT_INTER
    in_backing = torch.empty(
        OVERFLOW_ROW * in_stride + two_i, device=DEVICE, dtype=torch.bfloat16
    )
    out_backing = torch.full(
        (OVERFLOW_ROW * out_stride + SPLIT_INTER,),
        123.0,
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    gate_up = _strided_rows(in_backing, OVERFLOW_ROWS, two_i, in_stride)
    out = _strided_rows(out_backing, OVERFLOW_ROWS, SPLIT_INTER, out_stride)
    _fill_live_rows(gate_up, generator)
    gate_up[1].zero_()
    # reshape(-1, 2I) inside the public API must keep the large row stride.
    assert gate_up.reshape(-1, two_i).stride(0) == in_stride

    result = swiglu_oai_split(gate_up, ALPHA, BETA, LIMIT, out=out)
    assert result.data_ptr() == out.data_ptr()
    for row in (0, OVERFLOW_ROW):
        expected = _swiglu_oai_ref(gate_up[row], ALPHA, BETA, LIMIT)
        torch.testing.assert_close(out[row].float(), expected, rtol=1.6e-2, atol=1e-2)
        assert out[row].isfinite().all()
    del in_backing, out_backing, gate_up, out, result
    torch.cuda.empty_cache()


def test_swiglu_oai_mxfp8_quant_row_offset_past_int32():
    """Fused MXFP8 quant must read a split row whose offset is past 2**31."""
    _skip_unless_mxfp8()
    _require_overflow_memory()
    generator = torch.Generator(device=DEVICE).manual_seed(4)
    two_i = 2 * MXFP8_INTER
    in_stride = 2**30 + two_i
    in_backing = torch.empty(
        OVERFLOW_ROW * in_stride + two_i, device=DEVICE, dtype=torch.bfloat16
    )
    gate_up = _strided_rows(in_backing, OVERFLOW_ROWS, two_i, in_stride)
    _fill_live_rows(gate_up, generator)
    gate_up[1].zero_()
    assert gate_up.reshape(-1, two_i).stride(0) == in_stride

    q, scales = swiglu_oai_mxfp8_quant(gate_up, ALPHA, BETA, LIMIT)
    for row in (0, OVERFLOW_ROW):
        activated = _swiglu_oai_ref(gate_up[row], ALPHA, BETA, LIMIT)
        q_ref, s_ref = _mxfp8_quant_ref(activated)
        assert (scales[row].int() - s_ref.int()).abs().max().item() <= 1
        assert (
            _relerr(_dequant_mxfp8(q[row], scales[row]), _dequant_mxfp8(q_ref, s_ref))
            < 1e-2
        )
        assert torch.isfinite(_dequant_mxfp8(q[row], scales[row])).all()
    del in_backing, gate_up, q, scales
    torch.cuda.empty_cache()


def test_swiglu_oai_mxfp8_quant_kernel_strided_output_past_int32():
    """Quant payload and E8M0 scales must land on rows past 2**31 elements.

    The public wrapper allocates contiguous ``q`` / ``scales``, so this launches
    the kernel with strided outputs the same way a packed workspace would.
    """
    _skip_unless_mxfp8()
    _require_overflow_memory()
    generator = torch.Generator(device=DEVICE).manual_seed(5)
    n_inter = MXFP8_INTER
    two_i = 2 * n_inter
    n_groups = n_inter // 32
    in_stride = 2**30 + two_i
    q_stride = 2**30 + n_inter
    s_stride = 2**30 + n_groups

    gate_up_backing = torch.empty(
        OVERFLOW_ROW * in_stride + two_i, device=DEVICE, dtype=torch.bfloat16
    )
    q_backing = torch.zeros(
        OVERFLOW_ROW * q_stride + n_inter, device=DEVICE, dtype=torch.float8_e4m3fn
    )
    scale_backing = torch.full(
        (OVERFLOW_ROW * s_stride + n_groups,),
        0xA5,
        device=DEVICE,
        dtype=torch.uint8,
    )
    gate_up = _strided_rows(gate_up_backing, OVERFLOW_ROWS, two_i, in_stride)
    q = _strided_rows(q_backing, OVERFLOW_ROWS, n_inter, q_stride)
    scales = _strided_rows(scale_backing, OVERFLOW_ROWS, n_groups, s_stride)
    _fill_live_rows(gate_up, generator)
    # Keep the unused middle input row finite so the launch cannot NaN-poison.
    gate_up[1].zero_()

    block_i = 256
    grid = (OVERFLOW_ROWS, triton.cdiv(n_inter, block_i))
    _swiglu_oai_mxfp8_quant_kernel[grid](
        gate_up,
        q,
        scales,
        n_inter,
        gate_up.stride(0),
        gate_up.stride(1),
        q.stride(0),
        q.stride(1),
        scales.stride(0),
        scales.stride(1),
        ALPHA,
        BETA,
        LIMIT,
        HAS_LIMIT=True,
        BLOCK_I=block_i,
        num_warps=4,
    )
    torch.cuda.synchronize()

    for row in (0, OVERFLOW_ROW):
        activated = _swiglu_oai_ref(gate_up[row], ALPHA, BETA, LIMIT)
        q_ref, s_ref = _mxfp8_quant_ref(activated)
        assert (scales[row].int() - s_ref.int()).abs().max().item() <= 1
        assert (
            _relerr(_dequant_mxfp8(q[row], scales[row]), _dequant_mxfp8(q_ref, s_ref))
            < 1e-2
        )
    # Scale sentinel sits in the unused gap, not on a live row. A wrapped store
    # of row 2 would miss the live scale row and typically leave it at 0xA5.
    assert not torch.all(scales[OVERFLOW_ROW] == 0xA5)
    del gate_up_backing, q_backing, scale_backing, gate_up, q, scales
    torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

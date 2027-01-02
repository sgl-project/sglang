"""Per-row symmetric fp8 quant in one launch: bitwise the torch reference
amax = |x|.amax(-1).float().clamp(1e-6); scale = amax / fp8_max;
q = (x.float() / scale).clamp(-fp8_max, fp8_max).to(fp8)."""

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_quant_per_row_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    K,
    stride_x,
    stride_q,
    inv_fp8_max,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < K
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0)
    # |x| is exact in the input dtype, so the max matches torch's amax before the float cast
    amax = tl.max(tl.abs(x), axis=0).to(tl.float32)
    amax = tl.maximum(amax, 1e-6)
    # torch divides by a Python scalar as a multiply by its fp32 reciprocal
    scale = amax * inv_fp8_max
    q = tl.div_rn(x.to(tl.float32), scale)
    q = tl.minimum(tl.maximum(q, -FP8_MAX), FP8_MAX)
    tl.store(q_ptr + row * stride_q + offs, q.to(q_ptr.dtype.element_ty), mask=mask)
    tl.store(scale_ptr + row, scale)


def fp8_quant_per_row(
    x: torch.Tensor, fp8_dtype: torch.dtype, fp8_max: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """(q [M, K] fp8_dtype, scale [M, 1] fp32) for a 2D x with unit last-dim stride."""
    assert x.dim() == 2 and x.stride(1) == 1
    M, K = x.shape
    q = torch.empty((M, K), dtype=fp8_dtype, device=x.device)
    scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    if M == 0:
        return q, scale
    _fp8_quant_per_row_kernel[(M,)](
        x,
        q,
        scale,
        K,
        x.stride(0),
        q.stride(0),
        (torch.tensor(1.0) / fp8_max).item(),
        FP8_MAX=fp8_max,
        BLOCK=triton.next_power_of_2(K),
        num_warps=8,
    )
    return q, scale

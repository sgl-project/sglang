"""Fused (residual add +) RMSNorm + dynamic per-token FP8 quant."""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_FP8 = torch.float8_e4m3fn


@triton.jit
def _rmsnorm_per_token_quant_kernel(
    x_ptr,
    residual_ptr,
    weight_ptr,
    out_ptr,
    scale_ptr,
    hidden,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # quant(x * rstd * w) == quant(x * w) with scale * rstd, so one read serves
    # both the variance and the per-token max.
    row = tl.program_id(0).to(tl.int64) * hidden
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(x_ptr + row + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RESIDUAL:
        x += tl.load(residual_ptr + row + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(
            residual_ptr + row + offs, x.to(residual_ptr.dtype.element_ty), mask=mask
        )
    xw = x * tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden + eps)
    scale = tl.max(tl.abs(xw), axis=0) / FP8_MAX
    scale_inv = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    q = tl.clamp(xw * scale_inv, -FP8_MAX, FP8_MAX)
    tl.store(out_ptr + row + offs, q.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(scale_ptr + tl.program_id(0), scale * rstd)


def rmsnorm_per_token_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``quant(rmsnorm(x [+ residual]) * weight)`` with one FP8 e4m3 scale per row.

    x, residual: contiguous [tokens, hidden]; residual is updated in place to
    x + residual. Keeps a row in registers: hidden <= 16384. Returns the FP8
    output and fp32 scales [tokens, 1], as ``sglang_per_token_quant_fp8``.
    """
    tokens, hidden = x.shape
    out = torch.empty_like(x, dtype=_FP8)
    scale = torch.empty(tokens, 1, device=x.device, dtype=torch.float32)
    block = triton.next_power_of_2(hidden)
    _rmsnorm_per_token_quant_kernel[(tokens,)](
        x,
        x if residual is None else residual,
        weight,
        out,
        scale,
        hidden,
        eps,
        HAS_RESIDUAL=residual is not None,
        FP8_MAX=torch.finfo(_FP8).max,
        BLOCK=block,
        num_warps=min(max(block // 256, 4), 16),
    )
    return out, scale

"""Fused residual add + RMSNorm in Triton, aiter ``rmsnorm2d_fwd_with_add``'s contract and rounding points:
``residual_out = rnd(x + residual)``, ``out = rnd(s * rsqrt(mean(s * s) + eps) * weight)`` with ``s`` the FP32 sum
(not the rounded one) and one rounding of the product; ``rmsnorm_triton`` is the same without the residual (aiter
``rmsnorm2d_fwd``'s contract, ``s = x``). Rows must be contiguous."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(
    X,
    RES,
    W,
    OUT,
    RES_OUT,
    eps,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_RES: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < H
    s = tl.load(X + row * H + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        s += tl.load(RES + row * H + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(RES_OUT + row * H + cols, s.to(RES_OUT.dtype.element_ty), mask=mask)
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) / H + eps)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * H + cols, (s * rstd * w).to(OUT.dtype.element_ty), mask=mask)


def add_rmsnorm_triton_supported(x: torch.Tensor) -> bool:
    return x.dim() == 2 and 0 < x.shape[1] <= 16384


def add_rmsnorm_triton(
    out: torch.Tensor,
    x: torch.Tensor,
    residual: torch.Tensor,
    residual_out: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    """Writes ``out`` and ``residual_out`` (both shaped like ``x`` [M, H])."""
    m, h = x.shape
    if m == 0:
        return
    block = triton.next_power_of_2(h)
    _add_rmsnorm_kernel[(m,)](
        x.contiguous(),
        residual.contiguous(),
        weight,
        out,
        residual_out,
        float(eps),
        H=h,
        BLOCK=block,
        num_warps=8 if block >= 4096 else 4,
    )


def rmsnorm_triton(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    """Writes ``out`` (shaped like ``x`` [M, H]): RMSNorm without a residual."""
    m, h = x.shape
    if m == 0:
        return
    block = triton.next_power_of_2(h)
    x = x.contiguous()
    _add_rmsnorm_kernel[(m,)](
        x,
        x,
        weight,
        out,
        out,
        float(eps),
        H=h,
        BLOCK=block,
        HAS_RES=False,
        num_warps=8 if block >= 4096 else 4,
    )

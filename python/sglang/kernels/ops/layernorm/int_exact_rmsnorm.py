"""Exact RMSNorm of the int_exact recipe (quantization="int_exact").

y = round((x * r) * w) with r = rsqrt(tree_sum(x * x) / K + eps), a fixed pairwise tree and
a portable rsqrt; with a residual, x = round(x + residual) first (returned as the new
residual). Optionally also the per-row int8 codes of y for the int_exact linear layer that
reads it, the same codes int_exact_quant8 makes from y.

Coverage: any float dtype, rows up to the Triton block limit; ROCm (CUDA not yet verified).
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import (
    div_rn,
    int8_codes,
    int8_row_scale,
    rsqrt_portable,
    tree_sum,
)


@triton.jit
def _int_exact_rmsnorm_kernel(
    X,
    R,
    RO,
    W,
    Y,
    Q,
    S,
    K,
    stride,
    stride_r,
    eps,
    P: tl.constexpr,
    LOG2: tl.constexpr,
    HAS_R: tl.constexpr,
    QUANT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)  # row * K can pass 2^31 in long prefills
    c = tl.arange(0, P)
    m = c < K
    x = tl.load(X + row * stride + c, mask=m, other=0.0).to(tl.float32)
    if HAS_R:
        x = x + tl.load(R + row * stride_r + c, mask=m, other=0.0).to(tl.float32)
        x = x.to(RO.dtype.element_ty)
        tl.store(RO + row * K + c, x, mask=m)
        x = x.to(tl.float32)
    ss = tree_sum(x * x, P, LOG2)
    r = rsqrt_portable(div_rn(ss, tl.zeros_like(ss) + K) + eps)
    w = tl.load(W + c, mask=m, other=0.0).to(tl.float32)
    y = ((x * r) * w).to(Y.dtype.element_ty)
    tl.store(Y + row * K + c, y, mask=m)
    if QUANT:
        v = y.to(tl.float32)
        sc = int8_row_scale(v)
        tl.store(Q + row * K + c, int8_codes(v, sc), mask=m)
        tl.store(S + row, sc)


def int_exact_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: Optional[torch.Tensor] = None,
    quant: bool = False,
) -> Tuple[
    torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]
]:
    """Rows of ``x`` [..., K] -> (y, new residual or None, int8 codes [R, K] or None,
    fp32 scales [R] or None); y and the residual have x's shape and dtype."""
    shp = x.shape
    x2 = x.reshape(-1, shp[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    R, K = x2.shape
    y = torch.empty(R, K, dtype=x.dtype, device=x.device)
    r2 = ro = y
    if residual is not None:
        r2 = residual.reshape(-1, K)
        if r2.stride(-1) != 1:
            r2 = r2.contiguous()
        ro = torch.empty(R, K, dtype=x.dtype, device=x.device)
    q = s = y
    if quant:
        q = torch.empty(R, K, dtype=torch.int8, device=x.device)
        s = torch.empty(R, dtype=torch.float32, device=x.device)
    if R:
        P = triton.next_power_of_2(K)
        _int_exact_rmsnorm_kernel[(R,)](
            x2,
            r2,
            ro,
            weight,
            y,
            q,
            s,
            K,
            x2.stride(0),
            r2.stride(0),
            eps,
            P=P,
            LOG2=P.bit_length() - 1,
            HAS_R=residual is not None,
            QUANT=quant,
            enable_fp_fusion=False,
        )
    return (
        y.view(shp),
        ro.view(shp) if residual is not None else None,
        q if quant else None,
        s if quant else None,
    )

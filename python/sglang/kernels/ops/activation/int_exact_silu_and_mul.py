"""Exact SiLU-and-mul of the int_exact recipe (quantization="int_exact").

a = round((g / (1 + exp(-g))) * u) on [gate | up] rows, with a portable exp and true
division. Optionally also the per-row int8 codes of a for the next int_exact linear layer,
the same codes int_exact_quant8 makes from a.

Coverage: any float dtype; ROCm (CUDA not yet verified). The fused codes take one program per row, which
is faster than two launches up to 4,096-wide rows (MoE experts) and slower beyond (dense
MLPs, measured on MI350X), so wider rows return no codes and the caller quantizes them.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import div_rn, exp_portable, int8_codes, int8_row_scale

FUSED_CODES_MAX_WIDTH = 4096


@triton.jit
def _int_exact_silu_and_mul_kernel(GU, A, I, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(
        0, BLOCK
    )  # rows * I can pass 2^31
    m = i < n
    row, col = i // I, i % I
    g = tl.load(GU + row * 2 * I + col, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + row * 2 * I + I + col, mask=m, other=0.0).to(tl.float32)
    e = exp_portable(tl.minimum(tl.maximum(-g, -80.0), 80.0))
    tl.store(A + i, (div_rn(g, 1.0 + e) * u).to(A.dtype.element_ty), mask=m)


@triton.jit
def _int_exact_silu_and_mul_codes_kernel(GU, A, Q, S, I, P: tl.constexpr):
    """One row of _int_exact_silu_and_mul_kernel, then the int8 codes of the rounded row."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, P)
    m = c < I
    g = tl.load(GU + row * 2 * I + c, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + row * 2 * I + I + c, mask=m, other=0.0).to(tl.float32)
    e = exp_portable(tl.minimum(tl.maximum(-g, -80.0), 80.0))
    a = (div_rn(g, 1.0 + e) * u).to(A.dtype.element_ty)
    tl.store(A + row * I + c, a, mask=m)
    x = tl.where(m, a.to(tl.float32), 0.0)
    sc = int8_row_scale(x)
    tl.store(Q + row * I + c, int8_codes(x, sc), mask=m)
    tl.store(S + row, sc)


def int_exact_silu_and_mul(
    x: torch.Tensor, quant: bool = False
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """x [..., 2 I] -> (a [..., I], int8 codes [R, I], fp32 scales [R]); the codes and
    scales are None unless quant is set and the row is at most FUSED_CODES_MAX_WIDTH wide."""
    I = x.shape[-1] // 2
    x2 = x.reshape(-1, 2 * I).contiguous()
    R = x2.shape[0]
    a = torch.empty(R, I, dtype=x.dtype, device=x.device)
    if quant and I <= FUSED_CODES_MAX_WIDTH:
        q = torch.empty(R, I, dtype=torch.int8, device=x.device)
        s = torch.empty(R, dtype=torch.float32, device=x.device)
        if R:
            _int_exact_silu_and_mul_codes_kernel[(R,)](
                x2, a, q, s, I, P=triton.next_power_of_2(I), enable_fp_fusion=False
            )
        return a.view(*x.shape[:-1], I), q, s
    n = R * I
    if n:
        _int_exact_silu_and_mul_kernel[(triton.cdiv(n, 1024),)](
            x2, a, I, n, BLOCK=1024, enable_fp_fusion=False
        )
    return a.view(*x.shape[:-1], I), None, None

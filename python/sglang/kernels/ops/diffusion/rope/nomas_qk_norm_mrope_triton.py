# SPDX-License-Identifier: Apache-2.0
"""Nomas PixelUMM Q/K normalization and three-axis RoPE, with FP32 products."""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches
from sglang.kernels.ops.diffusion.norm.rmsnorm_cast_before_weight_bitexact import (
    _fold_halves,
)


# The element count, token count and strides change with the resolution, so
# they stay out of the constexprs. N and the strides keep Triton's divisibility
# hint. BLOCK divides 128 * HEADS, so a program stays inside one (batch, token)
# pair and divides by TOKENS once, not per element.
@triton.jit(do_not_specialize=["TOKENS"])
def _qk_norm_mrope_kernel(
    X,
    MT,
    MH,
    WT,
    WH,
    COS,
    SIN,
    OUT,
    N,
    TOKENS,
    HEADS: tl.constexpr,
    BS,
    TS,
    HS,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tl.static_assert((128 * HEADS) % BLOCK == 0)
    start = tl.program_id(0) * BLOCK
    off = start + tl.arange(0, BLOCK)
    valid = off < N
    col = off % 128
    row = off // 128
    pair = start // (128 * HEADS)
    token = pair % TOKENS
    batch = pair // TOKENS
    head = row % HEADS
    src = batch * BS + token * TS + head * HS
    half = tl.where(col < 64, 32, 16)
    partner = col ^ half
    x = tl.load(X + src + col, valid, 0).to(tl.float32)
    xp = tl.load(X + src + partner, valid, 0).to(tl.float32)
    wt = tl.load(WT + col, valid & (col < 64), 0).to(tl.float32)
    wh = tl.load(WH + col - 64, valid & (col >= 64), 0).to(tl.float32)
    wtp = tl.load(WT + partner, valid & (partner < 64), 0).to(tl.float32)
    whp = tl.load(WH + partner - 64, valid & (partner >= 64), 0).to(tl.float32)
    mt = tl.load(MT + row, valid, 0)
    mh = tl.load(MH + row, valid, 0)
    rstd = libdevice.rsqrt(tl.where(col < 64, mt, mh) + EPS)
    normal = mul_rn_f32(tl.where(col < 64, wt, wh), mul_rn_f32(x, rstd))
    rotated = mul_rn_f32(tl.where(partner < 64, wtp, whp), mul_rn_f32(xp, rstd))
    rotated = tl.where((col & half) == 0, -rotated, rotated)
    c = tl.load(COS + token * 128 + col, valid, 0)
    s = tl.load(SIN + token * 128 + col, valid, 0)
    # Match Inductor's emulate_precision_casts: round both products before
    # adding. Packed FP32 lowering can contract even with enable_fp_fusion=False.
    result = mul_rn_f32(normal, c) + mul_rn_f32(rotated, s)
    tl.store(OUT + off, result, valid)


@replay_launches
def fused_nomas_qk_norm_mrope(
    x: torch.Tensor,
    mean_t: torch.Tensor,
    mean_hw: torch.Tensor,
    eps: float,
    weight_t: torch.Tensor,
    weight_hw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Reuse ATen means and the compiled parameter graph's FP32 rounding."""
    if not (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and all(size > 0 for size in x.shape)
        and x.shape[-1] == 128
        and x.stride(-1) == 1
    ):
        raise ValueError("Expected CUDA BF16 [B,S,H,128] with contiguous columns")
    batch, tokens, heads, _ = x.shape
    for mean in (mean_t, mean_hw):
        if not (
            mean.device == x.device
            and mean.dtype == torch.float32
            and mean.shape == (batch, tokens, heads, 1)
            and mean.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous FP32 [B,S,H,1] mean squares on the input device"
            )
    for weight in (weight_t, weight_hw):
        if not (
            weight.device == x.device
            and weight.dtype == torch.bfloat16
            and weight.shape == (64,)
            and weight.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous BF16 [64] weights on the input device"
            )
    for table in (cos, sin):
        if not (
            table.device == x.device
            and table.dtype == torch.float32
            and table.shape == (1, tokens, 1, 128)
            and table.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous FP32 [1,S,1,128] RoPE tables on the input device"
            )
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    # The largest power of two that divides 128 * heads, capped at 1024.
    block = min(1024, 128 * heads & -(128 * heads))
    with torch.cuda.device(x.device):
        _qk_norm_mrope_kernel[(triton.cdiv(x.numel(), block),)](
            x,
            mean_t,
            mean_hw,
            weight_t,
            weight_hw,
            cos,
            sin,
            out,
            x.numel(),
            tokens,
            heads,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            eps,
            block,
            enable_fp_fusion=False,
        )
    return out


@triton.jit
def _mean_square_64(x64, ROWS: tl.constexpr):
    """ATen DIM=64 unvectorized FP32 mean-square order (two elements per warp lane)."""
    total = _fold_halves(mul_rn_f32(x64, x64), ROWS, 32)
    total = _fold_halves(total, ROWS, 16)
    total = _fold_halves(total, ROWS, 8)
    total = _fold_halves(total, ROWS, 4)
    total = _fold_halves(total, ROWS, 2)
    total = _fold_halves(total, ROWS, 1)
    return mul_rn_f32(tl.reshape(total, (ROWS,)), 1.0 / 64.0)


@triton.jit(do_not_specialize=["TOKENS", "M"])
def _qk_norm_mrope_onepass_kernel(
    X,
    WT,
    WH,
    COS,
    SIN,
    OUT,
    M,
    TOKENS,
    HEADS: tl.constexpr,
    BS,
    TS,
    HS,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = rows < M
    head = rows % HEADS
    pair = rows // HEADS
    token = pair % TOKENS
    batch = pair // TOKENS
    src = batch * BS + token * TS + head * HS

    c64 = tl.arange(0, 64)
    xt = tl.load(X + src[:, None] + c64[None, :], valid[:, None], 0).to(tl.float32)
    xh = tl.load(X + src[:, None] + 64 + c64[None, :], valid[:, None], 0).to(tl.float32)

    mt = _mean_square_64(xt, ROWS)
    mh = _mean_square_64(xh, ROWS)
    rstd_t = libdevice.rsqrt(mt + EPS)[:, None]
    rstd_h = libdevice.rsqrt(mh + EPS)[:, None]

    wt = tl.load(WT + c64).to(tl.float32)[None, :]
    wh = tl.load(WH + c64).to(tl.float32)[None, :]

    nt = mul_rn_f32(wt, mul_rn_f32(xt, rstd_t))
    nh = mul_rn_f32(wh, mul_rn_f32(xh, rstd_h))

    # T section (64): rotate_half swaps [0:32] and [32:64] as (-hi, +lo).
    nt_lo, nt_hi = tl.split(tl.permute(tl.reshape(nt, (ROWS, 2, 32)), (0, 2, 1)))
    rt = tl.reshape(tl.permute(tl.join(-nt_hi, nt_lo), (0, 2, 1)), (ROWS, 64))

    # H and W sections (32 each): rotate_half swaps [0:16] and [16:32] as (-hi, +lo).
    nh_lo, nh_hi = tl.split(tl.permute(tl.reshape(nh, (ROWS, 2, 2, 16)), (0, 1, 3, 2)))
    rh = tl.reshape(tl.permute(tl.join(-nh_hi, nh_lo), (0, 1, 3, 2)), (ROWS, 64))

    ct = tl.load(COS + token[:, None] * 128 + c64[None, :], valid[:, None], 0)
    st = tl.load(SIN + token[:, None] * 128 + c64[None, :], valid[:, None], 0)
    ch = tl.load(COS + token[:, None] * 128 + 64 + c64[None, :], valid[:, None], 0)
    sh = tl.load(SIN + token[:, None] * 128 + 64 + c64[None, :], valid[:, None], 0)

    out_t = (mul_rn_f32(nt, ct) + mul_rn_f32(rt, st)).to(tl.bfloat16)
    out_h = (mul_rn_f32(nh, ch) + mul_rn_f32(rh, sh)).to(tl.bfloat16)

    dst = rows[:, None] * 128
    tl.store(OUT + dst + c64[None, :], out_t, valid[:, None])
    tl.store(OUT + dst + 64 + c64[None, :], out_h, valid[:, None])


@replay_launches
def fused_nomas_qk_norm_mrope_onepass(
    x: torch.Tensor,
    eps: float,
    weight_t: torch.Tensor,
    weight_hw: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Single-pass bit-exact PixelUMM Q/K split RMSNorm + three-axis MRoPE.

    Computes both 64-element mean-squares in-register using ATen's exact
    reduction order, avoiding separate mean-square kernels, chunked copies,
    and intermediate FP32 square buffers.
    """
    if not (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype == torch.bfloat16
        and x.ndim == 4
        and all(size > 0 for size in x.shape)
        and x.shape[-1] == 128
        and x.stride(-1) == 1
        and 16 <= x.shape[0] * x.shape[1] * x.shape[2]
        and x.numel() < 2**29
    ):
        raise ValueError(
            "Expected CUDA BF16 [B,S,H,128] with >=16 rows and contiguous columns"
        )
    batch, tokens, heads, _ = x.shape
    for weight in (weight_t, weight_hw):
        if not (
            weight.device == x.device
            and weight.dtype == torch.bfloat16
            and weight.shape == (64,)
            and weight.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous BF16 [64] weights on the input device"
            )
    for table in (cos, sin):
        if not (
            table.device == x.device
            and table.dtype == torch.float32
            and table.shape == (1, tokens, 1, 128)
            and table.is_contiguous()
        ):
            raise ValueError(
                "Expected contiguous FP32 [1,S,1,128] RoPE tables on the input device"
            )
    if not math.isfinite(eps) or eps < 0:
        raise ValueError("eps must be finite and nonnegative")
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    rows = batch * tokens * heads
    with torch.cuda.device(x.device):
        _qk_norm_mrope_onepass_kernel[(triton.cdiv(rows, 16),)](
            x,
            weight_t,
            weight_hw,
            cos,
            sin,
            out,
            rows,
            tokens,
            heads,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            eps,
            16,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out

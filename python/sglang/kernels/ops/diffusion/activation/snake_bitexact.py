# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused Snake / SnakeBeta activation for audio VAEs.

Fuses the eager PyTorch chain::

    alpha = torch.exp(alpha) if logscale else alpha
    beta = torch.exp(beta) if logscale else beta
    x = x + (beta + eps).reciprocal() * torch.sin(alpha * x).pow(2)

from 7-9 separate elementwise CUDA kernels (and 5-7 full-tensor intermediate
HBM round-trips) into a single Triton kernel while reproducing every ATen
per-op fp32-opmath rounding boundary for FP32, BF16, and FP16.

Per-channel ``alpha`` / ``beta`` scalars (including optional ``exp``,
``+ eps``, and ``reciprocal``) are computed once per CTA instead of per element.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from triton.language.extra.cuda import libdevice  # type: ignore

from sglang.kernels.numerics import div_rn_f32, mul_rn_f32
from sglang.kernels.ops.diffusion.common.platform import is_cuda

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_DTYPE_TO_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}


@triton.jit
def _round_op(value, DTYPE_CODE: tl.constexpr):
    if DTYPE_CODE == 1:
        return value.to(tl.bfloat16).to(tl.float32)
    if DTYPE_CODE == 2:
        return value.to(tl.float16).to(tl.float32)
    return value


@triton.jit
def _snake_bitexact_kernel(
    out_ptr,
    x_ptr,
    alpha_ptr,
    beta_ptr,
    C,
    T,
    FLAT_TILES: tl.constexpr,
    DENSE: tl.constexpr,
    stride_b,
    stride_c,
    stride_t,
    eps,
    LOGSCALE: tl.constexpr,
    DTYPE_CODE: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # grid.y cannot exceed 65535 even when the flattened spatial axis is larger.
    if FLAT_TILES:
        pid = tl.program_id(0)
        bc = (pid // FLAT_TILES).to(tl.int64)
        t_blk = (pid % FLAT_TILES).to(tl.int64)
    else:
        bc = tl.program_id(0).to(tl.int64)
        t_blk = tl.program_id(1).to(tl.int64)
    c = bc % C

    a = tl.load(alpha_ptr + c).to(tl.float32)
    b = tl.load(beta_ptr + c).to(tl.float32)
    if LOGSCALE:
        a = _round_op(libdevice.exp(a), DTYPE_CODE)
        b = _round_op(libdevice.exp(b), DTYPE_CODE)
    b_eps = _round_op(b + eps, DTYPE_CODE)
    inv = _round_op(div_rn_f32(1.0, b_eps), DTYPE_CODE)

    t_offs = t_blk * BLOCK_T + tl.arange(0, BLOCK_T)
    mask = t_offs < T
    row_base = bc * T
    if DENSE:
        offsets = row_base + t_offs
    else:
        # Read directly from cropped or strided audio, writing a dense output.
        offsets = (bc // C) * stride_b + c * stride_c + t_offs * stride_t
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    ax = _round_op(mul_rn_f32(a, x), DTYPE_CODE)
    s = _round_op(libdevice.sin(ax), DTYPE_CODE)
    s2 = _round_op(mul_rn_f32(s, s), DTYPE_CODE)
    term = _round_op(mul_rn_f32(inv, s2), DTYPE_CODE)
    y = x + term
    tl.store(out_ptr + row_base + t_offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def can_use_fused_snake_bitexact(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor | None = None,
) -> bool:
    """Return True if ``(x, alpha, beta)`` satisfies the bit-exact CUDA contract."""
    if not (
        is_cuda()
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and x.is_cuda
        and x.ndim >= 3
        and x.numel() > 0
        and x.dtype in _SUPPORTED_DTYPES
        and alpha.is_cuda
        and alpha.device == x.device
        and alpha.dtype == x.dtype
        and alpha.numel() == x.shape[1]
    ):
        return False
    if beta is not None and not (
        beta.is_cuda
        and beta.device == x.device
        and beta.dtype == x.dtype
        and beta.numel() == x.shape[1]
    ):
        return False
    return True


def fused_snake_bitexact(
    x: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor | None = None,
    *,
    logscale: bool = False,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Bit-exact fused Snake / SnakeBeta activation over ``[B, C, *spatial]``."""
    if not can_use_fused_snake_bitexact(x, alpha, beta):
        raise RuntimeError("invalid input for fused_snake_bitexact")

    orig_shape = x.shape
    batch, channels = orig_shape[0], orig_shape[1]
    x_flat = x.reshape(batch, channels, -1)
    t_len = x_flat.shape[2]
    alpha_1d = alpha.reshape(channels).contiguous()
    beta_1d = alpha_1d if beta is None else beta.reshape(channels).contiguous()
    out = torch.empty_like(x_flat, memory_format=torch.contiguous_format)

    block_t = 1024 if t_len >= 1024 else triton.next_power_of_2(max(t_len, 64))
    tiles_per_row = triton.cdiv(t_len, block_t)
    rows = batch * channels
    flat_tiles = tiles_per_row if tiles_per_row > 65535 else 0
    grid = (rows * tiles_per_row,) if flat_tiles else (rows, tiles_per_row)
    _snake_bitexact_kernel[grid](
        out,
        x_flat,
        alpha_1d,
        beta_1d,
        channels,
        t_len,
        flat_tiles,
        x_flat.is_contiguous(),
        *x_flat.stride(),
        float(eps),
        LOGSCALE=logscale,
        DTYPE_CODE=_DTYPE_TO_CODE[x.dtype],
        BLOCK_T=block_t,
        enable_fp_fusion=False,
    )
    return out.reshape(orig_shape)

# SPDX-License-Identifier: Apache-2.0
"""Bit-exact rotate-half RoPE for FP32 ``(B, S, H, D)`` activations.

Replaces the eager chain

    ``rotate_half(x) = cat(-x2, x1); x * cos + rotate_half(x) * sin``

with fp32 ``cos``/``sin`` tables of shape ``(B, S, D)`` (broadcast across the
heads), five kernels per tensor, with one launch.  Both products are rounded
to fp32 (``mul_rn_f32``) and FMA contraction is disabled, so the add matches
aten's separate ``mul``/``add`` kernels bit for bit -- the same rounding
boundaries as ``fused_rope_rotate_half_fp32`` (which assumes a shared
``(S, D)`` table and a single head count for ``q`` and ``k``).

Columns past a partial rotary span are handled by the caller's table: Gemma-4
proportional layers pad ``inv_freq`` with zeros, so their ``cos``/``sin`` tail
is exactly ``1``/``0`` and both paths multiply it the same way.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


# Head count and element count are request shapes: runtime args, not
# constexprs, so only D recompiles per model geometry.
@triton.jit(do_not_specialize=["N", "H"])
def _rope_rotate_half_fp32_rows_kernel(
    Out,
    X,
    Cos,
    Sin,
    N,
    H,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    col = offsets % D
    rotated = offsets + tl.where(col < D // 2, D // 2, -D // 2)
    row = offsets // (H * D)
    c = tl.load(Cos + row * D + col, mask, other=0)
    s = tl.load(Sin + row * D + col, mask, other=0)
    x = tl.load(X + offsets, mask, other=0)
    r = tl.load(X + rotated, mask, other=0)
    r = tl.where(col < D // 2, -r, r)
    # Packed FP32 lowering can contract despite enable_fp_fusion=False.
    # Keep both products separately rounded before the addition.
    out = mul_rn_f32(x, c) + mul_rn_f32(r, s)
    tl.store(Out + offsets, out, mask)


def can_use_fused_rope_rotate_half_fp32_rows(x, cos, sin):
    """Contiguous CUDA FP32 ``x`` ``(B, S, H, D)`` and cos/sin ``(B, S, D)``."""
    return (
        x.is_cuda
        and torch.version.hip is None
        and x.dtype is torch.float32
        and x.ndim == 4
        and all(dim > 0 for dim in x.shape)
        and x.shape[-1] % 2 == 0
        # 32-bit element offsets inside the kernel
        and x.numel() < 2**31
        and x.is_contiguous()
        and cos.dtype is torch.float32
        and sin.dtype is torch.float32
        and cos.shape == sin.shape == (x.shape[0], x.shape[1], x.shape[-1])
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.device == sin.device == x.device
        and not (
            torch.is_grad_enabled() and any(t.requires_grad for t in (x, cos, sin))
        )
    )


def fused_rope_rotate_half_fp32_rows(x, cos, sin):
    """Return a fresh tensor; never mutates ``x``, ``cos`` or ``sin``."""
    if not can_use_fused_rope_rotate_half_fp32_rows(x, cos, sin):
        raise ValueError(
            "Expected contiguous CUDA FP32 x [B, S, H, D] and cos/sin [B, S, D]"
        )
    return _launch_rope_fp32_rows(x, cos, sin)


# Grad mode is not part of a launch signature. Validate it before replay.
@replay_launches
def _launch_rope_fp32_rows(x, cos, sin):
    out = torch.empty_like(x)
    n = x.numel()
    heads = x.shape[2]
    with torch.cuda.device(x.device):
        _rope_rotate_half_fp32_rows_kernel[(triton.cdiv(n, 1024),)](
            out,
            x,
            cos,
            sin,
            n,
            heads,
            x.shape[-1],
            BLOCK=1024,
            enable_fp_fusion=False,
        )
    return out

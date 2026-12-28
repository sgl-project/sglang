# SPDX-License-Identifier: Apache-2.0
"""Paired split-half RoPE with FP32 products and sum, then one output cast.

Unlike the BF16-rounded RoPE kernel, this matches Cosmos/Anima eager math.
Cos/sin have shape (S, D) and are shared by every batch and attention head.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


# N and S change with the resolution, so they stay out of the constexprs. N is a
# multiple of 128 and keeps Triton's divisibility hint.
@triton.jit(do_not_specialize=["S"])
def _rope_rotate_half_fp32_kernel(
    Q,
    K,
    Cos,
    Sin,
    OutQ,
    OutK,
    N,
    S,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    col = offsets % D
    rotated = offsets + tl.where(col < D // 2, D // 2, -D // 2)
    freq = ((offsets // (H * D)) % S) * D + col
    c = tl.load(Cos + freq, mask, other=0)
    s = tl.load(Sin + freq, mask, other=0)
    if tl.program_id(1) == 0:
        x = tl.load(Q + offsets, mask, other=0).to(tl.float32)
        r = tl.load(Q + rotated, mask, other=0).to(tl.float32)
    else:
        x = tl.load(K + offsets, mask, other=0).to(tl.float32)
        r = tl.load(K + rotated, mask, other=0).to(tl.float32)
    r = tl.where(col < D // 2, -r, r)
    # Packed FP32 lowering can contract despite enable_fp_fusion=False.
    # Keep both products separately rounded before the addition.
    out = mul_rn_f32(x, c) + mul_rn_f32(r, s)
    if tl.program_id(1) == 0:
        tl.store(OutQ + offsets, out, mask)
    else:
        tl.store(OutK + offsets, out, mask)


def can_use_fused_rope_rotate_half_fp32(q, k, cos, sin):
    """Conservative inference-only contract; unsupported inputs stay eager."""
    return (
        q.is_cuda
        and torch.version.hip is None
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.ndim == 4
        and all(n > 0 for n in q.shape)
        and q.shape[-1] == 128
        and k.shape == q.shape
        and k.dtype == q.dtype
        and cos.shape == sin.shape == (q.shape[1], q.shape[-1])
        and cos.dtype == sin.dtype == torch.float32
        and all(t.device == q.device and t.is_contiguous() for t in (q, k, cos, sin))
        and not (
            torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, cos, sin))
        )
    )


def fused_rope_rotate_half_fp32(q, k, cos, sin):
    """Return fresh Q/K tensors; never mutate inputs or allocate FP32 activations."""
    if not can_use_fused_rope_rotate_half_fp32(q, k, cos, sin):
        raise ValueError(
            "Expected contiguous CUDA FP16/BF16 Q/K [B,S,H,128] and FP32 cos/sin [S,128]"
        )
    return _launch_rope(q, k, cos, sin)


# Grad mode is not part of a launch signature. Validate it before replay.
@replay_launches
def _launch_rope(q, k, cos, sin):
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    _, seq, heads, dim = q.shape
    with torch.cuda.device(q.device):
        _rope_rotate_half_fp32_kernel[(triton.cdiv(q.numel(), 1024), 2)](
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
            q.numel(),
            seq,
            heads,
            dim,
            BLOCK=1024,
            enable_fp_fusion=False,
        )
    return out_q, out_k


@triton.jit(do_not_specialize=["ROWS", "S"])
def _rmsnorm_rope_rotate_half_fp32_kernel(
    Q,
    K,
    WQ,
    WK,
    Cos,
    Sin,
    OQ,
    OK,
    ROWS,
    S,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, 128)
    offset = row[:, None] * 128 + col[None, :]
    valid = row[:, None] < ROWS
    if tl.program_id(1) == 0:
        src, weight, dst = Q, WQ, OQ
    else:
        src, weight, dst = K, WK, OK
    x = tl.load(src + offset, valid, 0).to(tl.float32)
    w = tl.load(weight + col)
    # Match the reduction and row blocking in _rms_norm_tiled_onepass.
    mean_square = tl.sum(x * x, axis=1, keep_dims=True) / 128
    rstd = tl.math.rsqrt(mean_square + EPS)
    # RMSNorm writes BF16 before the two separately rounded FP32 RoPE products.
    norm = (x * rstd * w[None, :]).to(tl.bfloat16).to(tl.float32)
    other = tl.gather(norm, tl.broadcast_to((col ^ 64)[None, :], (BLOCK, 128)), axis=1)
    other = tl.where(col[None, :] < 64, -other, other)
    freq = (row // H % S)[:, None] * 128 + col[None, :]
    c = tl.load(Cos + freq, valid, 0)
    s = tl.load(Sin + freq, valid, 0)
    out = mul_rn_f32(norm, c) + mul_rn_f32(other, s)
    tl.store(dst + offset, out, valid)


def prepare_rmsnorm_rope_rotate_half_fp32(q, k, wq, wk, cos, sin, eps):
    """Return a checked launch for the bit-exact gate, or None for eager."""
    if (
        torch.is_grad_enabled()
        or q.dtype != torch.bfloat16
        or q.numel() >= 2**31
        or not can_use_fused_rope_rotate_half_fp32(q, k, cos, sin)
        or any(
            w.shape != (128,)
            or w.dtype != q.dtype
            or w.device != q.device
            or not w.is_contiguous()
            for w in (wq, wk)
        )
    ):
        return None

    return lambda: _launch_rmsnorm_rope(q, k, wq, wk, cos, sin, eps)


# Keep the plan across prepare calls, with fresh tensors supplied on every launch.
@replay_launches
def _launch_rmsnorm_rope(q, k, wq, wk, cos, sin, eps):
    _, seq, heads, dim = q.shape
    rows = q.numel() // dim
    block = min(16, triton.next_power_of_2(max(1, rows // 512)))
    out_q, out_k = torch.empty_like(q), torch.empty_like(k)
    with torch.cuda.device(q.device):
        _rmsnorm_rope_rotate_half_fp32_kernel[(triton.cdiv(rows, block), 2)](
            q, k, wq, wk, cos, sin, out_q, out_k, rows, seq, heads, eps, block
        )
    return out_q, out_k

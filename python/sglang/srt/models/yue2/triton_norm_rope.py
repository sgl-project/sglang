# SPDX-License-Identifier: Apache-2.0
"""Fused Q/K RMSNorm + interleaved RoPE for YuE2 NAR.

The kernel operates in place on a packed QKV tensor laid out as

    [tokens, (num_q_heads + 2 * num_kv_heads) * head_dim]

so the QKV projection can stay a single GEMM and V needs no extra pass.
It is intentionally a small, exact sub-kernel: it changes neither the visible
K/V set nor the ODE math.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only or Triton missing
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _qk_norm_rope_token_kernel(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        stride,
        num_q_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        half: tl.constexpr = head_dim // 2
        idx = tl.arange(0, half)
        c = tl.load(cos + row * half + idx).to(tl.float32)
        s = tl.load(sin + row * half + idx).to(tl.float32)

        for head in tl.static_range(0, num_q_heads):
            row_off = row * stride + head * head_dim
            x1 = tl.load(qkv + row_off + idx).to(tl.float32)
            x2 = tl.load(qkv + row_off + half + idx).to(tl.float32)
            mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) / head_dim
            rstd = tl.rsqrt(mean_sq + eps)
            y1 = x1 * rstd * tl.load(q_weight + idx).to(tl.float32)
            y2 = x2 * rstd * tl.load(q_weight + half + idx).to(tl.float32)
            tl.store(qkv + row_off + idx, y1 * c - y2 * s)
            tl.store(qkv + row_off + half + idx, y2 * c + y1 * s)

        for head in tl.static_range(0, num_kv_heads):
            row_off = row * stride + (num_q_heads + head) * head_dim
            x1 = tl.load(qkv + row_off + idx).to(tl.float32)
            x2 = tl.load(qkv + row_off + half + idx).to(tl.float32)
            mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) / head_dim
            rstd = tl.rsqrt(mean_sq + eps)
            y1 = x1 * rstd * tl.load(k_weight + idx).to(tl.float32)
            y2 = x2 * rstd * tl.load(k_weight + half + idx).to(tl.float32)
            tl.store(qkv + row_off + idx, y1 * c - y2 * s)
            tl.store(qkv + row_off + half + idx, y2 * c + y1 * s)

    @triton.jit
    def _qk_norm_rope_kernel(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        stride,
        num_q_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        eps: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = tl.program_id(1)
        half: tl.constexpr = head_dim // 2
        idx = tl.arange(0, half)

        if head < num_q_heads:
            base = head * head_dim
            weight = q_weight
        else:
            base = num_q_heads * head_dim + (head - num_q_heads) * head_dim
            weight = k_weight

        row_off = row * stride + base
        x1 = tl.load(qkv + row_off + idx).to(tl.float32)
        x2 = tl.load(qkv + row_off + half + idx).to(tl.float32)
        mean_sq = tl.sum(x1 * x1 + x2 * x2, axis=0) / head_dim
        rstd = tl.rsqrt(mean_sq + eps)
        w1 = tl.load(weight + idx).to(tl.float32)
        w2 = tl.load(weight + half + idx).to(tl.float32)
        y1 = x1 * rstd * w1
        y2 = x2 * rstd * w2

        c = tl.load(cos + row * half + idx).to(tl.float32)
        s = tl.load(sin + row * half + idx).to(tl.float32)
        out1 = y1 * c - y2 * s
        out2 = y2 * c + y1 * s
        tl.store(qkv + row_off + idx, out1)
        tl.store(qkv + row_off + half + idx, out2)


def available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


def fused_qk_norm_rope_(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> torch.Tensor:
    """Apply Q/K RMSNorm + RoPE in place on a packed QKV tensor.

    ``qkv`` is ``[tokens, (nq + 2*nkv) * head_dim]``; ``cos``/``sin`` are
    ``[tokens, head_dim // 2]``.  The V region is left untouched.
    """
    if not available():
        raise RuntimeError("Triton is unavailable")
    if not qkv.is_contiguous():
        raise ValueError("qkv must be contiguous")
    if qkv.ndim != 2 or qkv.shape[1] != (num_q_heads + 2 * num_kv_heads) * head_dim:
        raise ValueError("qkv has the wrong packed shape")
    rows = qkv.shape[0]
    grid = (rows,)
    _qk_norm_rope_token_kernel[grid](
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        qkv.stride(0),
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        eps=float(eps),
        num_warps=4,
    )
    return qkv

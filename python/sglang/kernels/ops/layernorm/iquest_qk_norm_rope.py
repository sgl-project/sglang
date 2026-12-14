"""Fused per-head FP32 RMSNorm and partial NeoX RoPE Triton kernel for IQuest-Q1.

Reads packed ``[T, (num_q_heads + 2 * num_kv_heads) * head_dim]`` QKV directly,
applies per-head FP32-variance RMSNorm and partial (or full) NeoX rotary
embedding to Q and K in a single pass, and writes contiguous ``q`` and ``k``.
"""

from typing import Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _norm_rope_head(
    qkv,
    weight,
    cos_sin,
    positions,
    rows,
    row_mask,
    base,
    eps,
    stride_qkv,
    stride_cos,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
):
    dims = tl.arange(0, HEAD_DIM)
    x = tl.load(
        qkv + rows[:, None] * stride_qkv + base + dims[None, :],
        row_mask[:, None],
        0.0,
    ).to(tl.float32)
    w = tl.load(weight + dims).to(tl.float32)
    inv_rms = libdevice.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + eps)

    # NeoX RoPE on the leading ROPE_DIM entries:
    #   x1' = x1 * cos - x2 * sin,  x2' = x2 * cos + x1 * sin.
    # Unrotated tail entries (dims >= ROPE_DIM) use cos=1, sin=0.
    half = ROPE_DIM // 2
    in_rope = dims < ROPE_DIM
    in_first = dims < half
    partner_dim = tl.where(in_first, dims + half, dims - half)
    rope_mask = row_mask[:, None] & in_rope[None, :]
    partner = tl.load(
        qkv + rows[:, None] * stride_qkv + base + partner_dim[None, :],
        rope_mask,
        0.0,
    ).to(tl.float32)
    partner_weight = tl.load(weight + partner_dim, in_rope, 0.0).to(tl.float32)
    pos = tl.load(positions + rows, row_mask, 0).to(tl.int64)
    table = cos_sin + pos[:, None] * stride_cos + (dims % half)[None, :]
    cos = tl.load(table, rope_mask, 1.0).to(tl.float32)
    sin = tl.load(table + half, rope_mask, 0.0).to(tl.float32)
    sin = tl.where(in_first[None, :], -sin, sin)

    y = (x * inv_rms[:, None]) * w[None, :]
    z = (partner * inv_rms[:, None]) * partner_weight[None, :]
    return y * cos + z * sin


@triton.jit(do_not_specialize=["num_rows", "stride_qkv", "stride_cos"])
def _qk_norm_rope_kernel(
    qkv,
    q_weight,
    k_weight,
    positions,
    cos_sin,
    out_q,
    out_k,
    num_rows,
    eps,
    stride_qkv,
    stride_cos,
    BLOCK_R: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    NUM_Q: tl.constexpr,
    NUM_KV: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    head = tl.program_id(1)
    row_mask = rows < num_rows
    dims = tl.arange(0, HEAD_DIM)
    if head < NUM_Q:
        y = _norm_rope_head(
            qkv,
            q_weight,
            cos_sin,
            positions,
            rows,
            row_mask,
            head * HEAD_DIM,
            eps,
            stride_qkv,
            stride_cos,
            HEAD_DIM,
            ROPE_DIM,
        )
        out_dims = head * HEAD_DIM + dims
        tl.store(
            out_q + rows[:, None] * (NUM_Q * HEAD_DIM) + out_dims[None, :],
            y,
            row_mask[:, None],
        )
    else:
        kv_head = head - NUM_Q
        y = _norm_rope_head(
            qkv,
            k_weight,
            cos_sin,
            positions,
            rows,
            row_mask,
            (NUM_Q + kv_head) * HEAD_DIM,
            eps,
            stride_qkv,
            stride_cos,
            HEAD_DIM,
            ROPE_DIM,
        )
        out_dims = kv_head * HEAD_DIM + dims
        tl.store(
            out_k + rows[:, None] * (NUM_KV * HEAD_DIM) + out_dims[None, :],
            y,
            row_mask[:, None],
        )


def can_use_fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
) -> bool:
    """Return whether ``fused_qk_norm_rope`` supports the given tensors and geometry."""
    return (
        qkv.is_cuda
        and qkv.ndim == 2
        and qkv.stride(1) == 1
        and qkv.dtype in _SUPPORTED_DTYPES
        and qkv.shape[1] >= (num_q_heads + num_kv_heads) * head_dim
        and q_weight.device == qkv.device
        and k_weight.device == qkv.device
        and q_weight.shape == (head_dim,)
        and k_weight.shape == (head_dim,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and q_weight.dtype in _SUPPORTED_DTYPES
        and k_weight.dtype in _SUPPORTED_DTYPES
        and positions.device == qkv.device
        and positions.ndim == 1
        and positions.is_contiguous()
        and positions.shape[0] == qkv.shape[0]
        and cos_sin_cache.device == qkv.device
        and cos_sin_cache.ndim == 2
        and cos_sin_cache.is_contiguous()
        and cos_sin_cache.shape[1] == rope_dim
        and head_dim > 0
        and (head_dim & (head_dim - 1)) == 0
        and 0 < rope_dim <= head_dim
        and rope_dim % 2 == 0
    )


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse per-head Q/K RMSNorm and partial NeoX RoPE directly from packed QKV."""
    assert can_use_fused_qk_norm_rope(
        qkv,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        num_q_heads,
        num_kv_heads,
        head_dim,
        rope_dim,
    )
    num_rows = qkv.shape[0]
    out_q = torch.empty(
        (num_rows, num_q_heads * head_dim), dtype=qkv.dtype, device=qkv.device
    )
    out_k = torch.empty(
        (num_rows, num_kv_heads * head_dim), dtype=qkv.dtype, device=qkv.device
    )
    if num_rows == 0:
        return out_q, out_k

    block_r = triton.next_power_of_2(min(16, max(4, num_rows)))
    _qk_norm_rope_kernel[(triton.cdiv(num_rows, block_r), num_q_heads + num_kv_heads)](
        qkv,
        q_weight,
        k_weight,
        positions,
        cos_sin_cache,
        out_q,
        out_k,
        num_rows,
        eps,
        qkv.stride(0),
        cos_sin_cache.stride(0),
        BLOCK_R=block_r,
        HEAD_DIM=head_dim,
        ROPE_DIM=rope_dim,
        NUM_Q=num_q_heads,
        NUM_KV=num_kv_heads,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out_q, out_k

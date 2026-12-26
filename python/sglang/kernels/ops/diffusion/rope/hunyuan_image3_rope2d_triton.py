# SPDX-License-Identifier: Apache-2.0
"""Bit-exact fused 2D split-half RoPE for HunyuanImage-3 attention q/k.

``HunYuanRotary2DEmbedder`` applies the model's 2D RoPE with the eager chain

    q/k [B, L, H, D] bf16 -> fp32 -> rotate_half (chunk / neg / cat)
    -> q * cos + rotate_half(q) * sin -> bf16

which is 14 CUDA kernels (casts, copies, neg, two cats, four muls, two adds)
and materializes full fp32 copies of q and k. One Triton launch does the same
work in fp32, reading the bf16 rows straight from the caller's [tokens, H*D]
views (their row stride may exceed H*D: the attention input is a qkv.split
slice), and reproduces every fp32 rounding boundary bit for bit:

- both products are rounded separately with ``mul.rn.f32`` before the add,
  exactly like the eager mul-then-add kernels (FMA contraction would differ);
- what the eager chain negates before multiplying is negated here too, so the
  first half is ``mul.rn(x1, cos) + mul.rn(-x2, sin)``;
- the final fp32->bf16 store rounds once, like the eager ``.to(bfloat16)``.

``cos``/``sin`` are the model's cached fp32 ``[batch, seq, head_dim]`` tables
and may be strided along the token axis after a prefix-cache slice, so their
batch and token strides are runtime arguments. Sequence length, token count,
strides and head counts are runtime arguments too, so a new resolution or
prompt length never recompiles the kernel; only the model's head_dim and the
tile width are constexpr.
"""

from __future__ import annotations

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from sglang.kernels.numerics import mul_rn_f32
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches

_HEAD_BLOCK = 8
_NUM_WARPS = 4


@triton.jit(
    do_not_specialize=[
        "seq_len",
        "q_row_stride",
        "k_row_stride",
        "cos_b_stride",
        "cos_t_stride",
        "sin_b_stride",
        "sin_t_stride",
        "num_q_heads",
        "num_kv_heads",
        "q_blocks",
    ]
)
def _hunyuan_image3_rope2d_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    out_q_ptr,
    out_k_ptr,
    seq_len,
    q_row_stride,
    k_row_stride,
    cos_b_stride,
    cos_t_stride,
    sin_b_stride,
    sin_t_stride,
    num_q_heads,
    num_kv_heads,
    q_blocks,
    D: tl.constexpr,
    HALF_BLOCK: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    half = D // 2
    cols = tl.arange(0, HALF_BLOCK)
    cmask = cols < half
    b = token // seq_len
    t = token - b * seq_len
    cos_row = b * cos_b_stride + t * cos_t_stride
    sin_row = b * sin_b_stride + t * sin_t_stride
    cos1 = tl.load(cos_ptr + cos_row + cols, mask=cmask, other=0.0)
    cos2 = tl.load(cos_ptr + cos_row + half + cols, mask=cmask, other=0.0)
    sin1 = tl.load(sin_ptr + sin_row + cols, mask=cmask, other=0.0)
    sin2 = tl.load(sin_ptr + sin_row + half + cols, mask=cmask, other=0.0)
    heads = tl.arange(0, HEAD_BLOCK)
    if head_block < q_blocks:
        h = head_block * HEAD_BLOCK + heads
        mask = (h < num_q_heads)[:, None] & cmask[None, :]
        row = token * q_row_stride + h.to(tl.int64) * D
        x1 = tl.load(q_ptr + row[:, None] + cols[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(
            q_ptr + row[:, None] + half + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        out1 = mul_rn_f32(x1, cos1[None, :]) + mul_rn_f32(-x2, sin1[None, :])
        out2 = mul_rn_f32(x2, cos2[None, :]) + mul_rn_f32(x1, sin2[None, :])
        out_row = token * (num_q_heads * D) + h.to(tl.int64) * D
        tl.store(out_q_ptr + out_row[:, None] + cols[None, :], out1, mask=mask)
        tl.store(out_q_ptr + out_row[:, None] + half + cols[None, :], out2, mask=mask)
    else:
        h = (head_block - q_blocks) * HEAD_BLOCK + heads
        mask = (h < num_kv_heads)[:, None] & cmask[None, :]
        row = token * k_row_stride + h.to(tl.int64) * D
        x1 = tl.load(k_ptr + row[:, None] + cols[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        x2 = tl.load(
            k_ptr + row[:, None] + half + cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        out1 = mul_rn_f32(x1, cos1[None, :]) + mul_rn_f32(-x2, sin1[None, :])
        out2 = mul_rn_f32(x2, cos2[None, :]) + mul_rn_f32(x1, sin2[None, :])
        out_row = token * (num_kv_heads * D) + h.to(tl.int64) * D
        tl.store(out_k_ptr + out_row[:, None] + cols[None, :], out1, mask=mask)
        tl.store(out_k_ptr + out_row[:, None] + half + cols[None, :], out2, mask=mask)


def can_use_fused_hunyuan_image3_rope2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Conservative inference-only contract; unsupported inputs stay eager."""
    if not (
        q.is_cuda
        and torch.version.hip is None
        and q.ndim == 2
        and k.ndim == 2
        and q.dtype is torch.bfloat16
        and k.dtype is torch.bfloat16
        and cos.dtype is torch.float32
        and sin.dtype is torch.float32
        and cos.ndim == 3
        and cos.shape == sin.shape
        and q.device == k.device == cos.device == sin.device
    ):
        return False
    tokens = q.shape[0]
    if not (
        tokens > 0
        and k.shape[0] == tokens
        and num_q_heads > 0
        and num_kv_heads > 0
        and head_dim > 0
        and head_dim % 2 == 0
        and q.shape[1] == num_q_heads * head_dim
        and k.shape[1] == num_kv_heads * head_dim
        and cos.shape[0] * cos.shape[1] == tokens
        and cos.shape[2] == head_dim
        and q.stride(1) == 1
        and k.stride(1) == 1
        and cos.stride(2) == 1
        and sin.stride(2) == 1
    ):
        return False
    # Keep every element count inside 32-bit shape arithmetic; the kernel
    # itself computes all element offsets in int64.
    if q.numel() + k.numel() >= 2**31:
        return False
    return not (
        torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, cos, sin))
    )


def fused_hunyuan_image3_rope2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply HunyuanImage-3's split-half 2D RoPE to [tokens, H*D] bf16 q/k.

    Returns fresh contiguous [tokens, H*D] bf16 tensors; never mutates the
    inputs or allocates fp32 activations.
    """
    if not can_use_fused_hunyuan_image3_rope2d(
        q, k, cos, sin, num_q_heads, num_kv_heads, head_dim
    ):
        raise ValueError(
            "Expected bf16 CUDA q/k [tokens, H*D] with unit last stride and "
            "fp32 cos/sin [batch, seq, D] with unit last stride"
        )
    return _launch_hunyuan_image3_rope2d(q, k, cos, sin, num_q_heads, num_kv_heads)


# Grad mode is not part of a launch signature. Validate it before replay.
@replay_launches
def _launch_hunyuan_image3_rope2d(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = q.shape[0]
    head_dim = cos.shape[2]
    out_q = torch.empty(
        (tokens, num_q_heads * head_dim), dtype=q.dtype, device=q.device
    )
    out_k = torch.empty(
        (tokens, num_kv_heads * head_dim), dtype=k.dtype, device=k.device
    )
    q_blocks = triton.cdiv(num_q_heads, _HEAD_BLOCK)
    k_blocks = triton.cdiv(num_kv_heads, _HEAD_BLOCK)
    with torch.cuda.device(q.device):
        _hunyuan_image3_rope2d_kernel[(tokens, q_blocks + k_blocks)](
            q,
            k,
            cos,
            sin,
            out_q,
            out_k,
            cos.shape[1],
            q.stride(0),
            k.stride(0),
            cos.stride(0),
            cos.stride(1),
            sin.stride(0),
            sin.stride(1),
            num_q_heads,
            num_kv_heads,
            q_blocks,
            D=head_dim,
            HALF_BLOCK=triton.next_power_of_2(head_dim // 2),
            HEAD_BLOCK=_HEAD_BLOCK,
            num_warps=_NUM_WARPS,
        )
    return out_q, out_k

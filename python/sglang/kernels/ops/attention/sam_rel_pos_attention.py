# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from
# https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/model_executor/models/deepencoder.py#L32-L193
# Changes: log2(e) is a tl.constexpr, the bias is scaled in fp32, the batch and
# head offsets are int64, the token count, head count and key width are runtime
# arguments, tl.exp2 replaces tl.math.exp2, and the launcher squeezes rel_h and
# rel_w itself and returns a token-major output.
"""Fused SAM global attention with the decomposed relative-position bias."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once

LOG2E = tl.constexpr(1.4426950408889634)
_BLOCK = 64
_HEAD_DIM = 64


@triton.jit
def sam_rel_pos_attention_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    rel_h_ptr,
    rel_w_ptr,
    out_ptr,
    scale,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_vd,
    stride_rhb,
    stride_rhh,
    stride_rhm,
    stride_rhk,
    stride_rwb,
    stride_rwh,
    stride_rwm,
    stride_rwk,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    num_tokens,
    num_heads,
    key_width,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    query_block = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch = (batch_head // num_heads).to(tl.int64)
    head = (batch_head % num_heads).to(tl.int64)
    q_ptr += batch * stride_qb + head * stride_qh
    k_ptr += batch * stride_kb + head * stride_kh
    v_ptr += batch * stride_vb + head * stride_vh
    rel_h_ptr += batch * stride_rhb + head * stride_rhh
    rel_w_ptr += batch * stride_rwb + head * stride_rwh
    out_ptr += batch * stride_ob + head * stride_oh

    offs_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < num_tokens

    q_offsets = offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptr + q_offsets, mask=mask_m[:, None], other=0.0)

    row_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    row_sum = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
    qk_scale = scale * LOG2E

    for start_n in range(0, num_tokens, BLOCK_N):
        key_indices = start_n + offs_n
        mask_n = key_indices < num_tokens
        k_offsets = key_indices[None, :] * stride_kn + offs_d[:, None] * stride_kd
        k = tl.load(k_ptr + k_offsets, mask=mask_n[None, :], other=0.0)
        scores = tl.dot(q, k) * qk_scale

        key_h = key_indices // key_width
        key_w = key_indices % key_width
        rel_h_offsets = offs_m[:, None] * stride_rhm + key_h[None, :] * stride_rhk
        rel_w_offsets = offs_m[:, None] * stride_rwm + key_w[None, :] * stride_rwk
        score_mask = mask_m[:, None] & mask_n[None, :]
        rel_h = tl.load(rel_h_ptr + rel_h_offsets, mask=score_mask, other=0.0)
        rel_w = tl.load(rel_w_ptr + rel_w_offsets, mask=score_mask, other=0.0)
        # Sum in the input dtype like the materialized bias, then scale in fp32.
        scores += (rel_h + rel_w).to(tl.float32) * LOG2E
        scores = tl.where(score_mask, scores, -float("inf"))

        next_max = tl.maximum(row_max, tl.max(scores, axis=1))
        probabilities = tl.exp2(scores - next_max[:, None])
        alpha = tl.exp2(row_max - next_max)
        next_sum = row_sum * alpha + tl.sum(probabilities, axis=1)
        accumulator *= alpha[:, None]

        v_offsets = key_indices[:, None] * stride_vn + offs_d[None, :] * stride_vd
        value = tl.load(v_ptr + v_offsets, mask=mask_n[:, None], other=0.0)
        accumulator = tl.dot(probabilities.to(value.dtype), value, accumulator)
        row_max = next_max
        row_sum = next_sum

    output = accumulator / row_sum[:, None]
    out_offsets = offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(out_ptr + out_offsets, output, mask=mask_m[:, None])


@cache_once
def _platform_supported() -> bool:
    from sglang.kernels.selector import select_kernel
    from sglang.kernels.spec import PlatformInfo

    spec = select_kernel("attention.sam_rel_pos_attention")
    return spec.is_available(PlatformInfo.detect())


def can_use_sam_rel_pos_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
) -> bool:
    """Whether ``sam_rel_pos_attention`` accepts these inputs; otherwise use SDPA."""
    if not (_platform_supported() and q.is_cuda):
        return False
    tensors = (q, k, v, rel_h, rel_w)
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in tensors):
        return False
    if q.dim() != 4 or rel_h.dim() != 5 or rel_w.dim() != 5:
        return False
    batch, heads, tokens, head_dim = q.shape
    key_height, key_width = rel_h.shape[3], rel_w.shape[4]
    token_strides = [heads * head_dim] + [t.stride(2) for t in tensors]
    return (
        head_dim == _HEAD_DIM
        and k.shape == q.shape
        and v.shape == q.shape
        and rel_h.shape == (batch, heads, tokens, key_height, 1)
        and rel_w.shape == (batch, heads, tokens, 1, key_width)
        and key_height * key_width == tokens
        # Grid dimension 1 and the int32 offsets within one (batch, head).
        and batch * heads < 2**16
        and tokens * max(token_strides) < 2**31
    )


def sam_rel_pos_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """SDPA over ``[B, H, T, 64]`` inputs with the bias ``rel_h + rel_w``.

    ``rel_h`` is ``[B, H, T, KH, 1]`` and ``rel_w`` ``[B, H, T, 1, KW]`` with
    ``KH * KW == T``. The ``[B, H, T, T]`` bias is never materialized. ``scale``
    multiplies ``q @ k^T`` only; the bias is added unscaled. Serves bf16 on CUDA
    SM80+ with head dim 64; callers gate with ``can_use_sam_rel_pos_attention``.
    """
    batch, heads, tokens, head_dim = q.shape
    rel_h = rel_h.squeeze(-1)
    rel_w = rel_w.squeeze(-2)
    # Token-major like the qkv projection, so merging the heads afterwards is a view.
    out = q.new_empty(batch, tokens, heads, head_dim).transpose(1, 2)
    grid = ((tokens + _BLOCK - 1) // _BLOCK, batch * heads)
    sam_rel_pos_attention_kernel[grid](
        q,
        k,
        v,
        rel_h,
        rel_w,
        out,
        scale,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        *rel_h.stride(),
        *rel_w.stride(),
        *out.stride(),
        tokens,
        heads,
        rel_w.shape[-1],
        BLOCK_M=_BLOCK,
        BLOCK_N=_BLOCK,
        BLOCK_D=head_dim,
        num_warps=4,
        num_stages=2,
    )
    return out

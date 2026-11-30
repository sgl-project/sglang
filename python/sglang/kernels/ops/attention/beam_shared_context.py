# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Native Triton shared-context attention for wide beam decoding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def empty_softmax_state(
    beam_mask,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    max_values = tl.where(beam_mask, -float("inf"), 0.0)
    normalizers = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    return max_values, normalizers, accumulator


@triton.jit
def attend_prompt_block(
    scores,  # unscaled q.k, -inf where masked
    v_values,
    max_values,  # running max of the unscaled scores
    normalizers,
    accumulator,  # not yet normalized
    softmax_scale_log2,
):
    new_max = tl.maximum(max_values, tl.max(scores, axis=1))
    previous_scale = tl.exp2((max_values - new_max) * softmax_scale_log2)
    probabilities = tl.exp2((scores - new_max[:, None]) * softmax_scale_log2)
    normalizers = normalizers * previous_scale + tl.sum(probabilities, axis=1)
    accumulator = accumulator * previous_scale[:, None] + tl.dot(
        probabilities.to(v_values.dtype),
        v_values,
    )
    return new_max, normalizers, accumulator


@triton.jit
def attend_beam_token(
    scores,  # unscaled q.k with each beam's own token, -inf if masked
    v_values,
    max_values,  # running max of the unscaled scores
    normalizers,
    accumulator,  # not yet normalized
    softmax_scale_log2,
):
    new_max = tl.maximum(max_values, scores)
    previous_scale = tl.exp2((max_values - new_max) * softmax_scale_log2)
    current_scale = tl.exp2((scores - new_max) * softmax_scale_log2)
    normalizers = normalizers * previous_scale + current_scale
    accumulator = (
        accumulator * previous_scale[:, None]
        + v_values.to(tl.float32) * current_scale[:, None]
    )
    return new_max, normalizers, accumulator


@triton.jit
def _shared_context_attention_kernel(
    q,  # [rows, q_heads, HEAD_DIM]; only the rows in row_indices are read
    k_buffer,  # [kv_slots, kv_heads, HEAD_DIM], the layer's K cache
    v_buffer,  # [kv_slots, kv_heads, VALUE_DIM], the layer's V cache
    row_indices,  # [groups, BEAM_WIDTH] int32, each beam's row of q and output
    context_slots,  # [>= total prompt tokens] int32 KV slots, groups back to back
    context_cu_seqlens,  # [groups + 1] int32, each group's start in context_slots
    decode_slots,  # [groups, decode capacity * BEAM_WIDTH] int32 KV slots, step-major
    decode_lens,  # [groups] int32, decode steps each beam attends to
    output,  # [rows, q_heads, VALUE_DIM]; only the rows in row_indices are written
    softmax_scale,
    stride_q_row,
    stride_q_head,
    stride_q_dim,
    stride_row_group,
    stride_row_beam,
    stride_k_slot,
    stride_k_head,
    stride_k_dim,
    stride_v_slot,
    stride_v_head,
    stride_v_dim,
    stride_decode_group,
    stride_decode_token,
    stride_out_row,
    stride_out_head,
    stride_out_dim,
    BEAM_WIDTH: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_V: tl.constexpr,
    WIDE_KV_OFFSETS: tl.constexpr,  # K/V offsets past 2^31: slot * stride needs 64 bits
):
    group = tl.program_id(0)
    q_head = tl.program_id(1)
    beam_block = tl.program_id(2)
    kv_head = q_head // Q_PER_KV

    beam_offsets = beam_block * BLOCK_M + tl.arange(0, BLOCK_M)
    context_offsets = tl.arange(0, BLOCK_N)
    dim_offsets = tl.arange(0, BLOCK_D)
    value_offsets = tl.arange(0, BLOCK_V)
    beam_mask = beam_offsets < BEAM_WIDTH
    dim_mask = dim_offsets < HEAD_DIM
    value_mask = value_offsets < VALUE_DIM

    rows = tl.load(
        row_indices + group * stride_row_group + beam_offsets * stride_row_beam,
        mask=beam_mask,
        other=0,
    )
    q_offsets = (
        rows[:, None] * stride_q_row
        + q_head * stride_q_head
        + dim_offsets[None, :] * stride_q_dim
    )
    q_values = tl.load(
        q + q_offsets,
        mask=beam_mask[:, None] & dim_mask[None, :],
        other=0.0,
    )

    negative_infinity = -float("inf")
    max_values, normalizers, accumulator = empty_softmax_state(
        beam_mask, BLOCK_M, BLOCK_V
    )
    softmax_scale_log2 = softmax_scale * 1.4426950408889634

    context_start = tl.load(context_cu_seqlens + group)
    context_end = tl.load(context_cu_seqlens + group + 1)
    context_length = context_end - context_start

    for block_start in tl.range(0, context_length, BLOCK_N):
        token_offsets = block_start + context_offsets
        token_mask = token_offsets < context_length
        slots = tl.load(
            context_slots + context_start + token_offsets,
            mask=token_mask,
            other=0,
        )
        if WIDE_KV_OFFSETS:
            slots = slots.to(tl.int64)
        k_offsets = (
            slots[:, None] * stride_k_slot
            + kv_head * stride_k_head
            + dim_offsets[None, :] * stride_k_dim
        )
        v_offsets = (
            slots[:, None] * stride_v_slot
            + kv_head * stride_v_head
            + value_offsets[None, :] * stride_v_dim
        )
        k_values = tl.load(
            k_buffer + k_offsets,
            mask=token_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        v_values = tl.load(
            v_buffer + v_offsets,
            mask=token_mask[:, None] & value_mask[None, :],
            other=0.0,
        )

        scores = tl.dot(q_values, tl.trans(k_values))
        scores = tl.where(
            beam_mask[:, None] & token_mask[None, :],
            scores,
            negative_infinity,
        )
        max_values, normalizers, accumulator = attend_prompt_block(
            scores,
            v_values,
            max_values,
            normalizers,
            accumulator,
            softmax_scale_log2,
        )

    decode_length = tl.load(decode_lens + group)
    for step in range(0, decode_length):
        decode_offsets = (
            group * stride_decode_group
            + (step * BEAM_WIDTH + beam_offsets) * stride_decode_token
        )
        slots = tl.load(
            decode_slots + decode_offsets,
            mask=beam_mask,
            other=0,
        )
        if WIDE_KV_OFFSETS:
            slots = slots.to(tl.int64)
        k_offsets = (
            slots[:, None] * stride_k_slot
            + kv_head * stride_k_head
            + dim_offsets[None, :] * stride_k_dim
        )
        v_offsets = (
            slots[:, None] * stride_v_slot
            + kv_head * stride_v_head
            + value_offsets[None, :] * stride_v_dim
        )
        k_values = tl.load(
            k_buffer + k_offsets,
            mask=beam_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        v_values = tl.load(
            v_buffer + v_offsets,
            mask=beam_mask[:, None] & value_mask[None, :],
            other=0.0,
        )
        scores = tl.sum(
            q_values.to(tl.float32) * k_values.to(tl.float32),
            axis=1,
        )
        scores = tl.where(beam_mask, scores, negative_infinity)
        max_values, normalizers, accumulator = attend_beam_token(
            scores,
            v_values,
            max_values,
            normalizers,
            accumulator,
            softmax_scale_log2,
        )

    result = accumulator / normalizers[:, None]
    output_offsets = (
        rows[:, None] * stride_out_row
        + q_head * stride_out_head
        + value_offsets[None, :] * stride_out_dim
    )
    tl.store(
        output + output_offsets,
        result,
        mask=beam_mask[:, None] & value_mask[None, :],
    )


def check_shared_context_inputs(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    row_indices: torch.Tensor,
    context_cu_seqlens: torch.Tensor,
    decode_slots: torch.Tensor,
    decode_lens: torch.Tensor,
    output: torch.Tensor | None,
) -> None:
    if q.ndim != 3:
        raise ValueError(f"Expected Q with 3 dimensions, got {q.shape}")
    if (
        k_buffer.ndim != 3
        or v_buffer.ndim != 3
        or k_buffer.shape[:2] != v_buffer.shape[:2]
        or q.shape[-1] != k_buffer.shape[-1]
    ):
        raise ValueError("Expected matching K/V slots and heads and matching Q/K dims")

    if row_indices.ndim != 2:
        raise ValueError("Row indices must have shape [groups, beam_width]")
    num_groups, beam_width = row_indices.shape
    q_heads = q.shape[1]
    kv_heads = k_buffer.shape[1]
    if q_heads % kv_heads:
        raise ValueError(f"Q heads {q_heads} must be divisible by KV heads {kv_heads}")
    if decode_slots.shape[0] != num_groups:
        raise ValueError("Decode slot groups must match grouped Q")
    if decode_slots.shape[1] % beam_width:
        raise ValueError("Decode slot capacity must be divisible by beam width")
    if decode_lens.shape != (num_groups,):
        raise ValueError("Decode lengths must contain one value per beam group")
    if context_cu_seqlens.shape != (num_groups + 1,):
        raise ValueError("Context offsets must contain one boundary per beam group")
    if output is not None and output.shape != (*q.shape[:2], v_buffer.shape[-1]):
        raise ValueError("Output must match the Q rows and heads and the V dimension")


def max_element_offset(tensor: torch.Tensor) -> int:
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )


def shared_context_attention(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    row_indices: torch.Tensor,
    context_slots: torch.Tensor,
    context_cu_seqlens: torch.Tensor,
    decode_slots: torch.Tensor,
    decode_lens: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    softmax_scale: float,
) -> torch.Tensor:
    """Apply shared prompt and per-beam suffix attention in one Triton kernel."""
    check_shared_context_inputs(
        q,
        k_buffer,
        v_buffer,
        row_indices,
        context_cu_seqlens,
        decode_slots,
        decode_lens,
        output,
    )
    if output is None:
        output = q.new_empty((*q.shape[:2], v_buffer.shape[-1]))
    num_groups, beam_width = row_indices.shape
    _, q_heads, head_dim = q.shape
    value_dim = v_buffer.shape[-1]
    kv_heads = k_buffer.shape[1]

    high_group_count = num_groups >= 6
    wide_head = max(head_dim, value_dim) > 128
    small_tiles = high_group_count or wide_head
    block_m = 64 if small_tiles else 128
    block_n = 64 if small_tiles else 128
    num_warps = 4 if small_tiles else 8
    num_stages = 2 if wide_head else (4 if high_group_count else 3)
    if max(head_dim, value_dim) > 256:
        block_m = block_n = 32
        num_warps = 8
        num_stages = 1

    block_d = triton.next_power_of_2(head_dim)
    grid = (
        num_groups,
        q_heads,
        triton.cdiv(beam_width, block_m),
    )
    _shared_context_attention_kernel[grid](
        q,
        k_buffer,
        v_buffer,
        row_indices,
        context_slots,
        context_cu_seqlens,
        decode_slots,
        decode_lens,
        output,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        row_indices.stride(0),
        row_indices.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        k_buffer.stride(2),
        v_buffer.stride(0),
        v_buffer.stride(1),
        v_buffer.stride(2),
        decode_slots.stride(0),
        decode_slots.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        BEAM_WIDTH=beam_width,
        Q_PER_KV=q_heads // kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        BLOCK_V=triton.next_power_of_2(value_dim),
        # 64-bit address math costs 2-5% of the kernel; pay it only when needed.
        WIDE_KV_OFFSETS=max(map(max_element_offset, (k_buffer, v_buffer))) >= 2**31,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output

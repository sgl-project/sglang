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
def _pack_beam_attention_slots(
    req_pool_indices,
    req_to_token,
    descriptors,
    packed,
    private_slots,
    TABLE_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE: tl.constexpr,
):
    group = tl.program_id(0)
    tile = tl.program_id(1)
    desc = descriptors + group * 5
    leader = tl.load(desc)
    member_start = tl.load(desc + 1)
    prompt_offset = tl.load(desc + 2)
    prompt_len = tl.load(desc + 3)
    depth = tl.load(desc + 4)
    offset = tile * TILE + tl.arange(0, TILE)

    if tile == 0:
        context_offsets = packed + GROUPS * WIDTH
        tl.store(context_offsets + group, prompt_offset)
        tl.store(
            context_offsets + GROUPS, prompt_offset + prompt_len, group == GROUPS - 1
        )
        tl.store(context_offsets + GROUPS + 1 + group, depth)
    if tile * TILE < prompt_len:
        row = tl.load(req_pool_indices + leader).to(tl.int64)
        slot = tl.load(
            req_to_token + row * TABLE_STRIDE + offset, offset < prompt_len, other=0
        )
        tl.store(
            packed + GROUPS * WIDTH + 2 * GROUPS + 1 + prompt_offset + offset,
            slot,
            offset < prompt_len,
        )
    if tile * TILE < WIDTH * MAX_DEPTH:
        beam = offset % WIDTH
        rows = tl.where(beam == 0, leader, member_start + beam - 1)
        tl.store(packed + group * WIDTH + offset, rows, offset < WIDTH)
        step = offset // WIDTH
        live = step < depth
        req_row = tl.load(req_pool_indices + rows, live, other=0).to(tl.int64)
        slot = tl.load(
            req_to_token + req_row * TABLE_STRIDE + prompt_len + step, live, other=0
        )
        tl.store(
            private_slots + group * WIDTH * MAX_DEPTH + offset,
            slot,
            offset < WIDTH * MAX_DEPTH,
        )


def pack_beam_attention_slots(
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    descriptors: torch.Tensor,
    *,
    beam_width: int,
    total_prompt_tokens: int,
    max_prompt_len: int,
    max_decode_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make graph-layout metadata from CUDA rows and group descriptors.

    Each int32 descriptor is (leader, first member, prompt offset, prompt
    length, decode length). Offsets partition `total_prompt_tokens`; lengths
    fit the declared maxima. The request table has unit token stride.
    """
    groups = descriptors.size(0)
    assert groups and descriptors.shape == (groups, 5) and descriptors.is_contiguous()
    assert req_to_token.stride(1) == 1 and req_pool_indices.is_contiguous()
    packed = descriptors.new_empty(groups * (beam_width + 2) + 1 + total_prompt_tokens)
    private = descriptors.new_empty((groups, beam_width * max_decode_len))
    _pack_beam_attention_slots[
        (groups, triton.cdiv(max(max_prompt_len, beam_width * max_decode_len), 256))
    ](
        req_pool_indices,
        req_to_token,
        descriptors,
        packed,
        private,
        req_to_token.stride(0),
        beam_width,
        max_decode_len,
        groups,
        256,
    )
    return packed, private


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
def _private_slots(
    decode_slots,
    group,
    step,
    beam_offsets,
    beam_mask,
    stride_decode_group,
    stride_decode_token,
    BEAM_WIDTH: tl.constexpr,
    WIDE_KV_OFFSETS: tl.constexpr,
):
    offsets = (
        group * stride_decode_group
        + (step * BEAM_WIDTH + beam_offsets) * stride_decode_token
    )
    slots = tl.load(decode_slots + offsets, mask=beam_mask, other=0)
    if WIDE_KV_OFFSETS:
        slots = slots.to(tl.int64)
    return slots


@triton.jit
def _sum_paged_softmax(p, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # Eight adjacent columns accumulate within a lane before the warp combines
    # the sixteen lane sums, as in the 128-key paged relative-bias tile.
    for step in tl.static_range(3):
        tile = tl.reshape(p, (BLOCK_M, BLOCK_N >> (step + 1), 2))
        p = tl.sum(tile, 2)
    for step in tl.static_range(4):
        tile = tl.reshape(p, (BLOCK_M, 2, BLOCK_N >> (step + 4)))
        p = tl.sum(tile, 1)
    return tl.reshape(p, (BLOCK_M,))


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
    rel_bias,
    softmax_stat,
    softmax_sum,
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
    stride_rel_row,
    stride_rel_head,
    stride_rel_dist,
    BEAM_WIDTH: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_V: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WINDOW_LEFT: tl.constexpr,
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
    softmax_scale_log2 = (
        1.4426950408889634 if REL_EXTENT else softmax_scale * 1.4426950408889634
    )

    context_start = tl.load(context_cu_seqlens + group)
    context_end = tl.load(context_cu_seqlens + group + 1)
    context_length = context_end - context_start
    decode_length = tl.load(decode_lens + group)
    last_pos = context_length + decode_length - 1
    first_pos = tl.maximum(last_pos - WINDOW_LEFT, 0) if WINDOW_LEFT >= 0 else 0
    start = first_pos
    end = context_length
    if REL_EXTENT:
        bias_row = rel_bias + rows * stride_rel_row + q_head * stride_rel_head
        start = first_pos // BLOCK_N * BLOCK_N
        end = last_pos + 1

    for block_start in tl.range(start, end, BLOCK_N):
        token_offsets = block_start + context_offsets
        token_mask = (token_offsets < context_length) & (token_offsets >= first_pos)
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
        v_mask = token_mask
        if REL_EXTENT:
            v_mask = v_mask & (token_offsets < context_length // 16 * 16)
        v_values = tl.load(
            v_buffer + v_offsets,
            mask=v_mask[:, None] & value_mask[None, :],
            other=0.0,
        )

        scores = tl.dot(q_values, tl.trans(k_values))
        if REL_EXTENT:
            dist = last_pos - token_offsets
            bias = tl.load(
                bias_row[:, None] + dist[None, :] * stride_rel_dist,
                mask=beam_mask[:, None]
                & token_mask[None, :]
                & (dist[None, :] < REL_EXTENT),
                other=0.0,
            )
            scores = scores * softmax_scale + bias.to(tl.float32)
        scores = tl.where(
            beam_mask[:, None] & token_mask[None, :],
            scores,
            negative_infinity,
        )
        if REL_EXTENT:
            # Keep the paged kernel's softmax tile boundaries, including where
            # the last shared keys and the first private keys occupy one tile.
            private_start = tl.maximum(
                tl.maximum(context_length, first_pos), block_start
            )
            private_end = tl.minimum(block_start + BLOCK_N, end)
            for pos in range(private_start, private_end):
                private_k_slots = _private_slots(
                    decode_slots,
                    group,
                    pos - context_length,
                    beam_offsets,
                    beam_mask,
                    stride_decode_group,
                    stride_decode_token,
                    BEAM_WIDTH,
                    WIDE_KV_OFFSETS,
                )
                k = tl.load(
                    k_buffer
                    + private_k_slots[:, None] * stride_k_slot
                    + kv_head * stride_k_head
                    + dim_offsets[None, :] * stride_k_dim,
                    mask=beam_mask[:, None] & dim_mask[None, :],
                    other=0.0,
                )
                private_dist = last_pos - pos
                private_bias = tl.load(
                    bias_row + private_dist * stride_rel_dist,
                    mask=beam_mask & (private_dist < REL_EXTENT),
                    other=0.0,
                )
                matrix = tl.dot(q_values, tl.trans(k))
                lanes = tl.arange(0, BLOCK_M)
                score = tl.sum(tl.where(lanes[:, None] == lanes[None, :], matrix, 0), 1)
                score = score * softmax_scale + private_bias.to(tl.float32)
                scores = tl.where(
                    beam_mask[:, None] & (token_offsets[None, :] == pos),
                    score[:, None],
                    scores,
                )
            new_max = tl.maximum(max_values, tl.max(scores, 1))
            alpha = tl.exp2((max_values - new_max) * softmax_scale_log2)
            p = tl.exp2((scores - new_max[:, None]) * softmax_scale_log2)
            normalizers = normalizers * alpha + _sum_paged_softmax(p, BLOCK_M, BLOCK_N)
            p_low = p.to(v_values.dtype)
            accumulator = tl.dot(p_low, v_values, accumulator * alpha[:, None])
            # Keep each beam's boundary keys in their original 16-wide MMA
            # fragment. Only complete prompt fragments use the shared V tile.
            private_cols = tl.arange(0, BLOCK_M * 16)
            private_beams = private_cols // 16
            beam_cols = beam_block * BLOCK_M + private_beams
            fragment_start = tl.maximum(block_start, context_length // 16 * 16)
            for fragment in range(fragment_start, private_end, 16):
                fragment_pos = fragment + private_cols % 16
                valid = (beam_cols < BEAM_WIDTH) & (fragment_pos >= first_pos)
                frag_prompt = fragment_pos < context_length
                prompt_v_slots = tl.load(
                    context_slots + context_start + fragment_pos,
                    mask=valid & frag_prompt,
                    other=0,
                )
                suffix_v_slots = _private_slots(
                    decode_slots,
                    group,
                    fragment_pos - context_length,
                    beam_cols,
                    valid & ~frag_prompt & (fragment_pos < private_end),
                    stride_decode_group,
                    stride_decode_token,
                    BEAM_WIDTH,
                    WIDE_KV_OFFSETS,
                )
                fragment_slots = tl.where(frag_prompt, prompt_v_slots, suffix_v_slots)
                if WIDE_KV_OFFSETS:
                    fragment_slots = fragment_slots.to(tl.int64)
                fragment_v = tl.load(
                    v_buffer
                    + fragment_slots[:, None] * stride_v_slot
                    + kv_head * stride_v_head
                    + value_offsets[None, :] * stride_v_dim,
                    mask=(valid & (fragment_pos < private_end))[:, None]
                    & value_mask[None, :],
                    other=0.0,
                )
                frag_cols = tl.broadcast_to(
                    (fragment_pos - block_start)[None, :], (BLOCK_M, BLOCK_M * 16)
                )
                probabilities = tl.gather(p_low, frag_cols, axis=1)
                probabilities = tl.where(
                    tl.arange(0, BLOCK_M)[:, None] == private_beams[None, :],
                    probabilities,
                    0.0,
                ).to(p_low.dtype)
                accumulator = tl.dot(probabilities, fragment_v, accumulator)
            max_values = new_max
        else:
            max_values, normalizers, accumulator = attend_prompt_block(
                scores,
                v_values,
                max_values,
                normalizers,
                accumulator,
                softmax_scale_log2,
            )

    for step in range(0 if REL_EXTENT else decode_length):
        private_slot = _private_slots(
            decode_slots,
            group,
            step,
            beam_offsets,
            beam_mask,
            stride_decode_group,
            stride_decode_token,
            BEAM_WIDTH,
            WIDE_KV_OFFSETS,
        )
        k_offsets = (
            private_slot[:, None] * stride_k_slot
            + kv_head * stride_k_head
            + dim_offsets[None, :] * stride_k_dim
        )
        v_offsets = (
            private_slot[:, None] * stride_v_slot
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

    result = accumulator if REL_EXTENT else accumulator / normalizers[:, None]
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
    if REL_EXTENT:
        stat_offset = rows * tl.num_programs(1) + q_head
        tl.store(softmax_stat + stat_offset, max_values, mask=beam_mask)
        tl.store(softmax_sum + stat_offset, normalizers, mask=beam_mask)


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
    rel_bias: torch.Tensor | None = None,
    window_left: int = -1,
    softmax_partials: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Attend to a shared prompt and private suffix; relative bias writes FP32 partials."""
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
    if rel_bias is not None and (
        rel_bias.ndim != 3 or rel_bias.shape[:2] != q.shape[:2] or rel_bias.size(2) == 0
    ):
        raise ValueError("Relative bias must have shape [rows, q_heads, extent]")
    stat = total = None
    if (rel_bias is None) != (softmax_partials is None):
        raise ValueError(
            "Relative bias and softmax partial buffers must be supplied together"
        )
    if window_left >= 0 and rel_bias is None:
        raise ValueError("Windowed shared context requires relative bias")
    if softmax_partials is not None:
        if output.dtype != torch.float32:
            raise ValueError("Softmax partials require FP32 attention output")
        stat, total = softmax_partials
        for stats in softmax_partials:
            if (
                stats.shape != q.shape[:2]
                or stats.dtype != torch.float32
                or not stats.is_contiguous()
            ):
                raise ValueError(
                    "Softmax stats must be contiguous FP32 [rows, q_heads]"
                )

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
    if rel_bias is not None:
        block_m, block_n, num_warps, num_stages = 16, 128, 4, 2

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
        rel_bias,
        stat,
        total,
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
        *(rel_bias.stride() if rel_bias is not None else (0, 0, 0)),
        BEAM_WIDTH=beam_width,
        Q_PER_KV=q_heads // kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        BLOCK_V=triton.next_power_of_2(value_dim),
        REL_EXTENT=0 if rel_bias is None else rel_bias.size(2),
        WINDOW_LEFT=window_left,
        # 64-bit address math costs 2-5% of the kernel; pay it only when needed.
        WIDE_KV_OFFSETS=max(map(max_element_offset, (k_buffer, v_buffer))) >= 2**31,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return output

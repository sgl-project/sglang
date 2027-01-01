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
"""Shared-context beam attention for beam requests of any widths, in one launch.

A tile is up to BEAMS_PER_TILE consecutive beams of one request: beam 0 is the
leader row, beam i the member row `first member row + i - 1`. The host packs one
int32 layout per batch (pack_layout); rows past its real rows are graph padding,
written as zeros.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.beam_shared_context import (
    attend_beam_token,
    attend_prompt_block,
    empty_softmax_state,
)

# Chosen by measurement.
_BLOCK_N = 64
_NUM_STAGES = 3
_NUM_WARPS = 8
# Programs per SM, fixed so that a graph can keep the grid. Chosen by measurement.
_PROGRAMS_PER_SM = 8

# The kernels' BLOCK_M. Chosen by measurement.
BEAMS_PER_TILE = 128
HEADER_FIELDS = 2
TILE_FIELDS = 5
# A work_end past any tile's last work unit.
WHOLE_TILE = 1 << 30


class LayoutParts(NamedTuple):
    # tile_count and row_count are [1] tensors because a CUDA graph keeps the
    # addresses of a launch's inputs, not the numbers in them.
    tile_count: torch.Tensor
    row_count: torch.Tensor
    plan: torch.Tensor  # empty in a layout without a stream-K plan
    tiles: torch.Tensor


def pack_layout(
    *,
    num_rows: int,
    leader_rows: Sequence[int],
    first_member_rows: Sequence[int],
    num_members: Sequence[int],
    prompt_lens: Sequence[int],
    first_beams: Sequence[int],
    plan: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Entry i of each sequence is a field of tile i; `plan` is None for the default kernel."""
    tiles = np.array(
        [leader_rows, first_member_rows, num_members, prompt_lens, first_beams],
        dtype=np.int32,
    ).T
    parts = [np.array([len(leader_rows), num_rows], dtype=np.int32)]
    if plan is not None:
        parts.append(plan.reshape(-1))
    parts.append(tiles.reshape(-1))
    return np.concatenate(parts)


def split_layout(layout: torch.Tensor, plan_len: int) -> LayoutParts:
    """plan_len is 0 for a layout without a plan."""
    tiles_start = HEADER_FIELDS + plan_len
    return LayoutParts(
        tile_count=layout[0:1],
        row_count=layout[1:2],
        plan=layout[HEADER_FIELDS:tiles_start],
        tiles=layout[tiles_start:],
    )


@triton.jit
def read_tile(
    tiles,
    tile_idx,
    beam_offsets,
    TILE_FIELDS: tl.constexpr,
):
    """Returns (rows, beam_mask, leader_row, prompt_len); masked positions point at the leader's row."""
    tile_fields = tiles + TILE_FIELDS * tile_idx
    leader_row = tl.load(tile_fields)
    first_member_row = tl.load(tile_fields + 1)
    num_members = tl.load(tile_fields + 2)
    prompt_len = tl.load(tile_fields + 3)
    first_beam = tl.load(tile_fields + 4)

    beam_indices = first_beam + beam_offsets
    beam_mask = beam_indices <= num_members
    rows = tl.where(beam_indices == 0, leader_row, first_member_row + beam_indices - 1)
    rows = tl.where(beam_mask, rows, leader_row)
    return rows, beam_mask, leader_row, prompt_len


@triton.jit
def _load_q(
    q,
    rows,
    q_head,
    dim_offsets,
    mask,
    stride_q_row,
    stride_q_head,
):
    return tl.load(
        q
        + rows[:, None] * stride_q_row
        + q_head * stride_q_head
        + dim_offsets[None, :],
        mask=mask,
        other=0.0,
    )


@triton.jit
def _load_kv(
    buffer,
    slots,
    kv_head,
    dim_offsets,
    mask,
    stride_slot,
    stride_head,
):
    return tl.load(
        buffer
        + slots[:, None] * stride_slot
        + kv_head * stride_head
        + dim_offsets[None, :],
        mask=mask,
        other=0.0,
    )


@triton.jit
def store_output(
    output,
    rows,
    q_head,
    dim_offsets,
    values,
    mask,
    stride_out_row,
    stride_out_head,
):
    tl.store(
        output
        + rows[:, None] * stride_out_row
        + q_head * stride_out_head
        + dim_offsets[None, :],
        values,
        mask=mask,
    )


@triton.jit
def zero_padding_rows(
    output,
    num_real_rows,
    num_rows,
    program,
    num_programs,
    q_head,
    stride_out_row,
    stride_out_head,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Zero one query head of the padding rows, which no tile writes."""
    row_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)
    first_row = num_real_rows + program * BLOCK_M
    for row_start in range(first_row, num_rows, num_programs * BLOCK_M):
        padding_rows = row_start + row_offsets
        store_output(
            output=output,
            rows=padding_rows,
            q_head=q_head,
            dim_offsets=dim_offsets,
            values=tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32),
            mask=(padding_rows < num_rows)[:, None] & (dim_offsets < HEAD_DIM)[None, :],
            stride_out_row=stride_out_row,
            stride_out_head=stride_out_head,
        )


@triton.jit
def _attend_prompt_blocks(
    q_values,
    k_buffer,
    v_buffer,
    prompt_slots,
    prompt_len,
    first_block,
    end_block,
    kv_head,
    beam_mask,
    max_values,  # softmax state, as attend_prompt_block documents it
    normalizers,
    accumulator,
    softmax_scale_log2,
    stride_k_slot,
    stride_k_head,
    stride_v_slot,
    stride_v_head,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INT64_KV_OFFSETS: tl.constexpr,
):
    """Attend prompt blocks [first_block, end_block); returns the softmax state."""
    token_offsets = tl.arange(0, BLOCK_N)
    dim_offsets = tl.arange(0, BLOCK_D)
    dim_mask = dim_offsets < HEAD_DIM
    negative_infinity = -float("inf")
    first_token = first_block * BLOCK_N
    end_token = tl.minimum(end_block * BLOCK_N, prompt_len)
    # Stepping by tokens, not by a block index: the two forms compile to code of
    # different speed, so re-time both kernels before changing it.
    for block_start in tl.range(first_token, end_token, BLOCK_N):
        token_indices = block_start + token_offsets
        token_mask = token_indices < prompt_len
        slots = tl.load(prompt_slots + token_indices, mask=token_mask, other=0)
        if INT64_KV_OFFSETS:
            slots = slots.to(tl.int64)
        kv_mask = token_mask[:, None] & dim_mask[None, :]
        k_values = _load_kv(
            buffer=k_buffer,
            slots=slots,
            kv_head=kv_head,
            dim_offsets=dim_offsets,
            mask=kv_mask,
            stride_slot=stride_k_slot,
            stride_head=stride_k_head,
        )
        v_values = _load_kv(
            buffer=v_buffer,
            slots=slots,
            kv_head=kv_head,
            dim_offsets=dim_offsets,
            mask=kv_mask,
            stride_slot=stride_v_slot,
            stride_head=stride_v_head,
        )
        scores = tl.dot(q_values, tl.trans(k_values))
        scores = tl.where(
            beam_mask[:, None] & token_mask[None, :], scores, negative_infinity
        )
        max_values, normalizers, accumulator = attend_prompt_block(
            scores=scores,
            v_values=v_values,
            max_values=max_values,
            normalizers=normalizers,
            accumulator=accumulator,
            softmax_scale_log2=softmax_scale_log2,
        )
    return max_values, normalizers, accumulator


@triton.jit
def _attend_decode_steps(
    q_values,
    k_buffer,
    v_buffer,
    decode_slots,
    first_step,
    end_step,
    kv_head,
    beam_mask,
    max_values,
    normalizers,
    accumulator,
    softmax_scale_log2,
    stride_k_slot,
    stride_k_head,
    stride_v_slot,
    stride_v_head,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INT64_KV_OFFSETS: tl.constexpr,
):
    """Attend decode steps [first_step, end_step); returns the softmax state."""
    dim_offsets = tl.arange(0, BLOCK_D)
    kv_mask = beam_mask[:, None] & (dim_offsets < HEAD_DIM)[None, :]
    negative_infinity = -float("inf")
    for step_idx in range(first_step, end_step):
        slots = tl.load(decode_slots + step_idx, mask=beam_mask, other=0)
        if INT64_KV_OFFSETS:
            slots = slots.to(tl.int64)
        k_values = _load_kv(
            buffer=k_buffer,
            slots=slots,
            kv_head=kv_head,
            dim_offsets=dim_offsets,
            mask=kv_mask,
            stride_slot=stride_k_slot,
            stride_head=stride_k_head,
        )
        v_values = _load_kv(
            buffer=v_buffer,
            slots=slots,
            kv_head=kv_head,
            dim_offsets=dim_offsets,
            mask=kv_mask,
            stride_slot=stride_v_slot,
            stride_head=stride_v_head,
        )
        scores = tl.sum(q_values.to(tl.float32) * k_values.to(tl.float32), axis=1)
        scores = tl.where(beam_mask, scores, negative_infinity)
        max_values, normalizers, accumulator = attend_beam_token(
            scores=scores,
            v_values=v_values,
            max_values=max_values,
            normalizers=normalizers,
            accumulator=accumulator,
            softmax_scale_log2=softmax_scale_log2,
        )
    return max_values, normalizers, accumulator


@triton.jit
def attend_tile(
    q,
    k_buffer,
    v_buffer,
    req_to_token,
    req_pool_indices,
    seq_lens,
    tiles,
    tile_idx,
    q_head,
    work_start,
    work_end,
    softmax_scale_log2,
    stride_q_row,
    stride_q_head,
    stride_k_slot,
    stride_k_head,
    stride_v_slot,
    stride_v_head,
    stride_req_to_token,
    Q_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_FIELDS: tl.constexpr,
    INT64_KV_OFFSETS: tl.constexpr,  # False needs every K/V element offset < 2^31
):
    """Attend work units [work_start, work_end) of a tile: its prompt blocks, then its decode steps."""
    kv_head = q_head // Q_PER_KV
    beam_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, BLOCK_D)

    rows, beam_mask, leader_row, prompt_len = read_tile(
        tiles=tiles,
        tile_idx=tile_idx,
        beam_offsets=beam_offsets,
        TILE_FIELDS=TILE_FIELDS,
    )
    q_values = _load_q(
        q=q,
        rows=rows,
        q_head=q_head,
        dim_offsets=dim_offsets,
        mask=beam_mask[:, None] & (dim_offsets < HEAD_DIM)[None, :],
        stride_q_row=stride_q_row,
        stride_q_head=stride_q_head,
    )
    max_values, normalizers, accumulator = empty_softmax_state(
        beam_mask=beam_mask, BLOCK_M=BLOCK_M, BLOCK_D=BLOCK_D
    )

    # The prompt's KV slots are in the leader's pool row.
    num_prompt_blocks = tl.cdiv(prompt_len, BLOCK_N)
    leader_pool_row = tl.load(req_pool_indices + leader_row).to(tl.int64)
    max_values, normalizers, accumulator = _attend_prompt_blocks(
        q_values=q_values,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        prompt_slots=req_to_token + leader_pool_row * stride_req_to_token,
        prompt_len=prompt_len,
        first_block=work_start,
        end_block=tl.minimum(work_end, num_prompt_blocks),
        kv_head=kv_head,
        beam_mask=beam_mask,
        max_values=max_values,
        normalizers=normalizers,
        accumulator=accumulator,
        softmax_scale_log2=softmax_scale_log2,
        stride_k_slot=stride_k_slot,
        stride_k_head=stride_k_head,
        stride_v_slot=stride_v_slot,
        stride_v_head=stride_v_head,
        HEAD_DIM=HEAD_DIM,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
        INT64_KV_OFFSETS=INT64_KV_OFFSETS,
    )

    # A beam's generated tokens follow the prompt in the beam's own pool row.
    decode_len = tl.load(seq_lens + leader_row).to(tl.int32) - prompt_len
    beam_pool_rows = tl.load(req_pool_indices + rows, mask=beam_mask, other=0).to(
        tl.int64
    )
    max_values, normalizers, accumulator = _attend_decode_steps(
        q_values=q_values,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        decode_slots=req_to_token + beam_pool_rows * stride_req_to_token + prompt_len,
        first_step=tl.maximum(work_start - num_prompt_blocks, 0),
        end_step=tl.minimum(work_end - num_prompt_blocks, decode_len),
        kv_head=kv_head,
        beam_mask=beam_mask,
        max_values=max_values,
        normalizers=normalizers,
        accumulator=accumulator,
        softmax_scale_log2=softmax_scale_log2,
        stride_k_slot=stride_k_slot,
        stride_k_head=stride_k_head,
        stride_v_slot=stride_v_slot,
        stride_v_head=stride_v_head,
        HEAD_DIM=HEAD_DIM,
        BLOCK_D=BLOCK_D,
        INT64_KV_OFFSETS=INT64_KV_OFFSETS,
    )
    return rows, beam_mask, max_values, normalizers, accumulator


@triton.jit
def _variable_width_shared_context_kernel(
    q,  # [rows, q_heads, HEAD_DIM]; only the real rows are read
    k_buffer,
    v_buffer,
    req_to_token,
    req_pool_indices,
    seq_lens,  # [rows] int32 or int64; only the leaders' are read
    tile_count,
    row_count,
    tiles,
    output,  # like q; every row is written: attention, or zeros in padding rows
    softmax_scale,
    num_rows,
    stride_q_row,
    stride_q_head,
    stride_k_slot,
    stride_k_head,
    stride_v_slot,
    stride_v_head,
    stride_req_to_token,
    stride_out_row,
    stride_out_head,
    Q_PER_KV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    TILE_FIELDS: tl.constexpr,
    WHOLE_TILE: tl.constexpr,
):
    """Program (p, q_head) attends tiles p, p + programs_per_head, ... for one query head."""
    program = tl.program_id(0)
    q_head = tl.program_id(1)
    programs_per_head = tl.num_programs(0)
    dim_offsets = tl.arange(0, BLOCK_D)
    # exp2 is cheaper than exp.
    softmax_scale_log2 = softmax_scale * 1.4426950408889634

    num_tiles = tl.load(tile_count)
    for tile_idx in range(program, num_tiles, programs_per_head):
        rows, beam_mask, max_values, normalizers, accumulator = attend_tile(
            q=q,
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            req_to_token=req_to_token,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            tiles=tiles,
            tile_idx=tile_idx,
            q_head=q_head,
            work_start=0,
            work_end=WHOLE_TILE,
            softmax_scale_log2=softmax_scale_log2,
            stride_q_row=stride_q_row,
            stride_q_head=stride_q_head,
            stride_k_slot=stride_k_slot,
            stride_k_head=stride_k_head,
            stride_v_slot=stride_v_slot,
            stride_v_head=stride_v_head,
            stride_req_to_token=stride_req_to_token,
            Q_PER_KV=Q_PER_KV,
            HEAD_DIM=HEAD_DIM,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_D=BLOCK_D,
            TILE_FIELDS=TILE_FIELDS,
            # 64-bit offsets for any cache; the stream-K kernel picks per cache.
            INT64_KV_OFFSETS=True,
        )
        store_output(
            output=output,
            rows=rows,
            q_head=q_head,
            dim_offsets=dim_offsets,
            values=accumulator / normalizers[:, None],
            mask=beam_mask[:, None] & (dim_offsets < HEAD_DIM)[None, :],
            stride_out_row=stride_out_row,
            stride_out_head=stride_out_head,
        )

    num_real_rows = tl.load(row_count)
    zero_padding_rows(
        output=output,
        num_real_rows=num_real_rows,
        num_rows=num_rows,
        program=program,
        num_programs=programs_per_head,
        q_head=q_head,
        stride_out_row=stride_out_row,
        stride_out_head=stride_out_head,
        HEAD_DIM=HEAD_DIM,
        BLOCK_M=BLOCK_M,
        BLOCK_D=BLOCK_D,
    )


def _programs_per_head(q_heads: int) -> int:
    """Depends on the device and the model only, so a graph keeps it."""
    return max(1, triton.cdiv(_PROGRAMS_PER_SM * current_arch().num_sms, q_heads))


def check_variable_width_inputs(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    tile_count: torch.Tensor,
    row_count: torch.Tensor,
    tiles: torch.Tensor,
) -> None:
    if q.ndim != 3 or q.stride(2) != 1:
        raise ValueError(
            f"Expected Q [rows, heads, dim] with unit dim stride, got {q.shape}"
        )
    if k_buffer.ndim != 3 or v_buffer.shape != k_buffer.shape:
        raise ValueError("K/V buffers must have matching [slots, heads, dim] shapes")
    if k_buffer.stride(2) != 1 or v_buffer.stride(2) != 1:
        raise ValueError("K/V buffers must have a unit dim stride")
    if q.dtype not in (torch.float16, torch.bfloat16) or not (
        q.dtype == k_buffer.dtype == v_buffer.dtype
    ):
        raise ValueError("Q, K and V must share one of float16 and bfloat16")
    num_rows, q_heads, _ = q.shape
    kv_heads = k_buffer.shape[1]
    if q_heads % kv_heads:
        raise ValueError(f"Q heads {q_heads} must be divisible by KV heads {kv_heads}")
    if req_to_token.dtype != torch.int32 or req_to_token.stride(1) != 1:
        raise ValueError("req_to_token must be int32 with a unit token stride")
    if any(t.dtype != torch.int32 for t in (tile_count, row_count, tiles)):
        raise ValueError("tile_count, row_count and tiles must be int32")
    if tile_count.numel() != 1 or row_count.numel() != 1:
        raise ValueError("tile_count and row_count must hold one number each")
    if req_pool_indices.shape[0] < num_rows or seq_lens.shape[0] < num_rows:
        raise ValueError("req_pool_indices and seq_lens must cover every row of Q")
    if any(
        t.dtype not in (torch.int32, torch.int64) for t in (req_pool_indices, seq_lens)
    ):
        raise ValueError("req_pool_indices and seq_lens must be int32 or int64")


def shared_context_attention_variable_width(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    tile_count: torch.Tensor,
    row_count: torch.Tensor,
    tiles: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """Rows past the layout's real rows of the output are zeros."""
    check_variable_width_inputs(
        q=q,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        tile_count=tile_count,
        row_count=row_count,
        tiles=tiles,
    )
    output = torch.empty_like(q)
    num_rows, q_heads, head_dim = q.shape
    kv_heads = k_buffer.shape[1]

    grid = (_programs_per_head(q_heads), q_heads)
    _variable_width_shared_context_kernel[grid](
        q,
        k_buffer,
        v_buffer,
        req_to_token,
        req_pool_indices,
        seq_lens,
        tile_count,
        row_count,
        tiles,
        output,
        softmax_scale,
        num_rows,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        req_to_token.stride(0),
        output.stride(0),
        output.stride(1),
        Q_PER_KV=q_heads // kv_heads,
        HEAD_DIM=head_dim,
        BLOCK_M=BEAMS_PER_TILE,
        BLOCK_N=_BLOCK_N,
        BLOCK_D=triton.next_power_of_2(head_dim),
        TILE_FIELDS=TILE_FIELDS,
        WHOLE_TILE=WHOLE_TILE,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
    )
    return output

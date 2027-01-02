# Adapted from TokenSpeed (LightSeek Foundation, MIT License):
#   package tokenspeed-kernel-amd 0.1.4.post20261130, file
#   tokenspeed_kernel_amd/ops/gfx950/attention/qsa/sparse_attention.py
#   (built from lightseekorg commit 60509dc6a9b4945090c5b6097d72e03140a5866c).
# Changes: imports upstream Triton instead of the tokenspeed_triton vendor build,
# and maps positions to KV slots in the kernel instead of compacting a slot list.
#
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""QSA sparse decode attention over an FP8 or BF16 KV cache for GFX950.

A workgroup of two or four waves owns one query row, up to 16 query heads of one
KV head's GQA group (the MFMA M dimension) and a share of the row's selected
positions. Each wave attends to its own run of positions, then the waves merge their
softmax states through LDS.
Each 16-token tile needs three dependent reads: positions, KV slots, K/V rows.
They run three, two and one tiles ahead of the compute, so no read waits for
another one. A tile then passes through LDS into the MFMA operand layouts (K as
is, V transposed). Small batches split the positions over workgroups and merge
the partial softmax states in a companion kernel.
"""

from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

# Triton before 3.9 only has the private _reinterpret.
if not hasattr(gl.shared_memory_descriptor, "reinterpret"):
    gl.shared_memory_descriptor.reinterpret = gl.shared_memory_descriptor._reinterpret

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_qsa_sparse_attention_gfx950"]

_LOG2E = 1.4426950408889634
# An unpartitioned card. The plan constants below are fitted to it.
_GFX950_CU_COUNT = 256
# Selected tokens per tile.
_BLOCK_N = 16
_WAVES = 4
# Start and merge of a workgroup, in tiles. Fits the measured best splits.
_WORKGROUP_COST = 2
# Four-wave splits stop at two workgroups per CU.
_RESIDENT_WORKGROUPS = 2 * _GFX950_CU_COUNT
_MAX_SPLITS = 16


def _attention_metadata(grid, kernel, args):
    # Upper bound: every selected position is valid.
    rows = args["q"].shape[0]
    heads = args["q"].shape[1]
    kv_heads = args["k_cache"].shape[1]
    width = args["WIDTH"]
    head_dim = args["HEAD_DIM"]
    value_dim = args["VALUE_DIM"]
    kv_bytes = args["k_cache"].element_size()
    splits = args["num_splits"]
    out_bytes = heads * value_dim * args["partial_out"].element_size() * splits
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * width * (head_dim + value_dim),
        "bytes": rows
        * (
            width * 8
            + kv_heads * width * (head_dim + value_dim) * kv_bytes
            + heads * head_dim * 2
            + out_bytes
        ),
    }


def _merge_metadata(grid, kernel, args):
    rows_heads = grid[0] * grid[1]
    value_dim = args["VALUE_DIM"]
    splits = args["num_splits"]
    partial_bytes = args["partial_out"].element_size()
    return {
        "name": kernel.name,
        "bytes": rows_heads
        * (splits * (value_dim * partial_bytes + 4) + value_dim * 2),
    }


@gluon.jit
def _tile_columns(tile, layout: gl.constexpr, BLOCK_N: gl.constexpr):
    column = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))
    return tile[:, None] * BLOCK_N + column[None, :]


@gluon.jit
def _load_positions(
    row_positions,
    tile,
    layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH: gl.constexpr,
):
    column = _tile_columns(tile, layout, BLOCK_N)
    return cdna4.buffer_load(row_positions, gl.minimum(column, WIDTH - 1))


@gluon.jit
def _load_slots(
    row_slots,
    position,
    spare_position,
    row_length,
    tile,
    last,
    layout: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH: gl.constexpr,
):
    # The slots of one tile, and which of them hold a token to attend to. The
    # other lanes get the spare position's slot, so the K/V gathers need no mask.
    in_split = (tile < last)[:, None] & (_tile_columns(tile, layout, BLOCK_N) < WIDTH)
    valid = in_split & (position >= 0) & (position < row_length)
    return cdna4.buffer_load(
        row_slots, gl.where(valid, position, spare_position)
    ), valid


@gluon.jit
def _tile_rows(k_words, v_words, slots, k_row_words, v_row_words, v_load: gl.constexpr):
    # The K and V cache rows at ``slots``. 64-bit addressing: per-layer caches
    # exceed the 2 GiB reach of buffer loads.
    v_slots = gl.convert_layout(slots, gl.SliceLayout(2, v_load))
    k_rows = k_words + slots.to(gl.int64) * k_row_words
    v_rows = v_words + v_slots.to(gl.int64) * v_row_words
    return k_rows, v_rows


@gluon.jit
def _load_rows(rows, layout: gl.constexpr, DIM_WORDS: gl.constexpr):
    # One head of each cache row as 32-bit words, 16 bytes a lane with
    # consecutive lanes on one row, so every load instruction reads whole
    # cache lines. Words keep FP8 values packed across the loop.
    d = gl.arange(0, DIM_WORDS, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    return gl.load(rows[:, :, None] + d[None, None, :])


@gluon.jit
def _attend_tile(
    q_op,
    s_valid,
    m_i,
    l_i,
    acc,
    scale_log2,
    k_smem,
    v_smem,
    qk_mma: gl.constexpr,
    k_layout: gl.constexpr,
    pv_mma: gl.constexpr,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    WAVES: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    # LDS holds the tile's slot-major K and V rows. K is read in the MFMA
    # B-operand layout (head_dim contiguous per lane), V transposed.
    keys = k_smem.permute([0, 2, 1]).load(k_layout).to(q_op.dtype)
    scores = gl.zeros([WAVES, BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    scores = gl.where(s_valid[:, None, :], scores * scale_log2, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=2))
    # Heads without a valid slot so far keep m = -inf; avoid -inf - -inf.
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, :, None])
    l_i = l_i * alpha + gl.sum(p, axis=2)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(2, pv_mma))[:, :, None]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    v_op = v_smem.load(v_layout).to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.constexpr_function
def _tile_layouts(waves, dim, block_n, element_bits):
    # A [block_n, dim] cache-dtype LDS tile per wave, padded by 16 elements a
    # row, and the same memory as [block_n, dim words] 32-bit words.
    words = dim * element_bits // 32
    pad_words = 16 * element_bits // 32
    return (
        gl.PaddedSharedLayout.with_identity_for(
            [[dim, 16]], [waves, block_n, dim], [2, 1, 0]
        ),
        gl.PaddedSharedLayout.with_identity_for(
            [[words, pad_words]], [waves, block_n, words], [2, 1, 0]
        ),
    )


@gluon.constexpr_function
def _word_load_layout(waves, dim, element_bits):
    # Four words (16 bytes) a lane, consecutive lanes along a cache row.
    lanes = dim * element_bits // 128
    return gl.BlockedLayout(
        [1, 1, 4], [1, 64 // lanes, lanes], [waves, 1, 1], [2, 1, 0]
    )


@gluon.jit(
    launch_metadata=_attention_metadata,
    do_not_specialize=["num_splits"],
)
def gluon_qsa_sparse_attention_gfx950(
    q,
    k_cache,
    v_cache,
    positions,
    slot_table,
    table_rows,
    row_lengths,
    output,
    partial_out,
    partial_lse,
    scale_log2,
    num_splits,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_p_n,
    stride_t_n,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16
    HEAD_BLOCKS: gl.constexpr = (GROUP + BLOCK_M - 1) // BLOCK_M
    gl.static_assert(BLOCK_N == 16)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    # The first dimension of every tile tensor is the wave.
    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 16],
        transposed=True,
        warps_per_cta=[num_warps, 1, 1],
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32
    k_load: gl.constexpr = _word_load_layout(num_warps, HEAD_DIM, KV_BITS)
    v_load: gl.constexpr = _word_load_layout(num_warps, VALUE_DIM, KV_BITS)
    slot_layout: gl.constexpr = gl.SliceLayout(2, k_load)
    s_layout: gl.constexpr = gl.SliceLayout(1, qk_mma)

    work = gl.program_id(0)
    split = work % num_splits
    row_head = work // num_splits
    head_block = row_head % HEAD_BLOCKS
    kv_head = row_head // HEAD_BLOCKS % NUM_KV_HEADS
    row = row_head // (HEAD_BLOCKS * NUM_KV_HEADS)
    # First query head of this workgroup's block of the GQA group.
    group_start = head_block * BLOCK_M

    row_positions = positions + row.to(gl.int64) * stride_p_n
    row_slots = slot_table + gl.load(table_rows + row).to(gl.int64) * stride_t_n
    row_length = gl.load(row_lengths + row).to(gl.int32)
    # The row's first selected token. The slot of any other token can hold NaN,
    # which a zero weight does not remove.
    first_position = gl.load(row_positions)
    has_token = (first_position >= 0) & (first_position < row_length)
    spare_position = gl.where(has_token, first_position, 0)
    num_tiles: gl.constexpr = (WIDTH + BLOCK_N - 1) // BLOCK_N
    # Each wave has its own run of tiles. Only the last runs can be shorter, and
    # the loop needs one trip count for the workgroup: that of its first wave.
    per_wave = gl.cdiv(num_tiles, num_splits * num_warps)
    wave = gl.arange(0, num_warps, layout=gl.SliceLayout(1, slot_layout))
    first = (split * num_warps + wave) * per_wave
    last = gl.minimum(first + per_wave, num_tiles)
    trips = gl.minimum(per_wave, num_tiles - split * num_warps * per_wave)

    # A block of the GQA group's query heads, padded to the MFMA M size with
    # zeros, held in registers as the QK A operand.
    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(0, gl.SliceLayout(2, q_layout)))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, gl.SliceLayout(1, q_layout)))
    q_head = group_start + q_m[None, :]
    q_head += gl.zeros([num_warps, BLOCK_M], gl.int32, gl.SliceLayout(2, q_layout))
    q_offsets = (
        row.to(gl.int64) * stride_q_n
        + ((kv_head * GROUP + q_head) * stride_q_h)[:, :, None]
        + q_d[None, None, :]
    )
    q_op = gl.load(q + q_offsets, mask=(q_head < GROUP)[:, :, None], other=0.0)
    # Per-wave K and V tiles, written as words and read in the cache dtype.
    k_tile_layout: gl.constexpr = _tile_layouts(num_warps, HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(num_warps, VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(
        kv_dtype, [num_warps, BLOCK_N, HEAD_DIM], k_tile_layout[0]
    )
    k_word_smem = k_smem.reinterpret(
        gl.int32, [num_warps, BLOCK_N, K_WORDS], k_tile_layout[1]
    )
    v_smem = gl.allocate_shared_memory(
        kv_dtype, [num_warps, BLOCK_N, VALUE_DIM], v_tile_layout[0]
    )
    v_word_smem = v_smem.reinterpret(
        gl.int32, [num_warps, BLOCK_N, V_WORDS], v_tile_layout[1]
    )

    # Caches as 32-bit words; the launcher checks 16-byte aligned rows and
    # heads.
    ELEMS_PER_WORD: gl.constexpr = 32 // KV_BITS
    k_words = k_cache.to(gl.pointer_type(gl.int32))
    v_words = v_cache.to(gl.pointer_type(gl.int32))
    k_words += kv_head * (stride_k_h // ELEMS_PER_WORD)
    v_words += kv_head * (stride_v_h // ELEMS_PER_WORD)
    k_row_words = stride_k_n // ELEMS_PER_WORD
    v_row_words = stride_v_n // ELEMS_PER_WORD
    m_i = gl.full(
        [num_warps, BLOCK_M], float("-inf"), gl.float32, gl.SliceLayout(2, qk_mma)
    )
    l_i = gl.zeros([num_warps, BLOCK_M], gl.float32, gl.SliceLayout(2, qk_mma))
    acc = gl.zeros([num_warps, BLOCK_M, VALUE_DIM], gl.float32, pv_mma)

    pos_0 = _load_positions(row_positions, first, slot_layout, BLOCK_N, WIDTH)
    pos_1 = _load_positions(row_positions, first + 1, slot_layout, BLOCK_N, WIDTH)
    pos_2 = _load_positions(row_positions, first + 2, slot_layout, BLOCK_N, WIDTH)
    slot_0, valid_0 = _load_slots(
        row_slots,
        pos_0,
        spare_position,
        row_length,
        first,
        last,
        slot_layout,
        BLOCK_N,
        WIDTH,
    )
    slot_1, valid_1 = _load_slots(
        row_slots,
        pos_1,
        spare_position,
        row_length,
        first + 1,
        last,
        slot_layout,
        BLOCK_N,
        WIDTH,
    )
    k_rows, v_rows = _tile_rows(
        k_words, v_words, slot_0, k_row_words, v_row_words, v_load
    )
    k_tile = _load_rows(k_rows, k_load, K_WORDS)
    v_tile = _load_rows(v_rows, v_load, V_WORDS)
    for i in range(trips):
        # Each load reuses the registers of the value it replaces, after the
        # last use of that value. With two values live at once, the loop would
        # copy the new one and so wait for a load that must stay in flight.
        k_word_smem.store(k_tile)
        v_word_smem.store(v_tile)
        s_valid = gl.convert_layout(valid_0, s_layout)
        k_rows, v_rows = _tile_rows(
            k_words, v_words, slot_1, k_row_words, v_row_words, v_load
        )
        valid_0 = valid_1
        # Slots and positions load before K and V: a wait for a load also waits
        # for every load issued before it.
        slot_1, valid_1 = _load_slots(
            row_slots,
            pos_2,
            spare_position,
            row_length,
            first + i + 2,
            last,
            slot_layout,
            BLOCK_N,
            WIDTH,
        )
        pos_2 = _load_positions(
            row_positions, first + i + 3, slot_layout, BLOCK_N, WIDTH
        )
        k_tile = _load_rows(k_rows, k_load, K_WORDS)
        v_tile = _load_rows(v_rows, v_load, V_WORDS)
        m_i, l_i, acc = _attend_tile(
            q_op,
            s_valid,
            m_i,
            l_i,
            acc,
            scale_log2,
            k_smem,
            v_smem,
            qk_mma,
            k_layout,
            pv_mma,
            p_layout,
            v_layout,
            num_warps,
            BLOCK_M,
            BLOCK_N,
        )

    # Merge the waves. Every wave takes four heads with all their partial sums, so
    # one pass through LDS is enough; a reduction across waves needs many barriers.
    w_layout: gl.constexpr = gl.BlockedLayout(
        [num_warps, 1, 4], [1, 1, 64], [1, num_warps, 1], [2, 1, 0]
    )
    o_layout: gl.constexpr = gl.SliceLayout(0, w_layout)
    acc = gl.convert_layout(acc, w_layout)
    l_i = gl.convert_layout(l_i, gl.SliceLayout(2, w_layout))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(2, w_layout))
    # A wave without a valid slot weighs zero.
    m_all = gl.max(m_i, axis=0)
    weight = gl.exp2(m_i - gl.where(m_all == float("-inf"), 0.0, m_all)[None, :])
    l_all = gl.sum(l_i * weight, axis=0)
    acc_all = gl.sum(acc * weight[:, :, None], axis=0)
    l_all = gl.convert_layout(l_all, gl.SliceLayout(1, o_layout))
    m_all = gl.convert_layout(m_all, gl.SliceLayout(1, o_layout))
    # Heads without any valid slot produce zeros.
    out = gl.where((l_all > 0)[:, None], acc_all * (1.0 / l_all)[:, None], 0.0)
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, o_layout))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, o_layout))
    o_heads = kv_head * GROUP + group_start + o_m
    o_valid = group_start + o_m < GROUP
    head_mask = o_valid[:, None]
    if SPLIT:
        part = (
            row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_heads
        ) * num_splits + split
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :],
            out.to(partial_out.dtype.element_ty),
            mask=head_mask,
        )
        # Base-2 log-sum-exp; -inf marks a split without valid slots.
        lse = gl.where(l_all > 0, m_all + gl.log2(l_all), float("-inf"))
        gl.store(partial_lse + part, lse, mask=o_valid)
    else:
        o_offsets = (
            row.to(gl.int64) * stride_o_n
            + o_heads[:, None].to(gl.int64) * stride_o_h
            + o_d[None, :]
        )
        gl.store(output + o_offsets, out.to(output.dtype.element_ty), mask=head_mask)


@gluon.jit(launch_metadata=_merge_metadata, do_not_specialize=["num_splits"])
def gluon_qsa_sparse_attention_merge_gfx950(
    partial_out,
    partial_lse,
    output,
    num_splits,
    stride_o_n,
    stride_o_h,
    NUM_HEADS: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    MAX_SPLITS: gl.constexpr,
    num_warps: gl.constexpr,
):
    # One program merges every split of one (row, head) in a single pass.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [num_warps, 1], [1, 0])
    row = gl.program_id(0)
    head = gl.program_id(1)
    splits = gl.arange(0, MAX_SPLITS, layout=gl.SliceLayout(1, layout))
    dv = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, layout))
    split_mask = splits < num_splits
    base = (row.to(gl.int64) * NUM_HEADS + head) * num_splits
    lse = gl.load(partial_lse + base + splits, mask=split_mask, other=float("-inf"))
    parts = gl.load(
        partial_out + (base + splits)[:, None] * VALUE_DIM + dv[None, :],
        mask=split_mask[:, None],
        other=0.0,
    ).to(gl.float32)
    lse_max = gl.max(lse, axis=0)
    lse_max = gl.where(lse_max == float("-inf"), 0.0, lse_max)
    # Splits without valid slots carry lse = -inf and weigh zero.
    weights = gl.exp2(lse - lse_max)
    total = gl.sum(weights, axis=0)
    acc = gl.sum(parts * weights[:, None], axis=0)
    acc = acc / gl.where(total > 0, total, 1.0)
    gl.store(
        output + row.to(gl.int64) * stride_o_n + head * stride_o_h + dv,
        acc.to(output.dtype.element_ty),
    )


def _plan(programs: int, width: int) -> tuple[int, int]:
    """Splits per (row, KV head, head block) and waves per workgroup.

    The plan has the least work on the busiest CU: the waves of its workgroups
    times the tiles of a wave plus a fixed cost. A tie takes fewer splits.
    """
    tiles = triton.cdiv(width, _BLOCK_N)

    def busiest_cu(splits: int, waves: int = _WAVES) -> int:
        workgroups = triton.cdiv(programs * splits, _GFX950_CU_COUNT)
        return (
            workgroups * waves * (triton.cdiv(tiles, splits * waves) + _WORKGROUP_COST)
        )

    most = max(1, min(_MAX_SPLITS, _RESIDENT_WORKGROUPS // programs))
    splits = min(range(1, most + 1), key=busiest_cu)
    # One split of a long row can load the CUs unevenly. Two-wave workgroups, up
    # to three per CU, spread it better.
    small_splits = 3 * _GFX950_CU_COUNT // programs
    if splits == 1 and small_splits > 1 and tiles > _WAVES:
        if busiest_cu(small_splits, waves=2) < busiest_cu(1):
            return small_splits, 2
    return splits, _WAVES


def launch_gluon_qsa_sparse_attention_gfx950(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    positions: torch.Tensor,
    slot_table: torch.Tensor,
    table_rows: torch.Tensor,
    row_lengths: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """QSA sparse attention over a ``[slots, heads, dim]`` FP8 or BF16 KV cache on GFX950.

    Row ``r`` attends to its ``positions[r]`` in ``[0, row_lengths[r])``; position
    ``p`` is in KV slot ``slot_table[table_rows[r], p]``. A row that selects a token
    has one in ``positions[r, 0]``; entries outside the range are skipped.
    """

    rows, num_heads, head_dim = q.shape
    if k_cache.dim() != 3 or v_cache.dim() != 3:
        raise ValueError("QSA K/V cache must be [slots, heads, dim]")
    if k_cache.shape[:2] != v_cache.shape[:2] or k_cache.shape[2] != head_dim:
        raise ValueError("QSA K/V slots and heads and Q/K widths must match")
    if q.dtype != torch.bfloat16:
        raise ValueError("QSA queries must be bfloat16")
    num_kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    width = positions.shape[1]
    if num_heads % num_kv_heads:
        raise ValueError("QSA query heads must be a multiple of KV heads")
    group = num_heads // num_kv_heads
    if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    for name, tensor in (("positions", positions), ("slot table", slot_table)):
        if tensor.stride(-1) != 1 or tensor.dtype != torch.int32:
            raise ValueError(f"QSA {name} must be contiguous int32 rows")
    for tensor in (table_rows, row_lengths):
        if tensor.stride(0) != 1 or tensor.shape[0] < rows:
            raise ValueError("QSA needs one contiguous table row and length per query")
    if k_cache.dtype not in (torch.float8_e4m3fn, torch.bfloat16):
        raise ValueError("QSA K/V cache must be float8_e4m3fn or bfloat16")
    if v_cache.dtype != k_cache.dtype:
        raise ValueError("QSA K and V caches must have one dtype")
    # K/V rows are gathered as 16-byte words.
    for cache in (k_cache, v_cache):
        row_bytes = [
            size * cache.element_size()
            for size in (cache.stride(0), cache.stride(1), cache.shape[-1])
        ]
        if cache.data_ptr() % 16 or any(nbytes % 16 for nbytes in row_bytes):
            raise ValueError("QSA K/V cache rows and heads must be 16-byte aligned")
    output = q.new_empty((rows, num_heads, value_dim))
    if rows == 0:
        return output
    # Workgroups own up to 16 query heads of one KV head's GQA group.
    head_blocks = triton.cdiv(group, 16)
    # Batch-invariant mode must not change the reduction with batch size.
    num_splits, waves = (
        (1, _WAVES)
        if is_batch_invariant_mode_enabled()
        else _plan(rows * num_kv_heads * head_blocks, width)
    )
    use_split = num_splits > 1
    if use_split:
        # BF16 values can exceed the FP16 range; FP8 values cannot.
        fp8_cache = k_cache.dtype == torch.float8_e4m3fn
        partial_out = torch.empty(
            (rows, num_heads, num_splits, value_dim),
            dtype=torch.float16 if fp8_cache else torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (rows, num_heads, num_splits), dtype=torch.float32, device=q.device
        )
    else:
        partial_out = partial_lse = output
    gluon_qsa_sparse_attention_gfx950[
        (rows * num_kv_heads * head_blocks * num_splits,)
    ](
        q,
        k_cache,
        v_cache,
        positions,
        slot_table,
        table_rows,
        row_lengths,
        output,
        partial_out,
        partial_lse,
        scale * _LOG2E,
        num_splits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        positions.stride(0),
        slot_table.stride(0),
        output.stride(0),
        output.stride(1),
        GROUP=group,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        WIDTH=width,
        BLOCK_N=_BLOCK_N,
        SPLIT=use_split,
        num_warps=waves,
    )
    if use_split:
        gluon_qsa_sparse_attention_merge_gfx950[(rows, num_heads)](
            partial_out,
            partial_lse,
            output,
            num_splits,
            output.stride(0),
            output.stride(1),
            NUM_HEADS=num_heads,
            VALUE_DIM=value_dim,
            MAX_SPLITS=triton.next_power_of_2(num_splits),
            num_warps=2,
        )
    return output

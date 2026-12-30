# Adapted from TokenSpeed (LightSeek Foundation, MIT License):
#   package tokenspeed-kernel-amd 0.1.4.post20261130, file
#   tokenspeed_kernel_amd/ops/gfx950/attention/qsa/sparse_attention.py
#   (built from lightseekorg commit 60509dc6a9b4945090c5b6097d72e03140a5866c).
# Changes: imports upstream Triton instead of the tokenspeed_triton vendor build,
# and replaces gl.cumsum, which upstream Gluon lacks, with an associative scan.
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

"""QSA sparse attention over per-row selected KV-cache slots for GFX950.

A one-wave workgroup owns one query row, up to 16 query heads of one KV head's
GQA group (the MFMA M dimension) and a share of the row's selected slots. The
row's valid slots are first compacted in LDS, so invalid columns cost no
gathers whatever their order. Each 16-slot tile is gathered one tile ahead of
the compute as whole cache rows into registers, then passes through LDS into
the MFMA operand layouts (K as is, V transposed). Small batches split the
compacted slots over workgroups and merge the partial softmax states in a
companion kernel. See the "gfx950 QSA sparse attention" section of
``ops/README.md``.
"""

from __future__ import annotations

import torch
import triton
import triton.experimental.gluon.language as gl
from triton.experimental import gluon

from sglang.kernels.jit.utils.gluon_gfx950.triton_compat import cumsum

# Triton before 3.9 only has the private _reinterpret.
if not hasattr(gl.shared_memory_descriptor, "reinterpret"):
    gl.shared_memory_descriptor.reinterpret = gl.shared_memory_descriptor._reinterpret

cdna4 = gl.amd.cdna4

__all__ = ["launch_gluon_qsa_sparse_attention_gfx950"]

_LOG2E = 1.4426950408889634
_GFX950_CU_COUNT = 256
# Selected slots per tile.
_BLOCK_N = 16
# Split target: four workgroups per CU. VGPRs keep eight of these one-wave
# workgroups (about 17 KB of LDS each) resident, but splitting further
# measured slower: the merge and each split's slot compaction cost more than
# the extra gathers in flight gain.
_RESIDENT_WORKGROUPS = 4 * _GFX950_CU_COUNT
_MAX_SPLITS = 32


def _attention_metadata(grid, kernel, args):
    # Capacity bound without reading slots: every selected slot is valid.
    rows = args["q"].shape[0]
    heads = args["q"].shape[1]
    kv_heads = args["k_cache"].shape[1]
    width = args["WIDTH"]
    head_dim = args["HEAD_DIM"]
    value_dim = args["VALUE_DIM"]
    kv_bytes = args["k_cache"].element_size()
    splits = args["num_splits"]
    out_bytes = heads * value_dim * (2 if splits == 1 else 4 * splits)
    return {
        "name": kernel.name,
        "flops16": 2 * rows * heads * width * (head_dim + value_dim),
        "bytes": rows
        * (
            width * 4
            + kv_heads * width * (head_dim + value_dim) * kv_bytes
            + heads * head_dim * 2
            + out_bytes
        ),
    }


def _merge_metadata(grid, kernel, args):
    rows_heads = grid[0] * grid[1]
    value_dim = args["VALUE_DIM"]
    splits = args["num_splits"]
    return {
        "name": kernel.name,
        "bytes": rows_heads * (splits * (value_dim + 1) * 4 + value_dim * 2),
    }


@gluon.jit
def _compacted_slot(
    head_smem,
    tail_smem,
    position,
    num_head_valid,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Compacted slot list: the head's valid slots, then the tail's.
    slot = head_smem.gather(gl.minimum(position, WIDTH_HEAD - 1), 0)
    if WIDTH_TAIL > 0:
        tail = tail_smem.gather(
            gl.minimum(gl.maximum(position - num_head_valid, 0), WIDTH_TAIL - 1), 0
        )
        slot = gl.where(position < num_head_valid, slot, tail)
    return slot


@gluon.jit
def _gather_rows(
    cache_words,
    slots,
    head_words,
    row_words,
    layout: gl.constexpr,
    DIM_WORDS: gl.constexpr,
):
    # The cache rows of one head at ``slots`` as 32-bit words, 16 bytes a
    # lane with consecutive lanes on one row, so every load instruction
    # reads whole cache lines. Words keep FP8 values packed across the loop.
    # 64-bit addressing: per-layer caches exceed the 2 GiB reach of buffer
    # loads.
    d = gl.arange(0, DIM_WORDS, layout=gl.SliceLayout(0, layout))
    return gl.load(
        cache_words + head_words + slots.to(gl.int64)[:, None] * row_words + d[None, :]
    )


@gluon.jit
def _load_tile(
    slots_smem,
    tail_smem,
    num_head_valid,
    k_words,
    v_words,
    tile,
    num_valid,
    active,
    k_head,
    v_head,
    k_row_words,
    v_row_words,
    k_load: gl.constexpr,
    v_load: gl.constexpr,
    s_layout: gl.constexpr,
    K_WORDS: gl.constexpr,
    V_WORDS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
):
    # Slot ids come from LDS: a global load here would wait for the in-order
    # gathers still in flight.
    k_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, k_load))
    v_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(1, v_load))
    s_n = tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=s_layout)
    # Lanes past the row's valid slots read slot 1, the finite masked-read
    # target, so the gathers need no predication.
    k_slots = gl.where(
        (k_n < num_valid) & active,
        _compacted_slot(
            slots_smem, tail_smem, k_n, num_head_valid, WIDTH_HEAD, WIDTH_TAIL
        ),
        1,
    )
    v_slots = gl.where(
        (v_n < num_valid) & active,
        _compacted_slot(
            slots_smem, tail_smem, v_n, num_head_valid, WIDTH_HEAD, WIDTH_TAIL
        ),
        1,
    )
    keys = _gather_rows(k_words, k_slots, k_head, k_row_words, k_load, K_WORDS)
    values = _gather_rows(v_words, v_slots, v_head, v_row_words, v_load, V_WORDS)
    return keys, values, s_n < num_valid


@gluon.jit
def _attend_tile(
    q_op,
    k_tile,
    v_tile,
    s_valid,
    m_i,
    l_i,
    acc,
    qk_scale,
    k_word_smem,
    k_smem,
    v_word_smem,
    v_smem,
    qk_mma: gl.constexpr,
    k_layout: gl.constexpr,
    pv_mma: gl.constexpr,
    p_layout: gl.constexpr,
    v_layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    IS_FP8: gl.constexpr,
):
    # The slot-major K rows reach the MFMA B-operand layout (head_dim
    # contiguous per lane) through LDS.
    k_word_smem.store(k_tile)
    keys = k_smem.permute([1, 0]).load(k_layout)
    if IS_FP8:
        keys = keys.to(q_op.dtype)
    scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, qk_mma)
    scores = cdna4.mfma(q_op, keys, scores)
    scores = gl.where(s_valid[None, :], scores * qk_scale, float("-inf"))
    m_new = gl.maximum(m_i, gl.max(scores, axis=1))
    # Heads without a valid slot so far keep m = -inf; avoid -inf - -inf.
    m_safe = gl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = gl.exp2(m_i - m_safe)
    p = gl.exp2(scores - m_safe[:, None])
    l_i = l_i * alpha + gl.sum(p, axis=1)
    acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, pv_mma))[:, None]
    p_op = gl.convert_layout(p.to(q_op.dtype), p_layout)
    # Transpose V through LDS: vector stores, then transposed reads.
    v_word_smem.store(v_tile)
    v_op = v_smem.load(v_layout)
    if IS_FP8:
        v_op = v_op.to(q_op.dtype)
    acc = cdna4.mfma(p_op, v_op, acc)
    return m_new, l_i, acc


@gluon.constexpr_function
def _tile_layouts(dim, block_n, element_bits):
    # A [block_n, dim] cache-dtype LDS tile padded by 16 elements a row, and
    # the same memory as [block_n, dim words] 32-bit words.
    words = dim * element_bits // 32
    pad_words = 16 * element_bits // 32
    return (
        gl.PaddedSharedLayout.with_identity_for([[dim, 16]], [block_n, dim], [1, 0]),
        gl.PaddedSharedLayout.with_identity_for(
            [[words, pad_words]], [block_n, words], [1, 0]
        ),
    )


@gluon.constexpr_function
def _word_load_layout(dim, element_bits):
    # Four words (16 bytes) a lane, consecutive lanes along a cache row.
    lanes = dim * element_bits // 128
    return gl.BlockedLayout([1, 4], [64 // lanes, lanes], [1, 1], [1, 0])


@gluon.jit(
    launch_metadata=_attention_metadata,
    do_not_specialize=["num_splits"],
)
def gluon_qsa_sparse_attention_gfx950(
    q,
    k_cache,
    v_cache,
    selected_slots,
    output,
    partial_out,
    partial_lse,
    scale_log2,
    k_scale,
    v_scale,
    num_splits,
    stride_q_n,
    stride_q_h,
    stride_k_n,
    stride_k_h,
    stride_v_n,
    stride_v_h,
    stride_s_n,
    stride_o_n,
    stride_o_h,
    GROUP: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    VALUE_DIM: gl.constexpr,
    WIDTH: gl.constexpr,
    WIDTH_HEAD: gl.constexpr,
    WIDTH_TAIL: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT: gl.constexpr,
    num_warps: gl.constexpr,
):
    BLOCK_M: gl.constexpr = 16
    HEAD_BLOCKS: gl.constexpr = (GROUP + BLOCK_M - 1) // BLOCK_M
    gl.static_assert(num_warps == 1)
    gl.static_assert(BLOCK_N == 16)
    kv_dtype: gl.constexpr = k_cache.dtype.element_ty
    IS_FP8: gl.constexpr = kv_dtype.primitive_bitwidth == 8
    # One wave per workgroup: no softmax state or LDS buffer crosses waves,
    # so the compiler's LDS barriers cost nothing.
    qk_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 1]
    )
    pv_mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 16], transposed=True, warps_per_cta=[1, 1]
    )
    q_layout: gl.constexpr = gl.DotOperandLayout(0, qk_mma, 8)
    k_layout: gl.constexpr = gl.DotOperandLayout(1, qk_mma, 8)
    p_layout: gl.constexpr = gl.DotOperandLayout(0, pv_mma, 4)
    v_layout: gl.constexpr = gl.DotOperandLayout(1, pv_mma, 4)
    KV_BITS: gl.constexpr = kv_dtype.primitive_bitwidth
    K_WORDS: gl.constexpr = HEAD_DIM * KV_BITS // 32
    V_WORDS: gl.constexpr = VALUE_DIM * KV_BITS // 32
    k_load: gl.constexpr = _word_load_layout(HEAD_DIM, KV_BITS)
    v_load: gl.constexpr = _word_load_layout(VALUE_DIM, KV_BITS)
    head_layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    tail_layout: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    s_layout: gl.constexpr = gl.SliceLayout(0, qk_mma)
    slots_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])

    work = gl.program_id(0)
    split = work % num_splits
    row_head = work // num_splits
    head_block = row_head % HEAD_BLOCKS
    kv_head = row_head // HEAD_BLOCKS % NUM_KV_HEADS
    row = row_head // (HEAD_BLOCKS * NUM_KV_HEADS)
    # First query head of this workgroup's block of the GQA group.
    group_start = head_block * BLOCK_M

    # Compact the row's valid (positive) slots to the front, in LDS. The row
    # is read as a power-of-two head plus a short tail (2048 + 3 for QSA),
    # each compacted in its own list; invalid entries fill the positions
    # after the valid ones, so each scatter writes a permutation of its list.
    slot_row = selected_slots + row.to(gl.int64) * stride_s_n
    head_cols = gl.arange(0, WIDTH_HEAD, layout=head_layout)
    head = cdna4.buffer_load(slot_row, head_cols)
    head_valid = (head > 0).to(gl.int32)
    head_before = cumsum(head_valid, 0) - head_valid
    num_head_valid = gl.sum(head_valid, axis=0)
    num_valid = num_head_valid
    slots_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_HEAD], slots_layout)
    tail_smem = slots_smem
    if WIDTH_TAIL > 0:
        tail_smem = gl.allocate_shared_memory(gl.int32, [WIDTH_TAIL], slots_layout)
        tail_cols = gl.arange(0, WIDTH_TAIL, layout=tail_layout)
        tail = cdna4.buffer_load(
            slot_row,
            WIDTH_HEAD + tail_cols,
            mask=WIDTH_HEAD + tail_cols < WIDTH,
            other=-1,
        )
        tail_valid = (tail > 0).to(gl.int32)
        tail_before = cumsum(tail_valid, 0) - tail_valid
        num_tail_valid = gl.sum(tail_valid, axis=0)
        num_valid = num_head_valid + num_tail_valid
        tail_pos = gl.where(
            tail_valid > 0, tail_before, num_tail_valid + tail_cols - tail_before
        )
        tail_smem.scatter(tail, tail_pos, 0)
    head_pos = gl.where(
        head_valid > 0, head_before, num_head_valid + head_cols - head_before
    )
    slots_smem.scatter(head, head_pos, 0)

    num_tiles = gl.cdiv(num_valid, BLOCK_N)
    per_split = gl.cdiv(num_tiles, num_splits)
    first = split * per_split
    last = gl.minimum(first + per_split, num_tiles)

    # A block of the GQA group's query heads, padded to the MFMA M size with
    # zeros, held in registers as the QK A operand.
    q_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, q_layout))
    q_d = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_layout))
    q_offsets = (
        row.to(gl.int64) * stride_q_n
        + ((kv_head * GROUP + group_start + q_m) * stride_q_h)[:, None]
        + q_d[None, :]
    )
    q_op = gl.load(q + q_offsets, mask=(group_start + q_m < GROUP)[:, None], other=0.0)
    # Per-wave K and V tiles, written as words and read in the cache dtype.
    k_tile_layout: gl.constexpr = _tile_layouts(HEAD_DIM, BLOCK_N, KV_BITS)
    v_tile_layout: gl.constexpr = _tile_layouts(VALUE_DIM, BLOCK_N, KV_BITS)
    k_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, HEAD_DIM], k_tile_layout[0])
    k_word_smem = k_smem.reinterpret(gl.int32, [BLOCK_N, K_WORDS], k_tile_layout[1])
    v_smem = gl.allocate_shared_memory(kv_dtype, [BLOCK_N, VALUE_DIM], v_tile_layout[0])
    v_word_smem = v_smem.reinterpret(gl.int32, [BLOCK_N, V_WORDS], v_tile_layout[1])

    # Caches as 32-bit words; the launcher checks 16-byte aligned rows and
    # heads.
    ELEMS_PER_WORD: gl.constexpr = 32 // KV_BITS
    k_words = k_cache.to(gl.pointer_type(gl.int32))
    v_words = v_cache.to(gl.pointer_type(gl.int32))
    k_head = kv_head * (stride_k_h // ELEMS_PER_WORD)
    v_head = kv_head * (stride_v_h // ELEMS_PER_WORD)
    k_row_words = stride_k_n // ELEMS_PER_WORD
    v_row_words = stride_v_n // ELEMS_PER_WORD
    m_i = gl.full([BLOCK_M], float("-inf"), gl.float32, gl.SliceLayout(1, qk_mma))
    l_i = gl.zeros([BLOCK_M], gl.float32, gl.SliceLayout(1, qk_mma))
    acc = gl.zeros([BLOCK_M, VALUE_DIM], gl.float32, pv_mma)
    qk_scale = scale_log2 * k_scale

    # Gathers run one tile ahead. Loads complete in order, so the wait for
    # tile i leaves tile i + 1 in flight.
    k_cur, v_cur, s_cur = _load_tile(
        slots_smem,
        tail_smem,
        num_head_valid,
        k_words,
        v_words,
        first,
        num_valid,
        first < last,
        k_head,
        v_head,
        k_row_words,
        v_row_words,
        k_load,
        v_load,
        s_layout,
        K_WORDS,
        V_WORDS,
        BLOCK_N,
        WIDTH_HEAD,
        WIDTH_TAIL,
    )
    for i in range(first, last):
        k_nxt, v_nxt, s_nxt = _load_tile(
            slots_smem,
            tail_smem,
            num_head_valid,
            k_words,
            v_words,
            i + 1,
            num_valid,
            i + 1 < last,
            k_head,
            v_head,
            k_row_words,
            v_row_words,
            k_load,
            v_load,
            s_layout,
            K_WORDS,
            V_WORDS,
            BLOCK_N,
            WIDTH_HEAD,
            WIDTH_TAIL,
        )
        m_i, l_i, acc = _attend_tile(
            q_op,
            k_cur,
            v_cur,
            s_cur,
            m_i,
            l_i,
            acc,
            qk_scale,
            k_word_smem,
            k_smem,
            v_word_smem,
            v_smem,
            qk_mma,
            k_layout,
            pv_mma,
            p_layout,
            v_layout,
            BLOCK_M,
            BLOCK_N,
            IS_FP8,
        )
        k_cur = k_nxt
        v_cur = v_nxt
        s_cur = s_nxt

    l_i = gl.convert_layout(l_i, gl.SliceLayout(1, pv_mma))
    m_i = gl.convert_layout(m_i, gl.SliceLayout(1, pv_mma))
    # Heads without any valid slot produce zeros.
    out = acc * (v_scale / gl.where(l_i > 0, l_i, 1.0))[:, None]
    o_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, pv_mma))
    o_d = gl.arange(0, VALUE_DIM, layout=gl.SliceLayout(0, pv_mma))
    o_heads = kv_head * GROUP + group_start + o_m
    o_valid = group_start + o_m < GROUP
    head_mask = o_valid[:, None]
    if SPLIT:
        part = (
            row.to(gl.int64) * (GROUP * NUM_KV_HEADS) + o_heads
        ) * num_splits + split
        gl.store(
            partial_out + part[:, None] * VALUE_DIM + o_d[None, :],
            out,
            mask=head_mask,
        )
        # Base-2 log-sum-exp; -inf marks a split without valid slots.
        lse = gl.where(l_i > 0, m_i + gl.log2(l_i), float("-inf"))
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
    )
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


def _scalar_descale(scale: float | torch.Tensor | None, name: str) -> float:
    if scale is None:
        return 1.0
    if isinstance(scale, torch.Tensor):
        raise TypeError(f"Gluon QSA sparse attention expects a float {name}")
    return float(scale)


def _num_splits(programs: int, width: int) -> int:
    """Splits per (row, KV head, head block) so small batches fill the GPU.

    Rounded down: the grid stays within one round of resident workgroups.
    A second, partial round (48 or 80 decode requests with 4 rows each)
    leaves most CUs idle while it runs and cost up to 25%.
    """
    max_splits = min(_MAX_SPLITS, triton.cdiv(width, _BLOCK_N))
    return max(1, min(max_splits, _RESIDENT_WORKGROUPS // programs))


def launch_gluon_qsa_sparse_attention_gfx950(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    metadata_capacity_rows: int | None,
    k_scale: float | torch.Tensor | None,
    v_scale: float | torch.Tensor | None,
) -> torch.Tensor:
    """QSA sparse attention on GFX950; see ``qsa_sparse_attention``.

    Every query row attends independently to its own selected slots, so
    ``max_seqlen_q`` does not change the computation, and the kernels keep no
    metadata workspace sized by ``metadata_capacity_rows``.
    """

    del max_seqlen_q, metadata_capacity_rows
    rows, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    value_dim = v_cache.shape[-1]
    width = selected_slots.shape[1]
    if num_heads % num_kv_heads:
        raise ValueError("QSA query heads must be a multiple of KV heads")
    group = num_heads // num_kv_heads
    if q.stride(-1) != 1 or k_cache.stride(-1) != 1 or v_cache.stride(-1) != 1:
        raise ValueError("QSA Q/K/V head dimensions must be contiguous")
    if selected_slots.stride(-1) != 1 or selected_slots.dtype != torch.int32:
        raise ValueError("QSA selected slots must be contiguous int32 rows")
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
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    num_splits = (
        1
        if is_batch_invariant_mode_enabled()
        else _num_splits(rows * num_kv_heads * head_blocks, width)
    )
    use_split = num_splits > 1
    if use_split:
        partial_out = torch.empty(
            (rows, num_heads, num_splits, value_dim),
            dtype=torch.float32,
            device=q.device,
        )
        partial_lse = torch.empty(
            (rows, num_heads, num_splits), dtype=torch.float32, device=q.device
        )
    else:
        partial_out = partial_lse = output
    # A power-of-two head and a padded tail cover the selected width.
    width_head = 1 << (width.bit_length() - 1)
    width_tail = (
        0 if width == width_head else triton.next_power_of_2(width - width_head)
    )
    gluon_qsa_sparse_attention_gfx950[
        (rows * num_kv_heads * head_blocks * num_splits,)
    ](
        q,
        k_cache,
        v_cache,
        selected_slots,
        output,
        partial_out,
        partial_lse,
        scale * _LOG2E,
        _scalar_descale(k_scale, "k_scale"),
        _scalar_descale(v_scale, "v_scale"),
        num_splits,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        selected_slots.stride(0),
        output.stride(0),
        output.stride(1),
        GROUP=group,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        VALUE_DIM=value_dim,
        WIDTH=width,
        WIDTH_HEAD=width_head,
        WIDTH_TAIL=width_tail,
        BLOCK_N=_BLOCK_N,
        SPLIT=use_split,
        num_warps=1,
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
            MAX_SPLITS=_MAX_SPLITS,
            num_warps=2,
        )
    return output

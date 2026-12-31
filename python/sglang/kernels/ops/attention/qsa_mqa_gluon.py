"""QSA prefill and decode scores in Gluon for gfx1250.

Same scores, bit for bit, as the kernels of ``qsa_mqa.py``, which launches these where
they are faster. One wave keeps the queries of 16 GEMM rows in registers and walks over
a range of keys, which the Tensor Data Mover copies into LDS a tile ahead.

Prefill scoring is bound by its stores, so a program serves the rows of one request at a
time, whose scores land in consecutive columns, and moves each tile through LDS once to
store whole cache lines. Decode scoring is bound by its key reads: the rows of a request
share them, and one gather index fetches a page of keys.
"""

from __future__ import annotations

import functools

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna5

_NO_ROW = gl.constexpr(0x7FFFFFFF)
_BLOCK_M = 16
_BLOCK_N = 64
# Keys a program walks over: the longest range that still gives the GPU enough programs.
_SPANS = (1024, 512)
_MIN_PROGRAMS = 2048
# The same for decode, whose programs past a request's last key return at once.
_DECODE_SPANS = (256, 128)
# Compressed keys of a page of the paged cache.
_PAGE_SIZE = 16
# With fewer scores than this the start of the programs costs more than the stores.
_MIN_SCORES = 1 << 24


@gluon.jit
def _head_scores(
    q, k, head: gl.constexpr, BLOCK_M: gl.constexpr, HEAD_DIM: gl.constexpr
):
    zero = gl.zeros([BLOCK_M, k.shape[1]], gl.float32, layout=k.type.layout.parent)
    q = gl.amd.slice(q, [BLOCK_M, HEAD_DIM], [head * BLOCK_M, 0])
    return gl.maximum(cdna5.wmma(q, k, zero), 0.0)


@gluon.jit
def _divide(scores, score_scale, inverse):
    """scores / score_scale, correctly rounded without the full division."""
    quotient = scores * inverse
    remainder = gl.fma(-quotient, score_scale, scores)
    return gl.fma(remainder, inverse, quotient)


@gluon.jit
def _qsa_prefill_scores_kernel(
    q,
    k,
    logits,
    row_starts,
    row_ends,
    rows,
    keys,
    stride_logits,
    score_scale,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPAN: gl.constexpr,
    SMEM: gl.constexpr,
    MMA: gl.constexpr,
    STORE: gl.constexpr,
    num_warps: gl.constexpr,
):
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    first_row = gl.program_id(0) * BLOCK_M
    first_col = gl.program_id(1) * SPAN

    row = first_row + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, STORE))
    in_range = row < rows
    starts = gl.load(row_starts + row, mask=in_range, other=0)
    ends = gl.minimum(gl.load(row_ends + row, mask=in_range, other=0), keys)
    lengths = ends - starts
    # Rows without a score in this program's columns take no part.
    starts = gl.where(lengths > first_col, starts, _NO_ROW)
    start = gl.min(starts, axis=0)
    if start == _NO_ROW:
        return

    # Queries [HEADS x BLOCK_M, HEAD_DIM]: a lane holds the same row of every head.
    q_row = gl.arange(0, HEADS * BLOCK_M, layout=gl.SliceLayout(1, Q_OP))
    q_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q_pos = (first_row + q_row % BLOCK_M).to(gl.int64) * HEADS + q_row // BLOCK_M
    queries = gl.load(
        q + q_pos[:, None] * HEAD_DIM + q_dim[None, :],
        mask=(first_row + q_row % BLOCK_M < rows)[:, None],
        other=0.0,
    ).to(gl.bfloat16)

    # The mover zero-fills keys at or past ``keys`` without reading memory.
    buffers = gl.allocate_shared_memory(
        k.dtype.element_ty, [2, BLOCK_N, HEAD_DIM], SMEM
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k,
        shape=(keys, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        block_shape=(BLOCK_N, HEAD_DIM),
        layout=SMEM,
    )
    col = first_col + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, STORE))
    out = logits + row[:, None].to(gl.int64) * stride_logits + col[None, :]
    inverse = 1.0 / score_scale
    # One pass a request; a block of rows only holds several where requests meet.
    while start != _NO_ROW:
        mine = starts == start
        longest = gl.max(gl.where(mine, lengths, 0), axis=0)
        cdna5.tdm.async_load(k_desc, [start + first_col, 0], buffers.index(0))
        for tile in range(gl.cdiv(gl.minimum(longest - first_col, SPAN), BLOCK_N)):
            next_key = start + first_col + (tile + 1) * BLOCK_N
            cdna5.tdm.async_load(k_desc, [next_key, 0], buffers.index((tile + 1) % 2))
            cdna5.tdm.async_wait(1)
            tile_keys = (
                buffers.index(tile % 2)
                .permute((1, 0))
                .load(layout=K_OP)
                .to(gl.bfloat16)
            )
            scores = gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=MMA)
            # The order in which the generic kernel's reduction adds the heads.
            for head in gl.static_range(HEADS // 2):
                scores = scores + (
                    _head_scores(queries, tile_keys, head, BLOCK_M, HEAD_DIM)
                    + _head_scores(
                        queries, tile_keys, head + HEADS // 2, BLOCK_M, HEAD_DIM
                    )
                )
            gl.store(
                out + tile * BLOCK_N,
                gl.convert_layout(_divide(scores, score_scale, inverse), STORE),
                mask=mine[:, None],
            )
        cdna5.tdm.async_wait(0)
        start = gl.min(gl.where(starts > start, starts, _NO_ROW), axis=0)


@gluon.jit
def _qsa_decode_scores_kernel(
    q,
    k_cache,
    page_table,
    context_lens,
    logits,
    num_pages,
    stride_q_row,
    stride_q_head,
    stride_page_table,
    stride_logits,
    score_scale,
    min_scored_len,
    HEADS: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
    GROUP_ROWS: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPAN: gl.constexpr,
    PAGE_SMEM: gl.constexpr,
    SMEM: gl.constexpr,
    MMA: gl.constexpr,
    STORE: gl.constexpr,
    num_warps: gl.constexpr,
):
    Q_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    K_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    PADDED_HEADS: gl.constexpr = 16 // GROUP_ROWS
    PAGES: gl.constexpr = BLOCK_N // PAGE_SIZE
    TILES: gl.constexpr = SPAN // BLOCK_N
    # A gather takes its rows from every lane.
    GATHER: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([SPAN // PAGE_SIZE, 1], [1, 32], [1, 1], [1, 0])
    )
    first_row = gl.program_id(0) * GROUP_ROWS
    first_key = gl.program_id(1) * SPAN
    # The last row of a group sees the most keys of the page table they share.
    table_row = first_row + GROUP_ROWS - 1
    context_len = gl.load(context_lens + table_row)
    if (context_len <= min_scored_len) | (first_key >= context_len):
        return
    num_keys = gl.minimum(context_len - first_key, SPAN)

    # num_pages marks "none": the mover zero-fills it without reading memory.
    page = gl.arange(0, SPAN // PAGE_SIZE, layout=GATHER)
    pages = gl.load(
        page_table
        + table_row.to(gl.int64) * stride_page_table
        + first_key // PAGE_SIZE
        + page,
        mask=page * PAGE_SIZE < num_keys,
        other=num_pages,
    )
    buffers = gl.allocate_shared_memory(
        k_cache.dtype.element_ty, [2, PAGES, PAGE_SIZE * HEAD_DIM], PAGE_SMEM
    )
    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k_cache,
        shape=(num_pages, PAGE_SIZE * HEAD_DIM),
        strides=(PAGE_SIZE * HEAD_DIM, 1),
        block_shape=(PAGES, PAGE_SIZE * HEAD_DIM),
        layout=PAGE_SMEM,
    )
    k_desc = cdna5.tdm.update_tensor_descriptor(k_desc, add_offsets=[0, 0])
    cdna5.tdm.async_gather(k_desc, gl.amd.slice(pages, [PAGES], [0]), buffers.index(0))

    # GEMM row j is head j % PADDED_HEADS of row j // PADDED_HEADS; padded heads are
    # zero, which ReLU keeps out of the head sum.
    q_row = gl.arange(0, 16, layout=gl.SliceLayout(1, Q_OP))
    q_dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, Q_OP))
    q_head = q_row % PADDED_HEADS
    queries = gl.load(
        q
        + (first_row + q_row // PADDED_HEADS)[:, None].to(gl.int64) * stride_q_row
        + q_head[:, None] * stride_q_head
        + q_dim[None, :],
        mask=(q_head < HEADS)[:, None],
        other=0.0,
    ).to(gl.bfloat16)

    row = first_row + gl.arange(0, GROUP_ROWS, layout=gl.SliceLayout(1, STORE))
    col = first_key + gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, STORE))
    out = logits + row[:, None].to(gl.int64) * stride_logits + col[None, :]
    inverse = 1.0 / score_scale
    for tile in gl.static_range(TILES):
        if tile * BLOCK_N < num_keys:
            if tile + 1 < TILES:
                next_pages = gl.amd.slice(pages, [PAGES], [(tile + 1) * PAGES])
                cdna5.tdm.async_gather(
                    k_desc, next_pages, buffers.index((tile + 1) % 2)
                )
                cdna5.tdm.async_wait(1)
            else:
                cdna5.tdm.async_wait(0)
            keys = (
                buffers.index(tile % 2)
                .reinterpret(shape=[BLOCK_N, HEAD_DIM], layout=SMEM)
                .permute((1, 0))
                .load(layout=K_OP)
                .to(gl.bfloat16)
            )
            zero = gl.zeros([16, BLOCK_N], gl.float32, layout=MMA)
            scores = gl.maximum(cdna5.wmma(queries, keys, zero), 0.0)
            scores = gl.reshape(scores, [GROUP_ROWS, PADDED_HEADS, BLOCK_N])
            scores = _divide(gl.sum(scores, axis=1), score_scale, inverse)
            # No mask: nothing reads the columns past a row's length.
            gl.store(out + tile * BLOCK_N, gl.convert_layout(scores, STORE))
    # No gather may land in LDS after the program ends.
    cdna5.tdm.async_wait(0)


@functools.lru_cache(maxsize=None)
def _layouts(head_dim: int):
    repeats = [[0, 1 << i] for i in range((_BLOCK_N // 16).bit_length() - 1)]
    return dict(
        # 16 elements of padding a key keep the lanes of one LDS read in different banks.
        SMEM=gl.PaddedSharedLayout.with_identity_for(
            [[head_dim, 16]], [_BLOCK_N, head_dim], [1, 0]
        ),
        MMA=gl.amd.AMDWMMALayout(3, True, [], repeats, [_BLOCK_M, 16, 32]),
        # Four rows x one 128-byte line a store.
        STORE=gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0]),
    )


@functools.lru_cache(maxsize=None)
def _page_smem(head_dim: int):
    """``SMEM`` of ``_layouts`` seen as pages: the same padding a key."""
    return gl.PaddedSharedLayout.with_identity_for(
        [[head_dim, 16]], [_BLOCK_N // _PAGE_SIZE, _PAGE_SIZE * head_dim], [1, 0]
    )


def can_launch_qsa_prefill_scores(q: torch.Tensor, k: torch.Tensor, width: int) -> bool:
    """Four heads of 128 (bf16 or fp8 e4m3, q and k alike) and enough scores to fill the
    GPU. The caller checks the GPU."""
    return (
        q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and tuple(q.shape[1:]) == (4, 128)
        and q.shape[0] * width >= _MIN_SCORES
        and k.shape[0] > 0
    )


def launch_qsa_prefill_scores(
    q: torch.Tensor,
    k: torch.Tensor,
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: float,
) -> None:
    """Score into fp32 ``logits`` [rows, width], whose rows are a multiple of
    ``_BLOCK_N`` apart. Columns at or past a row's length may be written too."""
    rows, heads, head_dim = q.shape
    width = logits.shape[1]
    assert logits.stride(0) % _BLOCK_N == 0
    row_blocks = triton.cdiv(rows, _BLOCK_M)
    span = next(
        (s for s in _SPANS if row_blocks * triton.cdiv(width, s) >= _MIN_PROGRAMS),
        _SPANS[-1],
    )
    _qsa_prefill_scores_kernel[(row_blocks, triton.cdiv(width, span))](
        q.contiguous(),
        k[:, 0].contiguous(),
        logits,
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        rows,
        k.shape[0],
        logits.stride(0),
        float(score_scale),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        SPAN=span,
        num_warps=1,
        **_layouts(head_dim),
    )


def can_launch_qsa_decode_scores(
    q: torch.Tensor, k_cache: torch.Tensor, heads: int, group_rows: int
) -> bool:
    """Four heads of 128 (bf16 or fp8 e4m3, q and the paged cache alike), rows in groups
    of one request and a contiguous cache of pages of 16 keys. The caller checks the GPU."""
    return (
        q.dtype == k_cache.dtype
        and q.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and heads == 4
        and group_rows == 4
        and q.shape[0] % group_rows == 0
        and tuple(k_cache.shape[1:]) == (_PAGE_SIZE, 1, 128)
        and k_cache.is_contiguous()
        and q.stride(2) == 1
    )


def launch_qsa_decode_scores(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    logits: torch.Tensor,
    score_scale: float,
    *,
    min_scored_len: int,
    heads: int,
    group_rows: int,
) -> None:
    """Score into fp32 ``logits`` [rows, width], whose rows are a multiple of
    ``_BLOCK_N`` apart. Rows of at most ``min_scored_len`` keys may be left unset;
    columns at or past a row's length may be written too."""
    head_dim = q.shape[2]
    assert logits.stride(0) % _BLOCK_N == 0
    groups = q.shape[0] // group_rows
    width = logits.shape[1]
    long, short = _DECODE_SPANS
    span = long if groups * triton.cdiv(width, long) >= _MIN_PROGRAMS else short
    _qsa_decode_scores_kernel[(groups, triton.cdiv(width, span))](
        q,
        k_cache,
        page_table,
        context_lens,
        logits,
        k_cache.shape[0],
        q.stride(0),
        q.stride(1),
        page_table.stride(0),
        logits.stride(0),
        score_scale,
        min_scored_len,
        HEADS=heads,
        HEAD_DIM=head_dim,
        PAGE_SIZE=_PAGE_SIZE,
        GROUP_ROWS=group_rows,
        BLOCK_N=_BLOCK_N,
        SPAN=span,
        PAGE_SMEM=_page_smem(head_dim),
        num_warps=1,
        **_layouts(head_dim),
    )

"""Sparse attention over whole blocks of tokens with tensor-data-mover gathers (Gluon,
gfx1250).

The attention of ``sparse_gqa_decode_splitk_triton`` for its block rows, and of
``sparse_gqa_paged_prefill_triton`` for rows of expanded blocks. A pool page holds whole
blocks, so one gather index fetches a block for every KV head. A program (one wave)
serves all heads of a query row over one split of its blocks and runs an online softmax
over tiles of 32 tokens, the next of which is on its way into LDS meanwhile.
"""

from __future__ import annotations

import functools

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.amd import cdna5

# Tokens a block, and blocks a tile: the matrix instructions take 32 tokens at once.
_RATIO = 4
_TILE_BLOCKS = 8
# The LDS of a CU holds this many bytes a pool element of programs: four over FP8
# pools, two over BF16 ones. More splits than the GPU holds only wait.
_CU_PROGRAM_BYTES = 4
_MAX_SPLITS = 16
# Below this many rows, counted the same way, the split-K decode kernel is faster: it
# has fewer loads that wait for each other, and few tiles to win on.
MIN_DECODE_ROW_BYTES = 24
_NEG_INF = gl.constexpr(float("-inf"))


# Sizes and alignments that change from batch to batch: a build for each kind of value
# would compile while serving.
@gluon.jit(
    do_not_specialize=["slot_tables", "sr_m"],
    do_not_specialize_on_alignment=[
        "req_to_token",
        "row_req",
        "block_rows",
        "seq_lens",
    ],
)
def _sparse_blocks_tdm_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    req_to_token,
    row_req,
    block_rows,
    seq_lens,
    out_ptr,
    lse_ptr,
    scale,
    pool_blocks,
    slot_tables,
    sq_m,
    sq_h,
    sr_m,
    sb_m,
    so_m,
    so_h,
    so_s,
    sl_m,
    sl_h,
    KV_HEADS: gl.constexpr,
    GROUP_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    RATIO: gl.constexpr,
    TILE_BLOCKS: gl.constexpr,
    BLOCK_TOPK: gl.constexpr,
    SPLITS: gl.constexpr,
    PREFILL: gl.constexpr,
    SMEM: gl.constexpr,
    TOKEN_SMEM: gl.constexpr,
    MMA: gl.constexpr,
):
    TILE_N: gl.constexpr = TILE_BLOCKS * RATIO
    BLOCK_ELEMS: gl.constexpr = RATIO * KV_HEADS * HEAD_DIM
    SPAN: gl.constexpr = BLOCK_TOPK // SPLITS
    A_OP: gl.constexpr = gl.DotOperandLayout(0, MMA, 8)
    B_OP: gl.constexpr = gl.DotOperandLayout(1, MMA, 8)
    HEADS: gl.constexpr = gl.SliceLayout(2, MMA)
    TABLE: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    # The lanes share the lookups; a gather takes its rows from every lane.
    LOOKUP: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([1, 1], [32, 1], [1, 1], [1, 0])
    )
    GATHER: gl.constexpr = gl.SliceLayout(
        1, gl.BlockedLayout([TILE_BLOCKS, 1], [1, 32], [1, 1], [1, 0])
    )
    if PREFILL:
        # Row ``program_id(0)`` of an entry, whose bounds are in row_req; it sees the
        # entry's sequence up to itself, and the entries wrap around the slot tables.
        sequence = gl.program_id(1)
        first_row = gl.load(row_req + sequence).to(gl.int32)
        end_row = gl.load(row_req + sequence + 1).to(gl.int32)
        row = first_row + gl.program_id(0)
        if row >= end_row:
            return
        seq_len = gl.load(seq_lens + sequence).to(gl.int32) - (end_row - row) + 1
        row = row.to(gl.int64)
        req = (sequence % slot_tables).to(gl.int64)
        split = gl.program_id(2)
    else:
        row = gl.program_id(0).to(gl.int64)
        split = gl.program_id(1)
        seq_len = gl.load(seq_lens + row).to(gl.int32)
        req = gl.load(row_req + row).to(gl.int64)
    # Twice the span: room for the tail tile in a power of two.
    entry = gl.arange(0, 2 * SPAN, layout=LOOKUP)
    if PREFILL:
        # Blocks as the tokens they expand to: the first token of each.
        block = gl.load(
            block_rows + row * sb_m + (split * SPAN + entry) * RATIO,
            mask=entry < SPAN,
            other=-1,
        )
        block = block // RATIO
    else:
        block = gl.load(
            block_rows + row * sb_m + split * SPAN + entry, mask=entry < SPAN, other=-1
        )
    # Queries [KV_HEADS, 16, HEAD_DIM].
    group = gl.arange(0, KV_HEADS, layout=gl.SliceLayout(1, gl.SliceLayout(2, A_OP)))
    head = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, A_OP)))
    dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, gl.SliceLayout(1, A_OP)))
    q = gl.load(
        q_ptr
        + row * sq_m
        + (group[:, None, None] * GROUP_SIZE + head[None, :, None]) * sq_h
        + dim[None, None, :],
        mask=(head < GROUP_SIZE)[None, :, None],
        other=0.0,
    )
    q = (q * scale * 1.4426950408).to(gl.bfloat16)

    # The split's valid blocks, then in the first split the block that holds the row's
    # tokens past its last whole one. Every tile has a visible token.
    live = gl.minimum(seq_len // RATIO, BLOCK_TOPK) - split * SPAN
    live = gl.minimum(gl.maximum(live, 0), SPAN)
    tail = gl.where(split == 0, seq_len % RATIO, 0)
    num_tokens = live * RATIO + tail
    num_tiles = gl.cdiv(num_tokens, TILE_N)
    is_tail = (entry == live) & (tail > 0)
    block = gl.where(entry < live, block, gl.where(is_tail, seq_len // RATIO, -1))
    slot = gl.load(req_to_token + req * sr_m + block * RATIO, mask=block >= 0, other=0)
    # pool_blocks marks "none": the mover zero-fills it without reading memory.
    pool_rows = gl.allocate_shared_memory(
        gl.int32, [2 * SPAN // TILE_BLOCKS, TILE_BLOCKS], TABLE
    )
    pool_rows.reinterpret(shape=[2 * SPAN], layout=TABLE).store(
        gl.where(block >= 0, slot // RATIO, pool_blocks)
    )

    k_desc = cdna5.tdm.make_tensor_descriptor(
        base=k_ptr,
        shape=(pool_blocks, BLOCK_ELEMS),
        strides=(BLOCK_ELEMS, 1),
        block_shape=(TILE_BLOCKS, BLOCK_ELEMS),
        layout=SMEM,
    )
    v_desc = cdna5.tdm.make_tensor_descriptor(
        base=v_ptr,
        shape=(pool_blocks, BLOCK_ELEMS),
        strides=(BLOCK_ELEMS, 1),
        block_shape=(TILE_BLOCKS, BLOCK_ELEMS),
        layout=SMEM,
    )
    k_desc = cdna5.tdm.update_tensor_descriptor(k_desc, add_offsets=[0, 0])
    v_desc = cdna5.tdm.update_tensor_descriptor(v_desc, add_offsets=[0, 0])
    k_buf = gl.allocate_shared_memory(
        k_ptr.dtype.element_ty, [2, TILE_BLOCKS, BLOCK_ELEMS], SMEM
    )
    v_buf = gl.allocate_shared_memory(
        v_ptr.dtype.element_ty, [2, TILE_BLOCKS, BLOCK_ELEMS], SMEM
    )
    rows = pool_rows.index(0).load(layout=GATHER)
    cdna5.tdm.async_gather(k_desc, rows, k_buf.index(0))
    cdna5.tdm.async_gather(v_desc, rows, v_buf.index(0))

    m_i = gl.full([KV_HEADS, 16], _NEG_INF, gl.float32, layout=HEADS)
    l_i = gl.zeros([KV_HEADS, 16], gl.float32, layout=HEADS)
    acc = gl.zeros([KV_HEADS, 16, HEAD_DIM], gl.float32, layout=MMA)
    token = gl.arange(0, TILE_N, layout=gl.SliceLayout(0, gl.SliceLayout(1, MMA)))
    for t in range(num_tiles):
        # The tile after the last one is read too, so that every pass has the same
        # number of gathers on their way for async_wait to count.
        rows = pool_rows.index(t + 1).load(layout=GATHER)
        cdna5.tdm.async_gather(k_desc, rows, k_buf.index((t + 1) % 2))
        cdna5.tdm.async_gather(v_desc, rows, v_buf.index((t + 1) % 2))
        cdna5.tdm.async_wait(2)
        k = (
            k_buf.index(t % 2)
            .reinterpret(shape=[TILE_N, KV_HEADS, HEAD_DIM], layout=TOKEN_SMEM)
            .permute((1, 2, 0))
            .load(layout=B_OP)
            .to(gl.bfloat16)
        )
        scores = cdna5.wmma(
            q, k, gl.zeros([KV_HEADS, 16, TILE_N], gl.float32, layout=MMA)
        )
        visible = num_tokens - t * TILE_N
        if visible < TILE_N:
            scores = gl.where((token < visible)[None, None, :], scores, _NEG_INF)
        next_max = gl.maximum(m_i, gl.max(scores, 2))
        # Read ahead of the exponentials, which do not wait for it.
        v = (
            v_buf.index(t % 2)
            .reinterpret(shape=[TILE_N, KV_HEADS, HEAD_DIM], layout=TOKEN_SMEM)
            .permute((1, 0, 2))
            .load(layout=B_OP)
        )
        p = gl.exp2(scores - next_max[:, :, None])
        alpha = gl.exp2(m_i - next_max)
        l_i = gl.fma(l_i, alpha, gl.sum(p, 2))
        p = gl.convert_layout(p.to(gl.bfloat16), A_OP)
        acc = cdna5.wmma(p, v.to(gl.bfloat16), acc * alpha[:, :, None])
        m_i = next_max
    # No gather may land in LDS after the program ends.
    cdna5.tdm.async_wait(0)

    # acc / l_i, correctly rounded without the full division.
    denom = gl.where(l_i > 0, l_i, 1.0)
    inverse = gl.fdiv(1.0, denom)[:, :, None]
    out = acc * inverse
    out = gl.fma(gl.fma(-out, denom[:, :, None], acc), inverse, out)
    group = gl.arange(0, KV_HEADS, layout=gl.SliceLayout(1, HEADS))
    head = gl.arange(0, 16, layout=gl.SliceLayout(0, HEADS))
    dim = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, gl.SliceLayout(1, MMA)))
    out_head = group[:, None] * GROUP_SIZE + head[None, :]
    gl.store(
        out_ptr
        + row * so_m
        + split * so_s
        + out_head[:, :, None] * so_h
        + dim[None, None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=(head < GROUP_SIZE)[None, :, None],
    )
    if SPLITS > 1:
        gl.store(
            lse_ptr + row * sl_m + split + out_head * sl_h,
            gl.where(l_i > 0, m_i + gl.log2(denom), _NEG_INF),
            mask=(head < GROUP_SIZE)[None, :],
        )


@functools.lru_cache(maxsize=None)
def _layouts(kv_heads: int, head_dim: int):
    # 16 elements of padding a key keep the lanes of one LDS read in different banks.
    padding = [[head_dim, 16]]
    elems = _RATIO * kv_heads * head_dim
    return dict(
        SMEM=gl.PaddedSharedLayout.with_identity_for(
            padding, [_TILE_BLOCKS, elems], [1, 0]
        ),
        TOKEN_SMEM=gl.PaddedSharedLayout.with_identity_for(
            padding, [_TILE_BLOCKS * _RATIO, kv_heads, head_dim], [2, 1, 0]
        ),
        MMA=gl.amd.AMDWMMALayout(
            3, transposed=True, warp_bases=[], instr_shape=[16, 16, 32], rank=3
        ),
    )


@functools.lru_cache(maxsize=None)
def _num_cus(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def sparse_block_splits(rows: int, k_cache: torch.Tensor) -> int:
    """Splits of a row's blocks: a power of two, as many as the GPU holds at once."""
    row_bytes = rows * k_cache.element_size()
    splits = _MAX_SPLITS
    while splits > 1 and row_bytes * splits > _CU_PROGRAM_BYTES * _num_cus(
        k_cache.device.index
    ):
        splits //= 2
    return splits


def rows_for_every_block_split(k_cache: torch.Tensor) -> list[int]:
    """A number of rows for each number of splits ``sparse_block_splits`` can return."""
    programs = _CU_PROGRAM_BYTES * _num_cus(k_cache.device.index)
    programs //= k_cache.element_size()
    rows, splits = [programs // 2 + 1], 2
    while splits <= _MAX_SPLITS:
        rows.append(max(programs // splits, 1))
        splits *= 2
    return rows


def sparse_blocks_tdm_supported(q, k_cache, v_cache, req_to_token, blocks) -> bool:
    """The shapes, dtypes and layouts the kernel was built and checked for (the
    caller checks the GPU)."""
    num_q_heads, head_dim = q.shape[1:]
    pool_strides = (2 * head_dim, head_dim, 1)
    return (
        q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and req_to_token.dtype == blocks.dtype == torch.int32
        and head_dim == 256
        and k_cache.shape == v_cache.shape
        and k_cache.shape[1:] == (2, head_dim)
        and k_cache.stride() == v_cache.stride() == pool_strides
        and num_q_heads % 2 == 0
        and num_q_heads // 2 <= 16
        and blocks.shape[1] == 512
        and q.stride(2) == 1
        and req_to_token.stride(1) == 1
        and blocks.stride(1) == 1
        # int32 rows of the data mover, the one past the pool included.
        and k_cache.shape[0] // _RATIO < 2**31
    )


def launch_sparse_decode_blocks_tdm(
    q, k_cache, v_cache, req_to_token, row_req, blocks, seq_lens, scale, *, out, lse
):
    """Attend row ``r`` to its blocks ``blocks[r]`` (the ``min(seq_lens[r] // 4,
    512)`` valid ones first) and to its tokens past the last whole block. ``out`` is
    [rows, heads, head_dim] with ``lse`` None, or the normalized fp32 outputs of the
    splits [rows, heads, splits, head_dim] with their log2-sum-exp in ``lse``."""
    splits = 1 if lse is None else out.shape[2]
    _launch(
        (q.shape[0], splits),
        (q, k_cache, v_cache, req_to_token, row_req, blocks, seq_lens),
        scale,
        out,
        lse,
        block_topk=blocks.shape[1],
        prefill=False,
    )


def launch_sparse_prefill_blocks_tdm(
    q, k_cache, v_cache, slot_table, indices, cu_q, kv_lens, scale, *, max_q, out, lse
):
    """``sparse_gqa_paged_prefill_triton`` where every row of ``indices`` is what
    ``expand_qsa_block_indices`` writes for the row's position. ``out`` and ``lse``
    as in ``launch_sparse_decode_blocks_tdm``."""
    splits = 1 if lse is None else out.shape[2]
    _launch(
        (max_q, cu_q.shape[0] - 1, splits),
        (q, k_cache, v_cache, slot_table, cu_q, indices, kv_lens),
        scale,
        out,
        lse,
        block_topk=indices.shape[1] // _RATIO,
        prefill=True,
    )


def _launch(grid, tensors, scale, out, lse, *, block_topk: int, prefill: bool):
    q, k_cache, _, slot_table, _, selection, _ = tensors
    num_q_heads, head_dim = q.shape[1:]
    num_kv_heads = k_cache.shape[1]
    _sparse_blocks_tdm_kernel[grid](
        *tensors,
        out,
        lse,
        scale,
        k_cache.shape[0] // _RATIO,
        slot_table.shape[0],
        q.stride(0),
        q.stride(1),
        slot_table.stride(0),
        selection.stride(0),
        out.stride(0),
        out.stride(1),
        0 if lse is None else out.stride(2),
        0 if lse is None else lse.stride(0),
        0 if lse is None else lse.stride(1),
        KV_HEADS=num_kv_heads,
        GROUP_SIZE=num_q_heads // num_kv_heads,
        HEAD_DIM=head_dim,
        RATIO=_RATIO,
        TILE_BLOCKS=_TILE_BLOCKS,
        BLOCK_TOPK=block_topk,
        SPLITS=1 if lse is None else out.shape[2],
        PREFILL=prefill,
        num_warps=1,
        **_layouts(num_kv_heads, head_dim),
    )

"""Refresh the three DSA draft steps of a fixed D=5 NEXTN graph."""

import triton
import triton.language as tl


@triton.jit
def _write_step(
    row,
    columns,
    gathered,
    seq_len,
    active_batch,
    pages,
    seq_lens,
    cache_lens,
    blocks,
    real_pages,
    pool_pages,
    query_ends,
    key_lens,
    tail_lens,
    BLOCK_WIDTH: tl.constexpr,
    REAL_WIDTH: tl.constexpr,
    POOL_WIDTH: tl.constexpr,
):
    tl.store(seq_lens + row, seq_len)
    tl.store(cache_lens + row, seq_len)
    tl.store(query_ends + row, tl.minimum(row + 1, active_batch))
    tl.store(key_lens + row, seq_len >> 2)
    tl.store(tail_lens + row, seq_len & 3)
    tl.store(
        blocks + row * BLOCK_WIDTH + columns,
        tl.where(columns < pages, gathered, 0),
        mask=columns < BLOCK_WIDTH,
    )
    real = real_pages + row * REAL_WIDTH + columns
    copy = (columns < pages) & (columns < REAL_WIDTH)
    pooled = (
        ((columns & 3) == 0) & (columns < REAL_WIDTH) & ((columns >> 2) < POOL_WIDTH)
    )
    previous = tl.load(real, mask=pooled & ~copy, other=0)
    tl.store(real, gathered, mask=copy)
    tl.store(
        pool_pages + row * POOL_WIDTH + (columns >> 2),
        tl.where(copy, gathered, previous) >> 2,
        mask=pooled,
    )


@triton.jit(do_not_specialize=["base_max_len", "active_batch"])
def _refresh(
    slots,
    seq_lens,
    slot_table,
    base_max_len,
    active_batch,
    seq0,
    cache0,
    block0,
    real0,
    pool0,
    q0,
    key0,
    tail0,
    seq1,
    cache1,
    block1,
    real1,
    pool1,
    q1,
    key1,
    tail1,
    seq2,
    cache2,
    block2,
    real2,
    pool2,
    q2,
    key2,
    tail2,
    TABLE_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    REAL_WIDTH: tl.constexpr,
    POOL_WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE)
    slot = tl.load(slots + row).to(tl.int64)
    raw_len = tl.load(seq_lens + row)
    pages0 = (tl.minimum(base_max_len + 1, TABLE_WIDTH) + 127) >> 7
    pages1 = (tl.minimum(base_max_len + 2, TABLE_WIDTH) + 127) >> 7
    pages2 = (tl.minimum(base_max_len + 3, TABLE_WIDTH) + 127) >> 7
    gathered = (
        tl.load(
            slot_table + slot * TABLE_STRIDE + columns * 128,
            mask=columns < pages2,
            other=0,
        ).to(tl.int32)
        >> 7
    )
    _write_step(
        row,
        columns,
        gathered,
        raw_len + 1,
        active_batch,
        pages0,
        seq0,
        cache0,
        block0,
        real0,
        pool0,
        q0,
        key0,
        tail0,
        BLOCK_WIDTH,
        REAL_WIDTH,
        POOL_WIDTH,
    )
    _write_step(
        row,
        columns,
        gathered,
        raw_len + 2,
        active_batch,
        pages1,
        seq1,
        cache1,
        block1,
        real1,
        pool1,
        q1,
        key1,
        tail1,
        BLOCK_WIDTH,
        REAL_WIDTH,
        POOL_WIDTH,
    )
    _write_step(
        row,
        columns,
        gathered,
        raw_len + 3,
        active_batch,
        pages2,
        seq2,
        cache2,
        block2,
        real2,
        pool2,
        q2,
        key2,
        tail2,
        BLOCK_WIDTH,
        REAL_WIDTH,
        POOL_WIDTH,
    )


def destination_buffers(metadata):
    return (
        metadata.seq_lens,
        metadata.cache_lens_int32,
        metadata.block_tables,
        metadata.real_page_table,
        metadata.pool_page_table,
        metadata.pool_query_ends,
        metadata.pool_key_lens,
        metadata.pool_tail_lens,
    )


def refresh_draft_metadata(
    buffers, slots, seq_lens, token_table, base_max_len, active_batch
):
    _, _, block, real, pool, *_ = buffers[0]
    block_width, real_width, pool_width = block.shape[1], real.shape[1], pool.shape[1]
    _refresh[(slots.numel(),)](
        slots,
        seq_lens,
        token_table,
        base_max_len,
        active_batch,
        *buffers[0],
        *buffers[1],
        *buffers[2],
        token_table.stride(0),
        token_table.shape[1],
        block_width,
        real_width,
        pool_width,
        triton.next_power_of_2(max(block_width, real_width)),
    )

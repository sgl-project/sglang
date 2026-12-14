"""Refresh the DSA metadata for all draft forwards in a NEXTN graph."""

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
    buffers,
    BLOCK_WIDTH: tl.constexpr,
    REAL_WIDTH: tl.constexpr,
    POOL_WIDTH: tl.constexpr,
    POOL_RATIO: tl.constexpr,
):
    (
        seq_lens,
        cache_lens,
        blocks,
        real_pages,
        pool_pages,
        query_ends,
        key_lens,
        tail_lens,
    ) = buffers
    tl.store(seq_lens + row, seq_len)
    tl.store(cache_lens + row, seq_len)
    tl.store(query_ends + row, tl.minimum(row + 1, active_batch))
    tl.store(key_lens + row, seq_len // POOL_RATIO)
    tl.store(tail_lens + row, seq_len % POOL_RATIO)
    tl.store(
        blocks + row * BLOCK_WIDTH + columns,
        tl.where(columns < pages, gathered, 0),
        mask=columns < BLOCK_WIDTH,
    )
    real = real_pages + row * REAL_WIDTH + columns
    copy = (columns < pages) & (columns < REAL_WIDTH)
    pooled = (
        ((columns % POOL_RATIO) == 0)
        & (columns < REAL_WIDTH)
        & ((columns // POOL_RATIO) < POOL_WIDTH)
    )
    previous = tl.load(real, mask=pooled & ~copy, other=0)
    tl.store(real, gathered, mask=copy)
    tl.store(
        pool_pages + row * POOL_WIDTH + (columns // POOL_RATIO),
        tl.where(copy, gathered, previous) // POOL_RATIO,
        mask=pooled,
    )


@triton.jit(do_not_specialize=["base_max_len", "active_batch"])
def _refresh(
    slots,
    seq_lens,
    slot_table,
    base_max_len,
    active_batch,
    step_buffers,
    TABLE_STRIDE: tl.constexpr,
    TABLE_WIDTH: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
    REAL_WIDTH: tl.constexpr,
    POOL_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    POOL_RATIO: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE)
    slot = tl.load(slots + row).to(tl.int64)
    raw_len = tl.load(seq_lens + row)
    # The tuple holds the addresses bound at capture. Its arity is known
    # at compile time, so each graph depth gets one unrolled kernel.
    max_pages = (
        tl.minimum(base_max_len + len(step_buffers), TABLE_WIDTH) + PAGE_SIZE - 1
    ) // PAGE_SIZE
    gathered = (
        tl.load(
            slot_table + slot * TABLE_STRIDE + columns * PAGE_SIZE,
            mask=columns < max_pages,
            other=0,
        ).to(tl.int32)
        // PAGE_SIZE
    )
    for step in tl.static_range(len(step_buffers)):
        offset = step + 1
        pages = (
            tl.minimum(base_max_len + offset, TABLE_WIDTH) + PAGE_SIZE - 1
        ) // PAGE_SIZE
        _write_step(
            row,
            columns,
            gathered,
            raw_len + offset,
            active_batch,
            pages,
            step_buffers[step],
            BLOCK_WIDTH,
            REAL_WIDTH,
            POOL_WIDTH,
            POOL_RATIO,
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
    buffers,
    slots,
    seq_lens,
    token_table,
    base_max_len,
    active_batch,
    page_size,
    pool_ratio,
):
    _, _, block, real, pool, *_ = buffers[0]
    block_width, real_width, pool_width = block.shape[1], real.shape[1], pool.shape[1]
    _refresh[(slots.numel(),)](
        slots,
        seq_lens,
        token_table,
        base_max_len,
        active_batch,
        buffers,
        token_table.stride(0),
        token_table.shape[1],
        block_width,
        real_width,
        pool_width,
        page_size,
        pool_ratio,
        triton.next_power_of_2(max(block_width, real_width)),
    )

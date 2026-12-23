"""Device kernels for QSA graph replay metadata.

Compressed addressing is pure arithmetic over the page-aligned full-KV cache:
a group's compressed slot is any of its raw slots floor-divided by the compress ratio,
so per-row graph buffers are rebuilt from request lengths and ``req_to_token`` alone;
accept-dependent speculative lengths never need the host.

Decode and target verify build row layout and compressed metadata in one kernel.
Draft extend first builds its variable-length row layout, then derives metadata
from those rows. Multi-step draft builds metadata for all steps in one launch.
The launchers refresh graph buffers on device before replay.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_graph_layout_kernel(
    # Request-level inputs.
    seq_lens_ptr,  # [bs] base lengths
    req_pool_ptr,  # [bs] request pool slots
    extend_lens_ptr,  # [bs] per-request extend lengths (draft extend)
    # Row layout buffers (graph persistent state).
    row_seq_lens_ptr,
    row_prefix_lens_ptr,
    row_req_pool_ptr,
    bs,
    num_tokens,
    num_padding,
):
    pid = tl.program_id(0)

    real_reqs = bs - num_padding
    if pid == bs:
        # Tail program: dummy rows for the static capacity past the real layout.
        row_start = 0
        for j in range(real_reqs):
            row_start += tl.load(extend_lens_ptr + j)
        for row in range(row_start, num_tokens):
            tl.store(row_seq_lens_ptr + row, 1)
            tl.store(row_prefix_lens_ptr + row, 0)
            # Request slot 0 is never allocated: inert for ring stores and
            # in-bounds for every row read.
            tl.store(row_req_pool_ptr + row, 0)
        return

    eff = 0
    offset = 0
    for j in range(bs):
        e_j = tl.where(j < real_reqs, tl.load(extend_lens_ptr + j), 0)
        offset += tl.where(j < pid, e_j, 0)
        eff = tl.where(j == pid, e_j, eff)
    base = tl.load(seq_lens_ptr + pid).to(tl.int32)
    req = tl.load(req_pool_ptr + pid).to(tl.int64)
    prefix = tl.maximum(base - eff, 0)
    limit = base
    for j in range(eff):
        row = offset + j
        seq_len = tl.minimum(prefix + 1 + j, limit)
        tl.store(row_seq_lens_ptr + row, seq_len)
        tl.store(row_prefix_lens_ptr + row, prefix)
        tl.store(row_req_pool_ptr + row, req.to(tl.int32))


@triton.jit
def _qsa_graph_row_metadata_kernel(
    # Row layout buffers (filled by the layout kernel).
    row_seq_lens_ptr,
    row_req_pool_ptr,
    # Graph output buffers.
    compressed_lens_ptr,
    write_locs_ptr,
    write_owner_ptr,
    page_table_ptr,
    block_positions_ptr,
    logical_positions_ptr,
    state_slots_ptr,
    ring_locs_ptr,
    # Pool state.
    req_to_token_ptr,
    req_to_token_row_stride,
    max_pages,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
    COMPRESSED_PAGE: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    RANK: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    seq_lens_ptr,
    req_pool_ptr,
    row_prefix_lens_ptr,
    bs,
    num_padding,
    extend_len,
    seq_offset,
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    if MODE == 0 or MODE == 1:
        req_row = row if MODE == 0 else row // extend_len
        real = req_row < bs - num_padding
        base = tl.load(seq_lens_ptr + req_row, real, other=0).to(tl.int32)
        req = tl.load(req_pool_ptr + req_row, real, other=0).to(tl.int64)
        if MODE == 0:
            seq_len = tl.where(real, base + seq_offset, 1)
            prefix = tl.maximum(seq_len - 1, 0)
        else:
            seq_len = tl.where(real, base + row % extend_len + 1, 1)
            prefix = tl.where(real, base, 0)
        if tl.program_id(1) == 0:
            tl.store(row_seq_lens_ptr + row, seq_len)
            tl.store(row_req_pool_ptr + row, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + row, prefix)
    else:
        seq_len = tl.load(row_seq_lens_ptr + row).to(tl.int32)
        req = tl.load(row_req_pool_ptr + row).to(tl.int64)
    token_row = req * req_to_token_row_stride
    compressed = seq_len // RATIO
    if tl.program_id(1) == 0:
        current = tl.maximum(seq_len - 1, 0)
        last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)

        # The page-aligned allocator keeps each compression group inside one page.
        boundary = (seq_len > 0) & (seq_len % RATIO == 0)
        global_write = last_loc // RATIO
        global_write_page = global_write // COMPRESSED_PAGE
        write_owner = boundary & (global_write_page % WORLD_SIZE == RANK)
        local_write = (
            global_write_page // WORLD_SIZE * COMPRESSED_PAGE
            + global_write % COMPRESSED_PAGE
        )
        tl.store(write_locs_ptr + row, tl.where(write_owner, local_write, 0))
        tl.store(write_owner_ptr + row, write_owner)

        tl.store(logical_positions_ptr + row, current)
        tl.store(state_slots_ptr + row, req * RING + (current % RING).to(tl.int64))
        ring_base = row.to(tl.int64) * RATIO
        for k in tl.static_range(RATIO):
            member = tl.maximum(current - (RATIO - 1 - k), 0)
            slot = req * RING + (member % RING).to(tl.int64)
            tl.store(ring_locs_ptr + ring_base + k, slot.to(tl.int32))

    # Page-table entries are the request's FULL-KV page ids, read from the
    # page-aligned req_to_token row; the scoring kernels turn them into
    # compressed slots as page_id * (FULL_PAGE // RATIO) + block_in_page.
    table_row = page_table_ptr + row.to(tl.int64) * max_pages
    offs = tl.arange(0, PAGE_BLOCK)
    row_width_pages = req_to_token_row_stride // FULL_PAGE
    visible_pages = tl.cdiv(compressed, COMPRESSED_PAGE)
    if WORLD_SIZE == 1:
        idx = tl.program_id(1) * PAGE_BLOCK + offs
        # Grouped target verification shares the full request page table
        # across its rows; per-row compressed lengths enforce visibility.
        valid = idx < tl.minimum(max_pages, row_width_pages)
        loc = tl.load(
            req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0
        )
        tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)
        if tl.program_id(1) == 0:
            tl.store(compressed_lens_ptr + row, compressed)
    else:
        positions_row = (
            block_positions_ptr + row.to(tl.int64) * max_pages * COMPRESSED_PAGE
        )
        local_page_count = 0
        local_block_count = 0
        for p0 in range(0, visible_pages, PAGE_BLOCK):
            idx = p0 + offs
            valid = idx < tl.minimum(
                visible_pages, tl.minimum(max_pages, row_width_pages)
            )
            loc = tl.load(
                req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0
            )
            global_page = tl.maximum(loc // FULL_PAGE, 0)
            owner = valid & (global_page % WORLD_SIZE == RANK)
            owner_i = owner.to(tl.int32)
            local_indices = local_page_count + tl.cumsum(owner_i, axis=0) - 1
            tl.store(table_row + local_indices, global_page // WORLD_SIZE, mask=owner)
            blocks = tl.minimum(
                tl.maximum(compressed - idx * COMPRESSED_PAGE, 0), COMPRESSED_PAGE
            )
            for k in tl.static_range(COMPRESSED_PAGE):
                block_valid = owner & (k < blocks)
                tl.store(
                    positions_row + local_indices * COMPRESSED_PAGE + k,
                    tl.where(block_valid, idx * COMPRESSED_PAGE + k, -1),
                    mask=owner,
                )
            local_page_count += tl.sum(owner_i, axis=0)
            local_block_count += tl.sum(tl.where(owner, blocks, 0), axis=0)
        tl.store(compressed_lens_ptr + row, local_block_count)


def supports_graph_metadata_kernels(pool, device) -> bool:
    """Whether the device kernel can read this pool's paged layout."""

    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    return torch.device(device).type in ("cuda", "npu") and isinstance(
        pool, QSATokenToKVPool
    )


def launch_graph_metadata(
    *,
    mode,
    bs,
    num_rows,
    seq_lens,
    req_pool_indices,
    extend_lens,
    extend_len,
    num_padding,
    metadata,
    req_to_token,
    pool,
    seq_offset=0,
) -> None:

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    row_seq_lens = metadata.sequence_lengths
    row_req_pool = metadata.row_req_pool_indices
    row_prefix_lens = indexer.graph_prefix_lengths
    compressed_sharding = getattr(pool, "qsa_compressed_sharding", None)

    if mode == 2:
        _qsa_graph_layout_kernel[(bs + 1,)](
            seq_lens,
            req_pool_indices,
            (
                extend_lens
                if extend_lens is not None
                else row_seq_lens  # unused dummy pointer
            ),
            row_seq_lens,
            row_prefix_lens,
            row_req_pool,
            bs,
            num_rows,
            num_padding,
            num_warps=1,
        )
    world_size = (
        compressed_sharding.world_size if compressed_sharding is not None else 1
    )
    _qsa_graph_row_metadata_kernel[
        (num_rows, triton.cdiv(max_pages, 128) if world_size == 1 else 1)
    ](
        row_seq_lens,
        row_req_pool,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.write_owner_mask,
        indexer.graph_compressed_page_table,
        indexer.decode_block_positions,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        req_to_token,
        req_to_token.stride(0),
        max_pages,
        RATIO=indexer.compress_ratio,
        RING=pool.qsa_ring_size,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        COMPRESSED_PAGE=pool.qsa_compressed_page_size,
        WORLD_SIZE=world_size,
        RANK=(compressed_sharding.rank if compressed_sharding is not None else 0),
        PAGE_BLOCK=128,
        seq_lens_ptr=seq_lens,
        req_pool_ptr=req_pool_indices,
        row_prefix_lens_ptr=row_prefix_lens,
        bs=bs,
        num_padding=num_padding,
        extend_len=extend_len,
        seq_offset=seq_offset,
        MODE=mode,
        num_warps=1,
    )


@triton.jit
def _qsa_draft_graph_metadata_kernel(
    buffers,
    seq_lens,
    req_pool,
    req_to_token,
    row_stride,
    bs,
    num_padding,
    MAX_PAGES: tl.constexpr,
    RATIO: tl.constexpr,
    RING: tl.constexpr,
    FULL_PAGE: tl.constexpr,
    COMPRESSED_PAGE: tl.constexpr,
    WORLD_SIZE: tl.constexpr,
    RANK: tl.constexpr,
):
    for step in tl.static_range(len(buffers)):
        if tl.program_id(2) == step:
            buf = buffers[step]
            _qsa_graph_row_metadata_kernel(
                buf[0],
                buf[1],
                buf[2],
                buf[3],
                buf[4],
                buf[5],
                buf[6],
                buf[7],
                buf[8],
                buf[9],
                req_to_token,
                row_stride,
                MAX_PAGES,
                RATIO,
                RING,
                FULL_PAGE,
                COMPRESSED_PAGE,
                WORLD_SIZE,
                RANK,
                128,
                seq_lens,
                req_pool,
                buf[10],
                bs,
                num_padding,
                extend_len=0,
                seq_offset=step + 1,
                MODE=0,
            )


def prepare_draft_graph_metadata(metadata, req_to_token, pool):
    compressed_sharding = getattr(pool, "qsa_compressed_sharding", None)
    buffers = tuple(
        (
            m.sequence_lengths,
            m.row_req_pool_indices,
            m.indexer_metadata.graph_compressed_lengths,
            m.indexer_metadata.graph_write_locs,
            m.indexer_metadata.write_owner_mask,
            m.indexer_metadata.graph_compressed_page_table,
            m.indexer_metadata.decode_block_positions,
            m.indexer_metadata.decode_logical_positions,
            m.indexer_metadata.pending_ring_slots,
            m.indexer_metadata.graph_ring_group_locs,
            m.indexer_metadata.graph_prefix_lengths,
        )
        for m in metadata
    )
    return (
        buffers,
        req_to_token,
        req_to_token.stride(0),
        metadata[0].indexer_metadata.graph_compressed_page_table.shape[1],
        pool.qsa_compress_ratio,
        pool.qsa_ring_size,
        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,
        pool.qsa_compressed_page_size,
        (compressed_sharding.world_size if compressed_sharding is not None else 1),
        (compressed_sharding.rank if compressed_sharding is not None else 0),
    )


def launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, num_padding):
    (
        buffers,
        req_to_token,
        row_stride,
        max_pages,
        ratio,
        ring,
        full_page,
        compressed_page,
        world_size,
        rank,
    ) = args
    if bs == 0:
        return
    _qsa_draft_graph_metadata_kernel[
        (bs, triton.cdiv(max_pages, 128) if world_size == 1 else 1, len(buffers))
    ](
        buffers,
        seq_lens,
        req_pool_indices,
        req_to_token,
        row_stride,
        bs,
        max(0, min(int(num_padding or 0), bs)),
        max_pages,
        ratio,
        ring,
        full_page,
        compressed_page,
        world_size,
        rank,
        num_warps=1,
    )

"""GPU builders for QSA CUDA-graph replay metadata.

Compressed addressing is pure arithmetic over the page-aligned full-KV cache:
a group's compressed slot is any of its raw slots floor-divided by the compress ratio,
so per-row graph buffers are rebuilt from request lengths and ``req_to_token`` alone;
accept-dependent speculative lengths never need the host.

Decode and target verify build row layout and compressed metadata in one kernel.
Small compact draft batches derive request ownership and metadata together.
Other draft batches stage the variable-length row layout separately.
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
    page_table_ptr,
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
    PAGE_BLOCK: tl.constexpr,
    seq_lens_ptr,
    req_pool_ptr,
    row_prefix_lens_ptr,
    bs,
    num_padding,
    extend_len,
    seq_offset,
    MODE: tl.constexpr,
    extend_lens_ptr=None,
    faults_ptr=None,
    slot_rows: tl.constexpr = 0,
    slot_columns: tl.constexpr = 0,
    pool_slots: tl.constexpr = 0,
):
    row = tl.program_id(0)
    if MODE == 3:
        # Small draft batches only. Each row finds its owner directly from this
        # replay's lengths. Empty intervals and graph padding have no owner.
        request = tl.arange(0, 8)
        widths = tl.load(extend_lens_ptr + request, request < bs - num_padding, 0).to(
            tl.int32
        )
        ends = tl.cumsum(widths, 0)
        starts = ends - widths
        owns = (row >= starts) & (row < ends)
        real = row < tl.sum(widths, 0)
        owner = tl.sum(tl.where(owns, request, 0), 0)
        width = tl.sum(tl.where(owns, widths, 0), 0)
        start = tl.sum(tl.where(owns, starts, 0), 0)
        base = tl.load(seq_lens_ptr + owner, real, other=0).to(tl.int32)
        req = tl.load(req_pool_ptr + owner, real, other=0).to(tl.int64)
        prefix = tl.maximum(base - width, 0)
        seq_len = tl.where(real, tl.minimum(prefix + 1 + row - start, base), 1)
        if tl.program_id(1) == 0:
            tl.store(row_seq_lens_ptr + row, seq_len)
            tl.store(row_req_pool_ptr + row, req.to(tl.int32))
            tl.store(row_prefix_lens_ptr + row, prefix)
    elif MODE == 0 or MODE == 1:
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
    if faults_ptr is not None:
        # Compact replay validates selected tokens in the attention graph.
        # Its indexer runs first, so keep invalid addresses on the sink row.
        bad = (req < 0) | (req >= slot_rows) | (seq_len < 1) | (seq_len > slot_columns)
        if bad & (tl.program_id(1) == 0):
            tl.atomic_or(
                faults_ptr + tl.where((req > 0) & (req < slot_rows), req, 0), 1
            )
            tl.store(row_req_pool_ptr + row, 0)
            tl.store(row_seq_lens_ptr + row, 1)
            tl.store(row_prefix_lens_ptr + row, 0)
        req = tl.where(bad, 0, req)
        seq_len = tl.where(bad, 1, seq_len)
    token_row = req * req_to_token_row_stride
    if tl.program_id(1) == 0:
        current = tl.maximum(seq_len - 1, 0)
        last_loc = tl.load(req_to_token_ptr + token_row + current).to(tl.int32)
        if faults_ptr is not None:
            if (req != 0) & ((last_loc < FULL_PAGE) | (last_loc >= pool_slots)):
                tl.atomic_or(faults_ptr + req, 1)
                last_loc = 0

        compressed = seq_len // RATIO
        tl.store(compressed_lens_ptr + row, compressed)

        # The page-aligned allocator keeps each compression group inside one page,
        # so last_loc // RATIO is the group's compressed slot; slot 0 is the padding slot.
        boundary = (seq_len > 0) & (seq_len % RATIO == 0)
        write_loc = tl.where(boundary, last_loc // RATIO, 0)
        tl.store(write_locs_ptr + row, write_loc)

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
    idx = tl.program_id(1) * PAGE_BLOCK + offs
    valid = idx < tl.minimum(max_pages, row_width_pages)
    if faults_ptr is not None:
        valid = (idx < max_pages) & (idx * FULL_PAGE < slot_columns)
    loc = tl.load(req_to_token_ptr + token_row + idx * FULL_PAGE, mask=valid, other=0)
    if faults_ptr is not None:
        visible = valid & (idx * FULL_PAGE < seq_len) & (req != 0)
        invalid = (loc < FULL_PAGE) | (loc >= pool_slots)
        if tl.max((visible & invalid).to(tl.int32), 0) != 0:
            tl.atomic_or(faults_ptr + req, 1)
        loc = tl.where(invalid, 0, loc)
        valid = idx < max_pages
    tl.store(table_row + idx, tl.maximum(loc // FULL_PAGE, 0), mask=valid)


def supports_graph_metadata_kernels(pool, device) -> bool:
    """Whether the CUDA fast path can serve this pool/device pair."""

    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    return torch.device(device).type == "cuda" and isinstance(pool, QSATokenToKVPool)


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
    combine_rows=False,
    primts_faults=None,
) -> None:

    indexer = metadata.indexer_metadata
    max_pages = indexer.graph_compressed_page_table.shape[1]
    row_seq_lens = metadata.sequence_lengths
    row_req_pool = metadata.row_req_pool_indices
    row_prefix_lens = indexer.graph_prefix_lengths

    fused = (
        combine_rows
        and mode == 2
        and 0 < bs <= 8
        and 0 < num_rows <= 16
        and extend_lens is not None
        and extend_lens.is_contiguous()
        and extend_lens.numel() >= bs
    )
    if mode == 2 and not fused:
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
    _qsa_graph_row_metadata_kernel[(num_rows, triton.cdiv(max_pages, 128))](
        row_seq_lens,
        row_req_pool,
        indexer.graph_compressed_lengths,
        indexer.graph_write_locs,
        indexer.graph_compressed_page_table,
        indexer.decode_logical_positions,
        indexer.pending_ring_slots,
        indexer.graph_ring_group_locs,
        req_to_token,
        req_to_token.stride(0),
        max_pages,
        RATIO=indexer.compress_ratio,
        RING=pool.qsa_ring_size,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
        PAGE_BLOCK=128,
        seq_lens_ptr=seq_lens,
        req_pool_ptr=req_pool_indices,
        row_prefix_lens_ptr=row_prefix_lens,
        bs=bs,
        num_padding=num_padding,
        extend_len=extend_len,
        seq_offset=seq_offset,
        MODE=3 if fused else mode,
        extend_lens_ptr=extend_lens if fused else None,
        faults_ptr=primts_faults,
        slot_rows=req_to_token.shape[0] if primts_faults is not None else 0,
        slot_columns=req_to_token.shape[1] if primts_faults is not None else 0,
        pool_slots=(
            pool.full_kv_pool.k_buffer[0].shape[0] if primts_faults is not None else 0
        ),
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
                req_to_token,
                row_stride,
                MAX_PAGES,
                RATIO,
                RING,
                FULL_PAGE,
                128,
                seq_lens,
                req_pool,
                buf[8],
                bs,
                num_padding,
                extend_len=0,
                seq_offset=step + 1,
                MODE=0,
            )


def prepare_draft_graph_metadata(metadata, req_to_token, pool):
    buffers = tuple(
        (
            m.sequence_lengths,
            m.row_req_pool_indices,
            m.indexer_metadata.graph_compressed_lengths,
            m.indexer_metadata.graph_write_locs,
            m.indexer_metadata.graph_compressed_page_table,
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
    )


def launch_draft_graph_metadata(args, seq_lens, req_pool_indices, bs, num_padding):
    buffers, req_to_token, row_stride, max_pages, ratio, ring, full_page = args
    if bs == 0:
        return
    _qsa_draft_graph_metadata_kernel[(bs, triton.cdiv(max_pages, 128), len(buffers))](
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
        num_warps=1,
    )

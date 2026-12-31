"""Pack MLA token indices and check them against FlashAttention's live page table."""

import triton
import triton.language as tl

from sglang.kernels.ops.kv_canary.consts import VIOLATION_FIELDS, FailReason

_PAGE_MISMATCH = tl.constexpr(int(FailReason.VERIFY_PAGE_MISMATCH))
_FIELDS = tl.constexpr(VIOLATION_FIELDS)


@triton.jit
def _report_page_error(ring, counter, capacity, slot, position, expected):
    # Share the saturating append cursor with canary_common.cuh::record_violation.
    limit = 2147483647
    index = tl.atomic_cas(counter, limit, limit)
    while (index >= 0) & (index < limit):
        prev = tl.atomic_cas(counter, index, index + 1)
        if prev == index:
            if index < capacity:
                row = ring + index.to(tl.int64) * _FIELDS
                tl.store(row, -1)  # The gather runs outside the HEAD/TAIL kernels.
                tl.store(row + 1, slot)
                tl.store(row + 2, position)
                tl.store(row + 3, -1)
                tl.store(row + 4, -1)
                tl.store(row + 5, 0)
                tl.store(row + 6, expected)
                tl.store(row + 7, _PAGE_MISMATCH)
            prev = limit
        index = prev


@triton.jit
def _gather_mla_pages(
    tokens,
    requests,
    starts,
    lengths,
    indptr,
    out,
    pages,
    token_stride,
    page_stride,
    num_slots,
    ring,
    counter,
    capacity,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0)
    request = tl.load(requests + lane).to(tl.int64)
    start = tl.load(starts + lane) if starts is not None else 0
    length = tl.load(lengths + lane)
    dst = tl.load(indptr + lane)
    for tile in range(tl.program_id(1), tl.cdiv(length, BLOCK), tl.num_programs(1)):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        live = offsets < length
        pos = start + offsets
        slots = tl.load(tokens + request * token_stride + pos, live, other=0)
        page = tl.load(
            pages + lane.to(tl.int64) * page_stride + pos // PAGE_SIZE, live, other=0
        ).to(tl.int64)
        expected = page * PAGE_SIZE + pos % PAGE_SIZE
        valid = (page > 0) & (expected < num_slots) & (slots == expected)
        # The violation is reported asynchronously. Never give the KV reader
        # an inconsistent ID, including one from an invalid page start.
        tl.store(out + dst + offsets, tl.where(valid & (request != 0), slots, 0), live)
        bad = live & (request != 0) & ~valid
        # Bound diagnostics to the first mismatch per tile, mask every bad row.
        if tl.max(bad.to(tl.int32), 0):
            first = tl.min(tl.where(bad, offsets, length), 0)
            actual = tl.sum(tl.where(offsets == first, slots.to(tl.int64), 0), 0)
            wanted = tl.sum(tl.where(offsets == first, expected, 0), 0)
            _report_page_error(ring, counter, capacity, actual, start + first, wanted)


def gather_mla_pages(
    tokens, requests, starts, lengths, indptr, out, pages, page_size, num_slots, log
):
    """Use the ordinary MHA output buffer for either a full sequence or one chunk."""
    bs = lengths.numel()
    if not bs or not out.numel():
        return
    # Split long prefixes across SMs even when a single request owns the batch.
    block = 512
    blocks = min(
        triton.cdiv(min(tokens.shape[1], out.numel()), block), triton.cdiv(512, bs)
    )
    _gather_mla_pages[(bs, blocks)](
        tokens,
        requests,
        starts,
        lengths,
        indptr,
        out,
        pages,
        tokens.stride(0),
        pages.stride(0),
        num_slots,
        log.violation_ring,
        log.violation_write_index,
        log.violation_ring.shape[0],
        PAGE_SIZE=page_size,
        BLOCK=block,
    )

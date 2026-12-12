"""Page validation and derived V scales for split FP4 QToken attention."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit
def _map_pages(
    slots,
    requests,
    written,
    pages,
    owners,
    invalid,
    request_stride: tl.constexpr,
    length_stride: tl.constexpr,
    check_only: tl.constexpr,
    slot_rows: tl.constexpr,
    slot_columns: tl.constexpr,
    slot_stride: tl.constexpr,
    width: tl.constexpr,
    nrows: tl.constexpr,
    pool_pages: tl.constexpr,
    offset: tl.constexpr,
):
    page, row = tl.program_id(0), tl.program_id(1)
    req = tl.load(requests + row * request_stride).to(tl.int64)
    end = tl.load(written + row * length_stride).to(tl.int64) + offset
    count = tl.minimum(64, tl.maximum(end - 64 * page, 0))
    entry = row * width + page
    # Row zero is scheduler padding. Check real dimensions before forming any
    # pointer into the slot table, including the aligned first token.
    if (
        (req < 0)
        | (req >= slot_rows)
        | (end < 0)
        | (end > slot_columns)
        | (end > width * 64)
    ):
        tl.atomic_or(invalid, 1)
        if not check_only:
            tl.store(pages + entry, 0)
        return
    if (count == 0) | (req == 0):
        if not check_only:
            tl.store(pages + entry, 0)
        return
    lane = tl.arange(0, 64)
    live = lane < count
    address = tl.load(slots + req * slot_stride + page * 64 + lane, live, 0).to(
        tl.int64
    )
    first = tl.min(tl.where(lane == 0, address, 0x7FFFFFFFFFFFFFFF), 0)
    physical = first // 64
    good = (
        (physical >= 0)
        & (physical < pool_pages)
        & (tl.min(((address == physical * 64 + lane) | ~live).to(tl.int32), 0) != 0)
    )
    if not good:
        tl.atomic_or(invalid, 1)
        if not check_only:
            tl.store(pages + entry, 0)
        return
    if check_only:
        return
    tl.store(pages + entry, physical)
    # The longest writer wins for a shared page, irrespective of request order.
    # The entry breaks ties, leaving exactly one publisher for this physical page.
    tl.atomic_max(owners + physical, count * (width * nrows) + entry)


@triton.jit
def _swizzle_visible(
    v_scale,
    derived,
    table,
    owners,
    live_lengths,
    width: tl.constexpr,
    nrows: tl.constexpr,
    heads: tl.constexpr,
    offset: tl.constexpr,
):
    start, row, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    end = tl.minimum(width, tl.cdiv(tl.load(live_lengths + row) + offset, 64))
    if width <= 16:
        if start < end:
            _swizzle_page(
                v_scale, derived, table, owners, start, row, head, width, nrows, heads
            )
    else:
        for page in range(start, end, 16):
            _swizzle_page(
                v_scale, derived, table, owners, page, row, head, width, nrows, heads
            )


@triton.jit
def _swizzle_page(
    v_scale,
    derived,
    table,
    owners,
    page,
    row,
    head,
    width: tl.constexpr,
    nrows: tl.constexpr,
    heads: tl.constexpr,
):
    entry = row * width + page
    physical = tl.load(table + entry).to(tl.int64)
    winner = tl.load(owners + physical)
    if (winner != 0) & (entry == winner % (width * nrows)):
        extent = winner // (width * nrows)
        token = tl.arange(0, 64)
        group = tl.arange(0, 16)
        src = (((physical * 64 + token) * heads + head) * 16)[:, None] + group[None, :]
        value = tl.load(v_scale + src, (token < extent)[:, None], 0)
        # Four adjacent token lanes interleave within each scale group.
        dst = ((physical * heads + head) * 64 + (token // 4) * 4)[:, None] * 16
        tl.store(derived + dst + group[None, :] * 4 + (token % 4)[:, None], value)


@triton.jit
def _route_query_rows(
    row_slots,
    positions,
    requests,
    request_ids,
    safe_positions,
    missing,
    nrows: tl.constexpr,
    nrequests: tl.constexpr,
    row_stride: tl.constexpr,
    position_stride: tl.constexpr,
    block: tl.constexpr,
    request_block: tl.constexpr,
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    index = tl.arange(0, request_block)
    slot = tl.load(row_slots + row * row_stride, row < nrows, 0)
    keys = tl.load(requests + index, index < nrequests, 0)
    match = (slot[:, None] != 0) & (slot[:, None] == keys[None, :])
    rid = tl.min(tl.where(match, index[None, :], nrequests), axis=1)
    pad = rid == nrequests
    pos = tl.load(positions + row * position_stride, row < nrows, 0)
    tl.store(request_ids + row, rid, row < nrows)
    tl.store(safe_positions + row, tl.where(pad, 0, pos), row < nrows)
    tl.store(missing + row, pad, row < nrows)


@dataclass(eq=False)
class PageLayout:
    table: torch.Tensor
    table_with_padding: torch.Tensor
    owners: torch.Tensor
    invalid: torch.Tensor
    written: torch.Tensor
    requests: torch.Tensor
    offset: int
    paged_rows: tuple | None = None
    prefill_positions: torch.Tensor | None = None

    @classmethod
    def make(cls, slots, requests, written, width, pool_pages, offset=0):
        table_with_padding = torch.empty(
            (requests.numel() + 1, width), dtype=torch.int32, device=slots.device
        )
        # Speculative graphs can have dummy token rows even when all request rows are live.
        table_with_padding[-1].zero_()
        table = table_with_padding[:-1]
        owners = table.new_empty(pool_pages)
        result = cls(
            table,
            table_with_padding,
            owners,
            table.new_empty(1),
            torch.empty_like(written, memory_format=torch.contiguous_format),
            torch.empty_like(requests, memory_format=torch.contiguous_format),
            offset,
        )
        result.refresh(slots, requests, written, offset)
        return result

    @staticmethod
    def representable(slots, requests, written, width, pool_pages, offset):
        # Graph admission has no consumer for a page table or an owner plane.
        # Run the same full per-slot checks, then read the decision once.
        invalid = torch.zeros(1, dtype=torch.int32, device=slots.device)
        _map_pages[(width, requests.numel())](
            slots,
            requests,
            written,
            invalid,
            invalid,
            invalid,
            requests.stride(0),
            written.stride(0),
            True,
            slots.shape[0],
            slots.shape[1],
            slots.stride(0),
            width,
            requests.numel(),
            pool_pages,
            offset,
        )
        return not invalid.item()

    def prepare_paged_rows(self, slots, positions):
        self.paged_rows = self.route_paged_rows(slots, positions, self.paged_rows)

    def route_paged_rows(self, slots, positions, buffers=None):
        # Graph buckets retain these addresses. A standalone uncached call
        # can instead request fresh buffers for its current rows.
        if positions.shape != slots.shape or slots.ndim != 1:
            raise ValueError(
                "QSA request slots and positions must have one entry per query"
            )
        if buffers is None:
            buffers = (
                self.table.new_empty(slots.numel()),
                self.table.new_empty(slots.numel()),
                self.table.new_empty(slots.numel(), dtype=torch.bool),
            )
        elif buffers[0].numel() != slots.numel():
            raise ValueError("QSA graph query count differs from its captured bucket")
        _route_query_rows[(triton.cdiv(slots.numel(), 32),)](
            slots,
            positions,
            self.requests,
            *buffers,
            slots.numel(),
            self.requests.numel(),
            slots.stride(0),
            positions.stride(0),
            32,
            triton.next_power_of_2(self.requests.numel()),
        )

        return buffers

    def refresh(self, slots, requests, written, offset):
        self.written.copy_(written)
        self.requests.copy_(requests)
        self.offset = offset
        self.owners.zero_()
        self.invalid.zero_()
        rows, width = self.table.shape
        _map_pages[(width, rows)](
            slots,
            self.requests,
            self.written,
            self.table,
            self.owners,
            self.invalid,
            1,
            1,
            False,
            slots.shape[0],
            slots.shape[1],
            slots.stride(0),
            width,
            rows,
            self.owners.numel(),
            offset,
        )

    def fill_v_scales(self, canonical, scratch):
        rows, width = self.table.shape
        _swizzle_visible[(min(width, 16), rows, canonical.shape[1])](
            canonical,
            scratch,
            self.table,
            self.owners,
            self.written,
            width,
            rows,
            canonical.shape[1],
            self.offset,
        )

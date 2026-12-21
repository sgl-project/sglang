"""Validate an attention destination or fill it directly from protected rows.

Results contain one bounded descriptor per lane. Neither mode materializes
a side array of token IDs. Keep this path opt-in: unchecked readers continue
to use their normal fast builders. A direct check cannot protect loads
that occurred earlier in the native builder.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.physical_ids import (
    AddressSource,
    PreparedRead,
    ReadBinding,
)


@triton.jit
def _resolve(raw, token_map, n_units, valid, first, limit, MAP_UNIT: tl.constexpr):
    if token_map is not None:
        index = raw // MAP_UNIT
        first_index = first if MAP_UNIT == 1 else 1
        valid = valid & (index >= first_index) & (index < n_units)
        mapped = tl.load(token_map + tl.where(valid, index, 0), valid, 0).to(tl.int64)
        valid = valid & (mapped > 0) & (mapped <= (limit - 1) // MAP_UNIT)
        slot = tl.where(valid, mapped, 0) * MAP_UNIT + raw % MAP_UNIT
    else:
        slot = raw
    valid = valid & (slot >= first) & (slot < limit)
    return tl.where(valid, slot, -1)


# Optional pointers select the clipped path. Varying the draft step or
# window length must not compile another kernel for the same layout.
@triton.jit(do_not_specialize=["sink_size", "recent", "step", "window"])
def _checked_read(
    table,
    requests,
    starts,
    ends,
    ids,
    indptr,
    origins,
    lanes,
    projected,
    projected_ptr,
    projection_size,
    projection_lanes,
    producer_lanes,
    sink_size,
    recent,
    step,
    mapping,
    map_length,
    row_count,
    width,
    stride,
    n_lanes,
    size,
    row_stride,
    cols,
    first,
    limit,
    PAGE: tl.constexpr,
    MAP_UNIT: tl.constexpr,
    WINDOW_ORIGIN: tl.constexpr,
    BUILD: tl.constexpr,
    REQUIRE_PENDING: tl.constexpr,
    window,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    request = tl.load(requests + b).to(tl.int64)
    finish = tl.load(ends + b).to(tl.int64)
    start = tl.full((), 0, tl.int64)
    if starts is not None:
        start = tl.load(starts + b).to(tl.int64)
    elif window is not None:
        start = tl.maximum(0, finish - window)
    active = request != 0
    available = b < n_lanes
    origin = tl.full((), 0, tl.int64)
    if WINDOW_ORIGIN:
        origin = start
    if origins is not None:
        origin = tl.load(origins + b, available, 0).to(tl.int64)
    if indptr is not None:
        base = tl.load(indptr + b, available, 0).to(tl.int64)
        stop = tl.load(indptr + b + 1, available, 0).to(tl.int64)
    else:
        base = b * row_stride
        stop = base + cols
    shape_ok = (
        (start >= 0)
        & (start <= finish)
        & (finish <= width)
        & (origin >= 0)
        & (origin <= width)
        & (origin % PAGE == 0)
    )
    shape_ok = shape_ok & (
        (start == finish) | (available & (base >= 0) & (stop >= base) & (stop <= size))
    )
    req_ok = (request > 0) & (request < row_count)
    live = active & shape_ok & req_ok
    row = tl.where(live, request, 0) * stride
    complete = tl.full((), 9223372036854775807, tl.int64)
    error = tl.where(active & ~req_ok, 2, tl.where(active & ~shape_ok, 1, complete))
    if REQUIRE_PENDING:
        # The boundary pass must have invalidated this exact lane. A stale
        # success cannot stand in for a skipped pass on graph replay.
        armed = tl.load(lanes + b * 8 + 3) == -1
    begin = tl.where(live, start, 0)
    end = tl.where(live, finish, 0)
    if projected is not None:
        have_row = b < projection_lanes
        lo = tl.load(projected_ptr + b, have_row, 0).to(tl.int64)
        hi = tl.load(projected_ptr + b + 1, have_row, 0).to(tl.int64)
        prefix = tl.maximum(0, end - step)
        sink = tl.minimum(prefix, sink_size)
        recent_start = tl.maximum(sink, prefix - recent)
        valid_projection = (
            have_row
            & (lo >= 0)
            & (hi <= projection_size)
            & (hi - lo == sink + end - recent_start + 1)
        )
        # The final projected slot is the current draft write, outside
        # [begin, end). Validate it independently, including on step zero.
        valid_projection = valid_projection & (end >= step) & (end < width)
        error = tl.where(live & ~valid_projection, 6, error)
        # This producer covers the current batch, while the verifier
        # may scan a larger, zero-padded workspace.
        # Consume the handoff once per step. COMPLETE here would
        # mean the projection was skipped. Preserve real producer errors.
        handoff = producer_lanes + b * 8 + 3
        prior = tl.load(handoff, available, 1)
        ready = prior == -2 - step
        fault = tl.where((prior > 0) & (prior != complete), prior, 6)
        error = tl.where(live & ~ready, tl.minimum(error, fault), error)
        tl.store(handoff, tl.where(ready, -3 - step, fault), available)
        check_tail = live & valid_projection
        tail = tl.load(table + row + tl.where(check_tail, end, 0), check_tail, 0).to(
            tl.int64
        )
        slot = _resolve(tail, mapping, map_length, check_tail, first, limit, MAP_UNIT)
        actual_tail = tl.load(
            projected + tl.where(check_tail, hi - 1, 0), check_tail, 0
        ).to(tl.int64)
        tail_error = (end << 8) | tl.where(slot < 0, 3, 6)
        bad_tail = check_tail & ((slot < 0) | (slot != actual_tail))
        error = tl.where(bad_tail, tl.minimum(error, tail_error), error)
    out = lanes + b * 8
    count = tl.full((), 0, tl.int64)
    for i in range(0, tl.cdiv(end - begin, BLOCK)):
        p = begin + i * BLOCK + tl.arange(0, BLOCK)
        mask = p < end
        raw = tl.load(table + row + p, mask, 0).to(tl.int64)
        expected = _resolve(raw, mapping, map_length, mask, first, limit, MAP_UNIT)
        local = p - origin
        index = base + local // PAGE
        covered = (local >= 0) & (index >= base) & (index < stop)
        reason = tl.where(expected < 0, 3, 0)
        reason = tl.where(~covered & (reason == 0), 5, reason)
        access = mask & covered
        safe_index = tl.where(access, index, 0)
        if BUILD:
            entry = expected // PAGE
            if PAGE > 1:
                # Each token must project to the same block as the first
                # covered token, also on a partial starting page.
                anchor = tl.maximum(begin, p - p % PAGE)
                lead = tl.load(table + row + anchor, mask, 0).to(tl.int64)
                anchor_slot = _resolve(
                    lead,
                    mapping,
                    map_length,
                    mask,
                    first,
                    limit,
                    MAP_UNIT,
                )
                entry = tl.where(anchor_slot >= 0, anchor_slot // PAGE, -1)
            emit = access & ((p % PAGE == 0) | (p == begin))
            if ids.dtype.element_ty == tl.int32:
                entry = tl.where(entry <= 2147483647, entry, -1)
            tl.store(ids + safe_index, tl.maximum(entry, 0), emit)
        else:
            entry = tl.load(ids + safe_index, access, 0).to(tl.int64)
        # Division avoids overflowing a corrupted int64 page ID.
        mismatch = (entry != expected // PAGE) | (expected % PAGE != local % PAGE)
        reason = tl.where((reason == 0) & mismatch, 6, reason)
        if projected is not None:
            selected = mask & ((p < sink) | (p >= recent_start))
            addr = lo + tl.where(p < sink, p, sink + p - recent_start)
            actual = tl.load(
                projected + tl.where(selected & valid_projection, addr, 0),
                selected & valid_projection,
                0,
            ).to(tl.int64)
            bad = selected & (actual != expected)
            reason = tl.where((reason == 0) & bad, 6, reason)
        failures = tl.where(mask & (reason != 0), (p << 8) | reason, complete)
        first_issue = tl.min(failures, axis=0)
        error = tl.minimum(error, first_issue)
        # Only failing tiles compact their diagnostics. Each lane has
        # one producer, so results are ordered without atomics or a reset.
        if first_issue != complete:
            bad_entry = (failures != complete).to(tl.int64)
            rank = count + tl.cumsum(bad_entry, 0) - 1
            retain = (bad_entry != 0) & (rank < 3)
            tl.store(out + 5 + tl.where(retain, rank, 0), failures, retain)
            count += tl.sum(bad_entry, 0)
    tl.store(out + 4, count)
    tl.store(out, tl.where(live, base, 0))
    tl.store(out + 1, tl.where(live, origin, 0))
    tl.store(out + 2, tl.where(live, stop, 0))
    if REQUIRE_PENDING:
        # A missing store binding invalidates the entire write scan, even
        # if a lower-numbered read error occurred at position zero.
        error = tl.where(active & ~armed, 7, error)
    tl.store(out + 3, error)


def prepare_physical_read(
    *,
    source: AddressSource,
    binding: ReadBinding,
    status: torch.Tensor,
    table: torch.Tensor,
    requests: torch.Tensor,
    ends: torch.Tensor,
    starts: torch.Tensor | None = None,
    window: int = 0,
    build: bool = False,
    require_pending: bool = False,
) -> PreparedRead:
    """Enqueue validation of this use, including idle lanes on replay.

    The returned rows cover the full read. For a clipped draft, validate
    the actual attention selection against its complete producer too.
    """
    rows, draft = binding.rows, binding.draft
    projection = None
    if draft is not None:
        producer = draft.producer
        if (
            build
            or window
            or starts is not None
            or rows.ids.device != producer.rows.ids.device
            or producer.lanes.size(0) != producer.rows.lanes
            or producer.bounds != source.bounds
        ):
            raise ValueError("Invalid draft projection")
        projection, rows = rows, producer.rows
    b = source.bounds
    if window < 0 or (window and starts is not None):
        raise ValueError("Inconsistent request bounds")
    if (
        table.ndim != 2
        or table.stride(1) != 1
        or table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected token-major request rows")
    if rows.ids.untyped_storage().data_ptr() == table.untyped_storage().data_ptr():
        raise ValueError("A scheduler alias is not a stable read")
    batch = requests.numel()
    result = PreparedRead(rows, b, status)
    if status.size(0) != batch:
        raise ValueError("Mismatched lane capacity")
    for v in (requests, starts, ends):
        if v is not None and (
            v.shape != (batch,)
            or v.dtype not in (torch.int32, torch.int64)
            or not v.is_contiguous()
        ):
            raise ValueError("Invalid request selector or length")
    for v in (table, requests, starts, ends, source.mapping):
        if v is not None and v.device != rows.ids.device:
            raise ValueError("Cross-device physical input")
    if not batch:
        return result
    _checked_read[(batch,)](
        table,
        requests,
        starts,
        ends,
        rows.ids,
        rows.indptr,
        rows.origin,
        result.lanes,
        projection.ids if projection is not None else None,
        projection.indptr if projection is not None else None,
        projection.ids.numel() if projection is not None else 0,
        projection.lanes if projection is not None else 0,
        draft.producer.lanes if draft is not None else None,
        draft.sink if draft is not None else 0,
        draft.recent if draft is not None else 0,
        draft.step if draft is not None else 0,
        source.mapping,
        source.map_length,
        table.size(0),
        table.size(1),
        table.stride(0),
        rows.lanes,
        rows.flat().numel(),
        rows.ids.stride(0),
        rows.ids.size(-1),
        b.first,
        b.limit,
        rows.page_size,
        source.map_unit,
        binding.window_origin,
        build,
        require_pending,
        window or None,
        256,
        num_warps=4,
    )
    return result


@triton.jit(do_not_specialize=["window"])
def _bind_boundaries(
    table,
    requests,
    ends,
    starts,
    previous,
    seeds,
    writes,
    actual,
    destinations,
    pending,
    projection,
    pointers,
    projection_size,
    projection_lanes,
    n,
    mapping,
    map_length,
    row_count,
    width,
    stride,
    first,
    limit,
    batch,
    MAP_UNIT: tl.constexpr,
    window,
    BLOCK: tl.constexpr,
):
    # A predecessor before the surviving window is allowed to be evicted.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if tl.program_id(0) * BLOCK < batch:
        if pending is not None:
            # Reset status and count in the existing launch. Samples are
            # unreadable until the validator publishes a fresh count.
            tl.store(pending + i * 8 + 3, -1, i < batch)
            tl.store(pending + i * 8 + 4, 0, i < batch)
        req = tl.load(requests + i, i < batch, 0).to(tl.int64)
        end = tl.load(ends + i, i < batch, 0).to(tl.int64)
        good = (req > 0) & (req < row_count) & (end >= 0) & (end <= width)
        start = tl.full((BLOCK,), 0, tl.int64)
        prev = tl.full((BLOCK,), -1, tl.int64)
        if window is not None:
            start = tl.where(good, tl.maximum(0, end - window), 0)
            need = start > 0
            addr = tl.where(need, req, 0) * stride + tl.where(need, start - 1, 0)
            raw = tl.load(table + addr, need, 0).to(tl.int64)
            slot = _resolve(raw, mapping, map_length, need, first, limit, MAP_UNIT)
            prev = tl.where(need, tl.maximum(slot, 0), -1)
        need_seed = good & (end > 0)
        address = tl.where(need_seed, req, 0) * stride + tl.where(need_seed, end - 1, 0)
        raw_seed = tl.load(table + address, need_seed, 0).to(tl.int64)
        seed = _resolve(
            raw_seed,
            mapping,
            map_length,
            need_seed,
            first,
            limit,
            MAP_UNIT,
        )
        tl.store(
            seeds + i, tl.where(need_seed, tl.where(seed < 0, -2, seed), -1), i < batch
        )
        tl.store(starts + i, start, i < batch)
        tl.store(previous + i, prev, i < batch)
    if tl.program_id(0) * BLOCK < n:
        raw = tl.load(writes + i, i < n, 0).to(tl.int64)
        slot = _resolve(raw, mapping, map_length, i < n, first, limit, MAP_UNIT)
        if actual is not None:
            bound = tl.load(actual + i, i < n, 0).to(tl.int64)
            slot = tl.where(bound == slot, bound, -1)
        if projection is not None:
            # A top-1 draft appends exactly one current write per lane.
            # Check the actual last address, even with an empty prefix.
            lane = (i < n) & (i < projection_lanes)
            lo = tl.load(pointers + i, lane, 0).to(tl.int64)
            hi = tl.load(pointers + i + 1, lane, 0).to(tl.int64)
            valid = lane & (lo >= 0) & (hi > lo) & (hi <= projection_size)
            dst = tl.load(projection + tl.where(valid, hi - 1, 0), valid, 0).to(
                tl.int64
            )
            slot = tl.where(valid & (dst == slot), slot, -1)
        tl.store(destinations + i, tl.where(slot >= 0, slot, -2), i < n)


def bind_physical_stores(
    *,
    source,
    table,
    requests,
    ends,
    window,
    starts,
    previous,
    seeds,
    writes,
    actual,
    destinations,
    projection=None,
    pending=None,
):
    """Snapshot only the write slice and the predecessor preceding each window."""
    batch = requests.numel()
    n = writes.numel()
    if (
        table.ndim != 2
        or table.stride(1) != 1
        or table.dtype not in (torch.int32, torch.int64)
        or (source.mapping is not None and source.mapping.device != table.device)
        or window < 0
    ):
        raise ValueError("Invalid physical write source")
    if pending is not None and (
        pending.shape != (batch, 8)
        or pending.device != table.device
        or pending.dtype != torch.int64
        or not pending.is_contiguous()
    ):
        raise ValueError("Invalid physical write status")
    if projection is not None and (
        projection.indptr is None or projection.ids.device != table.device
    ):
        raise ValueError("Expected a packed draft write on the same device")
    for x, length in (
        (starts, batch),
        (previous, batch),
        (seeds, batch),
        (requests, batch),
        (ends, batch),
        (writes, n),
        (destinations, n),
        (actual, n),
    ):
        if x is not None and (
            x.ndim != 1
            or x.numel() < length
            or x.device != table.device
            or x.dtype not in (torch.int32, torch.int64)
            or not x.is_contiguous()
        ):
            raise ValueError("Invalid physical write slice")
    if not max(n, batch):
        return
    b = source.bounds
    _bind_boundaries[(triton.cdiv(max(n, batch), 256),)](
        table,
        requests,
        ends,
        starts,
        previous,
        seeds,
        writes,
        actual,
        destinations,
        pending,
        projection.ids if projection is not None else None,
        projection.indptr if projection is not None else None,
        projection.ids.numel() if projection is not None else 0,
        projection.lanes if projection is not None else 0,
        n,
        source.mapping,
        source.map_length,
        table.size(0),
        table.size(1),
        table.stride(0),
        b.first,
        b.limit,
        batch,
        source.map_unit,
        window or None,
        256,
    )

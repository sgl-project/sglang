"""Retraction copies preserve every part of the plan's entries: a request's
token pages, its state slots and its request sub-pools' units.

On CUDA, when every band holds plain token entries (no whole-unit copy, no
DCP shard), a copy's shape is known on the host: neither the backup nor the
restore reads the device back or synchronizes it, and the backup gathers
into pinned memory, in fixed-size chunks. The backup runs on the forward
stream, behind the forward in flight and ahead of the next one, so the
schedule stream (and every host read queued on it) does not wait for that
forward, and whatever waits for the forward stream (a held receive's send, the
next step) waits for the copy too. Until the copy ends nothing may write a row
it reads:

- with no unprocessed forward, the current stream waits for the copy at once,
  ahead of every later reuse of the rows;
- otherwise pages freed while that forward is unprocessed pend until the copy
  ends as well as their forward (`ForwardSteps.copy_pending`), and once that
  forward is processed the current stream waits for the copy; the pages the
  copy reads are recorded as read by it (`Band.record_transfer`), so a
  compaction that moves one that stays live (a prefix the radix tree keeps, a
  row a session keeps) reuses its old place only after it.

The restore runs on the schedule stream after the copy and never writes the
sink: a row no longer bound is not restored."""

import math
from itertools import product
from typing import Dict, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.kvcache.copy_pages import scatter_rows
from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.mem_cache.kv.alloc.invariants import WINDOW_SEGMENT_RELEASED
from sglang.srt.mem_cache.kv.alloc.signals import StreamTransfer
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.invariants import expect, resolve_level


class BandSnapshot(msgspec.Struct, kw_only=True):
    positions: torch.Tensor
    # A synchronized copy's entries.
    entries: Optional[torch.Tensor] = None
    # A fixed-shape copy's entries, in row chunks, and which ``positions``
    # were bound: the others copied the sink and restore into it.
    chunks: Tuple[torch.Tensor, ...] = ()
    bound: Optional[torch.Tensor] = None


class StorageSnapshot(msgspec.Struct, kw_only=True):
    bands: dict[str, BandSnapshot]
    # The end of a fixed-shape CUDA copy; a restore waits for it on the device.
    copied: Optional[torch.cuda.Event] = None


def _physical(band, indices, *, by_unit):
    indices = indices.to(torch.int64).reshape(-1)
    return band.ids.translate(indices) if by_unit else band.ids.translate_write(indices)


def _whole_pages(indices, page_size):
    """Every token id of the pages ``indices`` touch, page by page in order."""
    pages = torch.unique_consecutive(indices.reshape(-1) // page_size)
    slots = torch.arange(page_size, dtype=indices.dtype, device=indices.device)
    return (pages[:, None] * page_size + slots).reshape(-1)


def _band_ids(allocator, band, indices, state_indices, request_row):
    """The ids ``band`` names the request's entries by, and whether they are
    units (a state slot, a request row) rather than token ids."""
    if band.sub_pool_name == allocator.roles.state:
        return state_indices, True
    if band.sub_pool_name in allocator.roles.requests:
        if request_row is None:
            return None, True
        # A fill, not a pageable host-to-device copy, which would block the host.
        return (
            torch.full((1,), int(request_row), dtype=torch.int64, device=band.device),
            True,
        )
    if allocator.arena.band(band.sub_pool_name).copies_whole_units:
        # The page's per-page parts sit past its tokens' rows.
        return _whole_pages(indices, band.page_size), False
    return indices, False


# Retraction runs under memory pressure; a temporary never exceeds this bound.
# This is a workspace policy, independent of token counts and entry geometry.
_COPY_CHUNK_BYTES = 16 << 20


def _copy_tiles(shape, element_size):
    remaining = max(1, _COPY_CHUNK_BYTES // element_size)
    steps = [1] * len(shape)
    for axis in reversed(range(len(shape))):
        steps[axis] = max(1, min(shape[axis], remaining))
        remaining = max(1, remaining // steps[axis])
    for starts in product(*(range(0, n, step) for n, step in zip(shape, steps))):
        yield tuple(
            slice(start, min(start + step, n))
            for start, step, n in zip(starts, steps, shape)
        )


def _gather_to_cpu(tensor, rows, row_axis):
    shape = list(tensor.shape)
    shape[row_axis] = rows.numel()
    result = torch.empty(shape, dtype=tensor.dtype, device="cpu")
    for tile in _copy_tiles(shape, tensor.element_size()):
        source = list(tile)
        source[row_axis] = slice(None)
        values = tensor[tuple(source)].index_select(row_axis, rows[tile[row_axis]])
        result[tile].copy_(values, non_blocking=True)
    return result


def _scatter_from_cpu(tensor, rows, values, value_rows, row_axis):
    shape = list(values.shape)
    shape[row_axis] = rows.numel()
    for tile in _copy_tiles(shape, tensor.element_size()):
        columns = list(tile)
        columns[row_axis] = slice(None)
        source = values[tuple(columns)].index_select(
            row_axis, value_rows[tile[row_axis]]
        )
        tensor[tuple(columns)].index_copy_(
            row_axis,
            rows[tile[row_axis]],
            source.to(tensor.device, non_blocking=True),
        )


def _gather_chunks(tensor, rows):
    """``tensor[rows]`` in pinned host memory, in chunks of at most
    `_COPY_CHUNK_BYTES` (a row at least), queued on the current stream. The caching host
    allocator rounds a pinned block up to a power of two: chunks keep a
    copy's pinned memory near its size, and serve later copies of any size."""
    per = max(
        1, _COPY_CHUNK_BYTES // (math.prod(tensor.shape[1:]) * tensor.element_size())
    )
    chunks = []
    for start in range(0, rows.numel(), per):
        part = rows[start : start + per]
        chunk = torch.empty(
            (part.numel(), *tensor.shape[1:]),
            dtype=tensor.dtype,
            device="cpu",
            pin_memory=True,
        )
        chunk.copy_(tensor.index_select(0, part), non_blocking=True)
        chunks.append(chunk)
    return tuple(chunks)


def _scatter_chunks(tensor, rows, chunks):
    """``tensor[rows[i]] = row i of chunks`` where ``rows[i] > 0``, without a
    host copy or a write to the sink."""
    start = 0
    for chunk in chunks:
        end = start + chunk.shape[0]
        scatter_rows(
            tensor, rows[start:end], chunk.to(tensor.device, non_blocking=True)
        )
        start = end


def _copies_fixed_shape(allocator) -> bool:
    arena = allocator.arena
    # A DCP shard holds every dcp_size-th row of a request: a fixed-shape copy
    # would copy the sink for the others.
    sharded = get_parallel().attn_dcp_size > 1 and any(
        band.shards_under_dcp for band in allocator.members
    )
    return not sharded and not any(
        arena.band(band.sub_pool_name).copies_whole_units for band in allocator.members
    )


def _page_starts(lo, hi, count, page, device):
    """The indices into ``[0, lo) + [hi, count)``, laid end to end, of each
    segment's first row and of its rows that begin a page."""
    first = torch.arange(0, lo, page, device=device)
    if hi >= count:
        return first
    begin = min(-(-(hi + 1) // page) * page, count)
    later = torch.arange(begin, count, page, device=device)
    return torch.cat([first, torch.full((1,), lo, device=device), later + (lo - hi)])


def copy_to_cpu(
    allocator,
    indices,
    *,
    state_indices,
    request_row,
    released: Optional[Dict[str, Tuple[int, int]]] = None,
):
    """``released`` maps a window sub-pool to the [lo, hi) positions of
    ``indices`` it already gave back, which a fixed-shape copy skips."""
    device = torch.device(allocator.device)
    if device.type != "cuda" or not _copies_fixed_shape(allocator):
        return _copy_to_cpu_synchronized(
            allocator, indices, state_indices=state_indices, request_row=request_row
        )
    plans = []
    for band in allocator.members:
        ids, by_unit = _band_ids(allocator, band, indices, state_indices, request_row)
        if ids is None:
            continue
        ids = ids.reshape(-1)
        count = ids.numel()
        span = None if released is None else released.get(band.sub_pool_name)
        lo = hi = count
        if span is not None:
            lo = min(span[0], count)
            hi = max(lo, min(span[1], count))
        if lo == hi:
            positions = torch.arange(count, device=ids.device)
            kept = ids
        else:
            positions = torch.cat(
                [
                    torch.arange(lo, device=ids.device),
                    torch.arange(hi, count, device=ids.device),
                ]
            )
            kept = torch.cat([ids[:lo], ids[hi:]])
            if resolve_level() >= InvariantCheckLevel.WARN:
                expect(
                    WINDOW_SEGMENT_RELEASED,
                    _physical(band, ids[lo:hi], by_unit=by_unit) <= 0,
                    msg="a retraction copy skips rows the window still holds",
                )
        physical = _physical(band, kept, by_unit=by_unit)
        # A read of a token names its page: one row a page names them all.
        read = physical
        if not by_unit and band.pool_page_size > 1:
            read = physical[
                _page_starts(lo, hi, count, band.pool_page_size, physical.device)
            ]
        plans.append((band, positions, physical, read))
    stream = torch.cuda.current_stream(device)
    # Without a forward stream, forwards run on this stream.
    copy_stream = allocator.full_attn_allocator.forward_stream or stream
    if copy_stream.cuda_stream != stream.cuda_stream:
        copy_stream.wait_stream(stream)
    steps = allocator.forward_steps
    key = None if steps is None else steps.pending_key()
    # The forward in flight still writes the request's newest entries.
    if key is not None and key[1] is not None:
        copy_stream.wait_event(key[1])
    # Made on the schedule stream, which reads them at the restore.
    bound = [physical > 0 for _, _, physical, _ in plans]
    bands = {}
    copied = torch.cuda.Event()
    try:
        with torch.cuda.stream(copy_stream):
            for (band, positions, physical, _), rows_bound in zip(plans, bound):
                physical.record_stream(copy_stream)
                bands[band.sub_pool_name] = BandSnapshot(
                    positions=positions,
                    bound=rows_bound,
                    chunks=_gather_chunks(
                        allocator.arena.entries(band.sub_pool_name), physical
                    ),
                )
            copied.record(copy_stream)
    except BaseException:
        # The caller frees the rows the gathers already queued still read.
        copy_stream.synchronize()
        raise
    if key is None:
        # Pages freed now are free at once: what writes them next follows the
        # current stream.
        stream.wait_event(copied)
        return StorageSnapshot(bands=bands, copied=copied)
    for band, _, _, read in plans:
        band.record_transfer(
            StreamTransfer(copied), read, writes=False, unit_tokens=1, copy=False
        )
    steps.copy_pending(copied)
    return StorageSnapshot(bands=bands, copied=copied)


def _copy_to_cpu_synchronized(allocator, indices, *, state_indices, request_row):
    current_platform.synchronize()
    bands = {}
    for band in allocator.members:
        ids, by_unit = _band_ids(allocator, band, indices, state_indices, request_row)
        if ids is None:
            continue
        ids = ids.reshape(-1)
        physical = _physical(band, ids, by_unit=by_unit)
        positions = torch.nonzero(physical > 0, as_tuple=True)[0]
        snapshot = BandSnapshot(
            positions=positions.cpu(),
            entries=_gather_to_cpu(
                allocator.arena.entries(band.sub_pool_name), physical[positions], 0
            ),
        )
        bands[band.sub_pool_name] = snapshot
    current_platform.synchronize()
    return StorageSnapshot(bands=bands)


def restore_from_cpu(allocator, snapshot, indices, *, state_indices, request_row):
    if snapshot.copied is None:
        _restore_from_cpu_synchronized(
            allocator,
            snapshot,
            indices,
            state_indices=state_indices,
            request_row=request_row,
        )
        return
    torch.cuda.current_stream(torch.device(allocator.device)).wait_event(
        snapshot.copied
    )
    for band in allocator.members:
        saved = snapshot.bands.get(band.sub_pool_name)
        if saved is None:
            continue
        ids, by_unit = _band_ids(allocator, band, indices, state_indices, request_row)
        if ids is None:
            raise ValueError(f"restoring {band.sub_pool_name!r} requires its new ids")
        physical = _physical(band, ids, by_unit=by_unit)
        # A row unbound when copied, or no longer bound (a window may retain
        # less history by restore time), is not restored.
        _scatter_chunks(
            allocator.arena.entries(band.sub_pool_name),
            torch.where(saved.bound, physical[saved.positions], 0),
            saved.chunks,
        )


def _restore_from_cpu_synchronized(
    allocator, snapshot, indices, *, state_indices, request_row
):
    current_platform.synchronize()
    for band in allocator.members:
        saved = snapshot.bands.get(band.sub_pool_name)
        if saved is None:
            continue
        ids, by_unit = _band_ids(allocator, band, indices, state_indices, request_row)
        if ids is None:
            raise ValueError(f"restoring {band.sub_pool_name!r} requires its new ids")
        physical = _physical(band, ids, by_unit=by_unit)
        positions = saved.positions.to(device=physical.device)
        destinations = physical[positions]
        valid = destinations > 0
        # A window may retain less history by restore time. Only its still-bound
        # entries are restored; another band's bytes must never be addressed.
        _scatter_from_cpu(
            allocator.arena.entries(band.sub_pool_name),
            destinations[valid],
            saved.entries,
            torch.nonzero(valid.cpu(), as_tuple=True)[0],
            0,
        )
    current_platform.synchronize()

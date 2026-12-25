"""Build physical FlashMLA slots for a block-noncausal DSpark window."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl


class DraftSWAReplay(NamedTuple):
    positions: torch.Tensor
    final_seq_lens: torch.Tensor | None
    actual_seq_lengths_kv: torch.Tensor
    swa_loc: torch.Tensor
    cycle_state: torch.Tensor | None
    live_requests: int


@triton.jit
def _build_draft_swa_slots(
    seq_lens,
    req_pool_indices,
    valid_from,
    page_table,
    slots_out,
    lengths_out,
    batch_size,
    page_row_stride,
    num_pages,
    positions,
    final_seq_lens,
    actual_kv,
    swa_loc,
    cycle_state,
    WINDOW: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SPARSE_WIDTH: tl.constexpr,
    RING_SIZE: tl.constexpr,
):
    query = tl.program_id(0)
    request = query // DRAFT_WIDTH
    live = request < batch_size
    columns = tl.arange(0, SPARSE_WIDTH)
    prefix_len = tl.load(seq_lens + request, mask=live, other=0).to(tl.int32)
    start = tl.maximum(prefix_len - WINDOW, 0)
    if positions is not None:
        # The fixed graph bucket includes padded requests. Slot lookup below
        # still uses the live prefix only, but these buffers cover the bucket.
        request_slot = tl.load(req_pool_indices + request).to(tl.int64)
        pos = tl.load(positions + query).to(tl.int64)
        tl.store(swa_loc + query, request_slot * RING_SIZE + pos % RING_SIZE)
        if query % DRAFT_WIDTH == 0:
            if final_seq_lens is None:
                # Raw graph inputs may contain arbitrary padded-row lengths.
                # prefix_len was masked by live_requests above; derive the same
                # int32 live/final values as the eager zero/cast/add chain.
                live_len = prefix_len
                final_len = live_len + DRAFT_WIDTH
            else:
                final_len = tl.load(final_seq_lens + request).to(tl.int32)
                live_len = tl.load(seq_lens + request).to(tl.int32)
            tl.store(
                actual_kv + request,
                tl.maximum(tl.where(live_len > 0, final_len, live_len), 1),
            )
            if cycle_state is not None:
                tl.store(cycle_state + request, request_slot.to(tl.int32))
    if RING_SIZE or valid_from is not None:
        pool_slot = tl.load(req_pool_indices + request, mask=live, other=0)
    if valid_from is not None:
        start = tl.maximum(
            start, tl.load(valid_from + pool_slot, mask=live, other=0).to(tl.int32)
        )
    window_len = tl.maximum(prefix_len - start, 0)
    length = tl.where(prefix_len > 0, window_len + DRAFT_WIDTH, 0)

    # Every query in the draft block sees the same prefix window and block.
    position = tl.where(
        columns < window_len, start + columns, prefix_len + columns - window_len
    )
    valid = columns < length
    if RING_SIZE:
        # Positions are nonnegative. Bound them in tokens without translating
        # them to logical pages, then wrap within the selected request's ring.
        valid &= position < num_pages * PAGE_SIZE
        slot = pool_slot.to(tl.int32) * RING_SIZE + position % RING_SIZE
        physical = tl.where(valid & (pool_slot >= 0), slot, -1)
    else:
        logical_page = position // PAGE_SIZE
        page = tl.load(
            page_table + request * page_row_stride + logical_page,
            mask=valid & (logical_page < num_pages),
            other=-1,
        )
        physical = tl.where(page >= 0, page * PAGE_SIZE + position % PAGE_SIZE, -1)
    tl.store(slots_out + query * SPARSE_WIDTH + columns, physical)
    tl.store(lengths_out + query, length)


def build_draft_swa_slots(
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    valid_from: torch.Tensor | None,
    page_table: torch.Tensor,
    slots_out: torch.Tensor,
    lengths_out: torch.Tensor,
    *,
    window: int,
    draft_width: int,
    page_size: int,
    ring_size: int = 0,
    replay: DraftSWAReplay | None = None,
) -> None:
    """Fill [queries, 1, sparse_width] slots and [queries, 1] lengths in place.

    The graph bucket owns both output buffers. The live sequence lengths exclude
    request padding. Extra query rows get zero length and only -1 slots.
    With a direct ring, only the captured page capacity is needed from the
    table. Otherwise the kernel reads the per-request physical pages.
    The SWA-only replay can also refresh the bucket's KV lengths, write
    locations and optional cycle bank in the same launch. In that case
    seq_lens and req_pool_indices cover the full bucket, and live_requests
    records the live prefix consumed by the physical-slot lookup.
    If replay.final_seq_lens is None, derive final lengths inside the kernel
    from the raw sequence lengths and draft_width, masking padded requests.
    """
    if slots_out.shape[0] == 0:
        return
    _build_draft_swa_slots[(slots_out.shape[0],)](
        seq_lens,
        req_pool_indices,
        valid_from,
        None if ring_size else page_table,
        slots_out,
        lengths_out,
        seq_lens.numel() if replay is None else replay.live_requests,
        0 if ring_size else page_table.stride(0),
        page_table.shape[1],
        None if replay is None else replay.positions,
        None if replay is None else replay.final_seq_lens,
        None if replay is None else replay.actual_seq_lengths_kv,
        None if replay is None else replay.swa_loc,
        None if replay is None else replay.cycle_state,
        window,
        draft_width,
        page_size,
        slots_out.shape[-1],
        ring_size,
    )

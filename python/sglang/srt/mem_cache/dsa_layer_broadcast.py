"""Batch-local page selection for layer-split DSA owner broadcasts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import torch


@dataclass(frozen=True)
class DSALayerBroadcastPlan:
    # Physical *allocation* pages, before KPool's index-page compression.
    page_indices: torch.Tensor


def build_layer_broadcast_plan(
    token_table: torch.Tensor, seq_lens: Sequence[int], page_size: int
) -> DSALayerBroadcastPlan:
    """Include prefix and newly allocated pages, excluding padded table columns.

    CP ranks have the same global request table. Sorted unique pages therefore
    give every owner/receiver the same wire order, including shared prefixes and
    fragmented allocations. Build once outside capture, not once per layer.
    """
    if page_size <= 0 or len(seq_lens) != token_table.shape[0]:
        raise ValueError("Invalid DSA layer broadcast page geometry")
    page_starts = []
    for row, length in enumerate(seq_lens):
        length = int(length)
        if not 0 <= length <= token_table.shape[1]:
            raise ValueError("DSA layer broadcast length exceeds the token table")
        if length:
            page_starts.append(token_table[row, :length:page_size])
    # Divide after concatenation to avoid one CUDA kernel launch per request.
    indices = (
        torch.unique((torch.cat(page_starts) // page_size).to(torch.int64), sorted=True)
        if page_starts
        else torch.empty(0, dtype=torch.int64, device=token_table.device)
    )
    return DSALayerBroadcastPlan(indices)


def broadcast_layer_pages(
    target: torch.Tensor,
    source: torch.Tensor | None,
    plan: DSALayerBroadcastPlan,
    *,
    rows_per_page: int,
    broadcast: Callable[[torch.Tensor], None],
    max_payload_bytes: int = 16 * 1024 * 1024,
) -> None:
    """Pack/broadcast/scatter live pages while preserving physical KV addresses.

    Only the owner supplies ``source``. One bounded payload is reused across
    chunks, so a long prompt does not allocate another full-layer scratch pool.
    KV uses allocation-page token rows; compressed index storage already has
    one row per allocation page and uses rows_per_page=1.
    """
    indices = plan.page_indices
    if indices.numel() == 0:
        return
    target_pages = target.view(target.shape[0] // rows_per_page, -1)
    source_pages = source.view_as(target_pages) if source is not None else None
    bytes_per_page = target_pages.shape[1] * target.element_size()
    chunk_pages = min(indices.numel(), max(1, max_payload_bytes // bytes_per_page))
    payload = target.new_empty((chunk_pages, target_pages.shape[1]))
    for start in range(0, indices.numel(), chunk_pages):
        selected = indices[start : start + chunk_pages]
        chunk = payload[: selected.numel()]
        if source_pages is not None:
            torch.index_select(source_pages, 0, selected, out=chunk)
        broadcast(chunk)
        target_pages.index_copy_(0, selected, chunk)
    if indices.is_cuda:
        # The plan is allocated during metadata preparation, but KV prefetch
        # can consume it on a side stream after the metadata object is replaced.
        indices.record_stream(torch.cuda.current_stream(indices.device))

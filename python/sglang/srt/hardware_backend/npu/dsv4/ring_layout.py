"""Per-request ring addressing and reusable page tables for NPU SWA storage."""

from typing import Optional

import torch


def ring_req_positions(req, positions):
    """Flatten request slots and positions, repeating each slot for its token rows."""
    req = req.reshape(-1).to(torch.int64)
    positions = positions.reshape(-1).to(torch.int64)
    if req.numel() != positions.numel():
        req = torch.repeat_interleave(req, positions.numel() // req.numel())
    return req, positions


def identity_page_table(num_rows: int, width: int, device) -> torch.Tensor:
    """Flat workspace page table mapping logical page p to physical page p."""
    cols = max(1, int(width))
    return (
        torch.arange(cols, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(int(num_rows), cols)
        .contiguous()
    )


def _ring_page_pattern(ring_pages: int, width: int, device) -> torch.Tensor:
    return torch.arange(width, dtype=torch.int32, device=device) % ring_pages


def ring_row_loc(slots, positions, capacity: int) -> torch.Tensor:
    """Physical row of a request slot's ring for logical ``positions``."""
    slots = torch.as_tensor(slots, dtype=torch.int64)
    positions = torch.as_tensor(positions, dtype=torch.int64)
    return slots * capacity + positions % capacity


def ring_page_table(
    slots: torch.Tensor,
    ring_pages: int,
    *,
    pattern: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fixed [bs, ring_pages] page table mapping ring page p to slot * ring_pages + p."""
    req = slots.reshape(-1).to(torch.int32)
    width = int(ring_pages)
    if pattern is None:
        pattern = torch.arange(width, dtype=torch.int32, device=req.device)
    if out is not None:
        return torch.add(pattern[None, :], req[:, None], alpha=width, out=out)
    return req[:, None] * width + pattern[None, :]


class RingPageTableCache:
    """Map logical page p to slot * ring_pages + p % ring_pages.
    Reuse table storage, doubling capacity when the required width grows."""

    def __init__(self) -> None:
        self._tables: dict[tuple, torch.Tensor] = {}
        self._patterns: dict[tuple, torch.Tensor] = {}

    def table(
        self,
        *,
        req_pool_indices: torch.Tensor,
        ring_pages: int,
        logical_pages: int,
    ) -> torch.Tensor:
        req = req_pool_indices.reshape(-1)
        device = req.device
        ring_pages = int(ring_pages)
        key = (int(req.numel()), ring_pages, device)
        table = self._tables.get(key)
        if table is None or table.shape[1] < logical_pages:
            width = (
                int(logical_pages)
                if table is None
                else max(int(logical_pages), 2 * table.shape[1])
            )
            table = torch.empty((key[0], width), dtype=torch.int32, device=device)
            self._tables[key] = table
        pattern = self._patterns.get((ring_pages, table.shape[1], device))
        if pattern is None:
            pattern = _ring_page_pattern(ring_pages, table.shape[1], device)
            self._patterns[(ring_pages, table.shape[1], device)] = pattern
        # table[i, q] = req_i * ring_pages + q % ring_pages, scaled in place: no
        # base vector allocation, and the contiguous rewrite beats a strided slice.
        if req.dtype != torch.int32:
            req = req.to(torch.int32)
        table.copy_(req[:, None])
        table.mul_(ring_pages)
        table.add_(pattern)
        # The cache doubles its width; callers copy this into a graph buffer
        # sized for the live table, so expose only the valid columns.
        return table[:, : int(logical_pages)]

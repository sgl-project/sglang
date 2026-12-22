"""Per-request ring addressing and page tables for NPU SWA storage."""

from typing import Optional

import torch


def ring_req_positions(req, positions):
    """Flatten request slots and positions, repeating each slot for its token rows."""
    req = req.reshape(-1).to(torch.int64)
    positions = positions.reshape(-1).to(torch.int64)
    if req.numel() != positions.numel():
        req = torch.repeat_interleave(req, positions.numel() // req.numel())
    return req, positions


def ring_row_loc(slots, positions, capacity: int) -> torch.Tensor:
    """Physical row of a request slot's ring for logical ``positions``."""
    slots = torch.as_tensor(slots, dtype=torch.int64)
    positions = torch.as_tensor(positions, dtype=torch.int64)
    return slots * capacity + positions % capacity


def identity_page_table(num_rows: int, width: int, device) -> torch.Tensor:
    """Flat workspace page table mapping logical page p to physical page p."""
    cols = max(1, int(width))
    return (
        torch.arange(cols, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(int(num_rows), cols)
        .contiguous()
    )


def ring_page_table(
    slots: torch.Tensor,
    ring_pages: int,
    *,
    pattern: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fixed [bs, ring_pages] page table mapping ring page p to slot * ring_pages + p."""
    req = slots.reshape(-1).to(torch.int32)
    width = int(ring_pages)
    if pattern is None:
        pattern = torch.arange(width, dtype=torch.int32, device=req.device)
    return req[:, None] * width + pattern[None, :]

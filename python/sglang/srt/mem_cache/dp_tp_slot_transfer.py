"""Convert token slot lists to per-subpool page lists for KV transfer."""

from __future__ import annotations

from typing import List, Sequence

__all__ = ["SlotTransferError", "pages_of_slot_list"]


class SlotTransferError(ValueError):
    """Invalid slot or page list."""


def pages_of_slot_list(slots: Sequence[int], page_size: int) -> List[int]:
    """Convert token slots to page ids in token order, coalescing repeats.

    Sub-pools use different page sizes, so callers must convert per sub-pool.
    """
    if page_size <= 0:
        raise SlotTransferError(f"page_size must be positive, got {page_size}")
    pages: List[int] = []
    for slot in slots:
        page = int(slot) // page_size
        if not pages or pages[-1] != page:
            pages.append(page)
    return pages

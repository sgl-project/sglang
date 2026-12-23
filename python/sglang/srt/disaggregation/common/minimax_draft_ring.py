"""MiniMax M3.1 DSpark ring transport, independent of the target page table.

PP3 owns all draft heads. Decode owns one contiguous quarter per TP rank.
Transfer the 33 physical pages in slot order. The request floor travels as a
separate REQUEST_ROW, so neither side has to read it back from the GPU.
"""

from __future__ import annotations

from typing import Sequence

PAGE_SIZE = 128
PAGES_PER_SLOT = 33
HEAD_BYTES = 128  # FP8, head_dim=128
WIRE_KEY = "minimax-m31-fp8-ring-4096-p128x33"


def ring_pages(rows: Sequence[int]) -> range:
    """Convert exactly one request's ring rows to physical page IDs."""
    span = PAGE_SIZE * PAGES_PER_SLOT
    if len(rows) != span:
        raise ValueError(f"Expected {span} DSpark ring rows, got {len(rows)}")
    start = int(rows[0])
    # The first page is reserved for sink writes and is never transferred.
    if start < PAGE_SIZE or (start - PAGE_SIZE) % span:
        raise ValueError("Invalid DSpark ring slot or row order")
    if hasattr(rows, "dtype"):
        # Vectorize the common ZMQ ndarray path.
        import numpy as np

        ordered = np.array_equal(rows, np.arange(start, start + span, dtype=np.int64))
    else:
        ordered = all(row == start + i for i, row in enumerate(rows))
    if not ordered:
        raise ValueError("DSpark ring rows must be one contiguous slot")
    first = start // PAGE_SIZE
    return range(first, first + PAGES_PER_SLOT)


def ring_head_slice(
    *,
    src_heads: int,
    dst_rank: int,
    dst_tp: int,
    src_item_lens: Sequence[int],
    dst_item_lens: Sequence[int],
    dst_ptrs: Sequence[int],
) -> tuple[int, int]:
    """Validate every K and V stride before DMA. Lengths are per token."""
    if dst_tp != 4 or src_heads <= 0 or src_heads % dst_tp or dst_rank < 0:
        raise ValueError("DSpark ring requires a TP1 to TP4 head split")
    count = src_heads // dst_tp
    entries = len(src_item_lens)
    if (
        not entries
        or entries % 2
        or len(dst_ptrs) != entries
        or len(dst_item_lens) != entries
        or any(ptr <= 0 for ptr in dst_ptrs)
        or any(n != src_heads * HEAD_BYTES for n in src_item_lens)
        or any(n != count * HEAD_BYTES for n in dst_item_lens)
    ):
        raise ValueError("Invalid DSpark ring K/V buffer count, address or stride")
    return (dst_rank % dst_tp) * count, count

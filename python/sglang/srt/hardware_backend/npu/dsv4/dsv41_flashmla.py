"""Eager compressed KV planning for Ascend V4.1 FlashMLA prefill."""

import torch


def compact_kv_plan(
    *,
    topk: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    query_lens: list[int],
    kv_lens: list[int],
    page_size: int,
    num_pages: int,
) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Resolve request-local top-k to physical slots without mutating QLI output."""
    rows, width = topk.shape
    device = topk.device
    # Padded queries past the last request must never select a page.
    boundaries = torch.tensor(query_lens, device=device, dtype=torch.int32).cumsum(0)
    req = torch.bucketize(torch.arange(rows, device=device), boundaries, right=True)
    live = req < len(query_lens)
    req = req.clamp_max(len(query_lens) - 1)
    limits = torch.tensor(kv_lens, device=device, dtype=torch.int32)[req]
    valid = live[:, None] & (
        torch.arange(width, device=device) < lengths.reshape(-1, 1)
    )
    valid &= (topk >= 0) & (topk < limits[:, None])
    logical = torch.where(valid, topk, 0)
    block = page_table[req[:, None], logical // page_size].long()
    valid &= (block >= 0) & (block < num_pages)
    physical = block * page_size + logical % page_size
    # A high sentinel sorts last, so dropping it preserves every live inverse index.
    sentinel = num_pages * page_size
    slots, inverse = torch.unique(
        torch.where(valid, physical, sentinel), sorted=True, return_inverse=True
    )
    slots = slots[slots != sentinel].int()
    remapped = torch.where(valid, inverse, -1).int()
    return slots.numel(), _segments_from_sorted(slots, page_size), remapped


def _segments_from_sorted(selected: torch.Tensor, page_size: int) -> torch.Tensor:
    """Coalesce a sorted, unique, physical slot list into load segments.

    A segment cannot cross a page boundary, so runs break at page changes and
    at slot discontinuities. Each int32 row is [block, begin, end, dst] with
    dst addressing the compact destination list in ``selected`` order.
    """
    n = int(selected.numel())
    device = selected.device
    if n == 0:
        return torch.empty((0, 4), dtype=torch.int32, device=device)
    boundary = (selected[1:] != selected[:-1] + 1) | (
        selected[1:] // page_size != selected[:-1] // page_size
    )
    starts = torch.cat(
        (
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.nonzero(boundary, as_tuple=False).flatten() + 1,
        )
    )
    ends = torch.cat(
        (starts[1:], torch.full((1,), n, dtype=torch.int64, device=device))
    )
    source = selected[starts]
    offset = source % page_size
    return (
        torch.stack((source // page_size, offset, offset + ends - starts, starts), -1)
        .to(torch.int32)
        .contiguous()
    )

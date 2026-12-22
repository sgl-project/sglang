"""One-launch direct request-window layout for ROCm (decode / target-verify rows)."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _direct_window_layout_kernel(
    req_ptr,
    pos_ptr,
    floor_ptr,
    req_out_ptr,
    pos_out_ptr,
    write_loc_ptr,
    indices_ptr,
    lengths_ptr,
    capacity,
    HAS_FLOOR: tl.constexpr,
    WINDOW: tl.constexpr,
):
    row = tl.program_id(0)
    req = tl.load(req_ptr + row).to(tl.int64)
    pos = tl.load(pos_ptr + row).to(tl.int64)
    seen = pos - tl.arange(0, WINDOW).to(tl.int64)
    valid = seen >= 0
    if HAS_FLOOR:
        valid &= seen >= tl.load(floor_ptr + row).to(tl.int64)
    # valid rows have seen >= 0, where the C remainder equals torch's
    slot = req * capacity + seen % capacity
    tl.store(
        indices_ptr + row.to(tl.int64) * WINDOW + tl.arange(0, WINDOW),
        tl.where(valid, slot, -1).to(tl.int32),
    )
    tl.store(lengths_ptr + row, tl.sum(valid.to(tl.int32), axis=0))
    # torch's % takes the divisor's sign, so a padding row at position -1 lands on capacity - 1
    ring = pos % capacity
    ring = tl.where(ring < 0, ring + capacity, ring)
    tl.store(write_loc_ptr + row, (req * capacity + ring).to(tl.int32))
    tl.store(req_out_ptr + row, req)
    tl.store(pos_out_ptr + row, pos)


def direct_window_layout_hip(
    req: torch.Tensor,
    pos: torch.Tensor,
    *,
    capacity: int,
    window: int,
    floor: Optional[torch.Tensor] = None,
):
    """(req int64, pos int64, write_loc int32 [n], indices int32 [n, window], lengths int32 [n]) of
    dsv41_request_window.direct_window_layout in one launch."""
    assert req.dim() == pos.dim() == 1 and req.shape == pos.shape
    assert window & (window - 1) == 0, window
    req, pos = req.contiguous(), pos.contiguous()
    if floor is not None:
        floor = floor.contiguous()
        assert floor.shape == pos.shape
    n = pos.numel()
    dev = pos.device
    req_out = torch.empty(n, dtype=torch.int64, device=dev)
    pos_out = torch.empty(n, dtype=torch.int64, device=dev)
    write_loc = torch.empty(n, dtype=torch.int32, device=dev)
    indices = torch.empty((n, window), dtype=torch.int32, device=dev)
    lengths = torch.empty(n, dtype=torch.int32, device=dev)
    if n:
        _direct_window_layout_kernel[(n,)](
            req,
            pos,
            floor,
            req_out,
            pos_out,
            write_loc,
            indices,
            lengths,
            capacity,
            HAS_FLOOR=floor is not None,
            WINDOW=window,
            num_warps=2,
        )
    return req_out, pos_out, write_loc, indices, lengths

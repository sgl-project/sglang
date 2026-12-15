"""Retire QToken graph faults through the speculative result's existing host copy."""

import torch
import triton
import triton.language as tl


@triton.jit
def _retire_faults(
    status, requests, lengths, encoded, rows: tl.constexpr, capacity: tl.constexpr
):
    # Exactly one program drains the two graph roles on the forward stream.
    row = tl.arange(0, 16)
    active = row < rows
    rid = tl.load(requests + row, active, 0).to(tl.int64)
    valid = active & (rid > 0) & (rid < capacity)
    flag = tl.load(status + rid, valid, 1)
    global_error = tl.load(status)
    count = tl.load(lengths + row, active, 0)
    bad = (flag != 0) | (global_error != 0)
    tl.store(encoded + row, tl.where(bad, -count - 1, count), active)
    tl.debug_barrier()
    tl.store(status + rid, 0, valid)
    tl.store(status, 0)


def mark_copy_lengths(status, requests, lengths):
    """Encode errors in a private copy; the live MTP lengths are never mutated."""
    if (
        requests.ndim != 1
        or status.ndim != 1
        or not status.is_contiguous()
        or status.numel() == 0
        or status.dtype != torch.int32
        or requests.dtype not in (torch.int32, torch.int64)
        or lengths.dtype not in (torch.int32, torch.int64)
        or lengths.shape != requests.shape
        or not 0 < requests.numel() <= 16
        or not status.device == requests.device == lengths.device
    ):
        raise ValueError("unexpected speculative result shape")
    encoded = torch.empty_like(lengths, memory_format=torch.contiguous_format)
    _retire_faults[(1,)](
        status,
        requests.contiguous(),
        lengths.contiguous(),
        encoded,
        requests.numel(),
        status.numel(),
        num_warps=1,
    )
    return encoded

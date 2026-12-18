"""ROCm Triton kernel populating sliding-window KV indices from a per-request ring."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_TRITON_MAX_META_BS = 1024


@triton.jit
def _dspark_ring_window_meta_kernel(
    req_pool_indices_ptr,
    seq_lens_ptr,
    min_pos_ptr,
    min_pos_stride,
    indptr_ptr,
    kv_lens_ptr,
    starts_ptr,
    bs,
    sliding_window_size,
    BLOCK_BS: tl.constexpr,
):
    offs = tl.arange(0, BLOCK_BS)
    mask = offs < bs
    lens = tl.maximum(tl.load(seq_lens_ptr + offs, mask=mask, other=0).to(tl.int64), 0)
    slots = tl.load(req_pool_indices_ptr + offs, mask=mask, other=0).to(tl.int64)
    floors = tl.load(min_pos_ptr + slots * min_pos_stride, mask=mask, other=0).to(
        tl.int64
    )
    window = tl.full([1], sliding_window_size, dtype=tl.int64)
    starts = tl.maximum(tl.maximum(floors, lens - window), 0)
    kv_lens = tl.maximum(lens - starts, 0)
    tl.store(starts_ptr + offs, starts, mask=mask)
    tl.store(kv_lens_ptr + offs, kv_lens, mask=mask)
    prefix = tl.cumsum(tl.where(mask, kv_lens, 0).to(tl.int32), axis=0)
    tl.store(indptr_ptr + offs, tl.zeros([BLOCK_BS], dtype=tl.int32), mask=offs == 0)
    tl.store(indptr_ptr + 1 + offs, prefix, mask=mask)


@triton.jit
def _dspark_ring_window_kv_indices_kernel(
    req_pool_indices_ptr,
    starts_ptr,
    kv_lens_ptr,
    kv_indptr_ptr,
    out_indices_ptr,
    ROWS_PER_REQ: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    tile_idx = tl.program_id(1)
    kv_len = tl.load(kv_lens_ptr + req_idx)
    offs = tile_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < kv_len
    slot = tl.load(req_pool_indices_ptr + req_idx).to(tl.int64)
    start = tl.load(starts_ptr + req_idx).to(tl.int64)
    out_base = tl.load(kv_indptr_ptr + req_idx).to(tl.int64)
    pos = start + offs.to(tl.int64)
    ring_loc = 1 + slot * ROWS_PER_REQ + (pos % ROWS_PER_REQ)
    tl.store(out_indices_ptr + out_base + offs, ring_loc, mask=mask)


def _share_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    spans = []
    for t in (a, b):
        extent = 1 + sum((n - 1) * st for n, st in zip(t.shape, t.stride()))
        spans.append((t.data_ptr(), t.data_ptr() + extent * t.element_size()))
    (a_start, a_end), (b_start, b_end) = spans
    return a_start < b_end and b_start < a_end


def _validate_ring_window_args(
    *,
    min_pos: torch.Tensor,
    rows_per_req: int,
    dcp_size: int,
    window_kv_indptr: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
    sliding_window_size: int,
    window_kv_indices: Optional[torch.Tensor],
) -> None:
    if dcp_size != 1:
        raise ValueError(
            f"fill_dspark_ring_window_buffer_hip requires dcp_size == 1, got {dcp_size}"
        )
    if bs < 0:
        raise ValueError(f"fill_dspark_ring_window_buffer_hip needs bs >= 0, got {bs}")
    if sliding_window_size <= 0 or rows_per_req < sliding_window_size:
        raise ValueError(
            "fill_dspark_ring_window_buffer_hip needs a positive window and at least "
            f"as many ring rows, got {sliding_window_size} and {rows_per_req}"
        )
    # The wrapper and its kernel read these as dense 1-D arrays of this many entries.
    for name, t, need in (
        ("req_pool_indices", req_pool_indices, bs),
        ("seq_lens", seq_lens, bs),
        ("window_kv_indptr", window_kv_indptr, bs + 1),
    ):
        if t.dim() != 1 or not t.is_contiguous() or t.numel() < need:
            raise ValueError(
                f"{name} must be a contiguous 1-D tensor of at least {need} entries, "
                f"got shape {tuple(t.shape)}, stride {t.stride()}"
            )
    for name, t in (
        ("req_pool_indices", req_pool_indices),
        ("seq_lens", seq_lens),
        ("min_pos", min_pos),
    ):
        if t.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be int32 or int64, got {t.dtype}")
    if min_pos.dim() != 1:
        raise ValueError(f"min_pos must be 1-D, got shape {tuple(min_pos.shape)}")
    tensors = [req_pool_indices, seq_lens, min_pos, window_kv_indptr]
    if window_kv_indices is not None:
        tensors.append(window_kv_indices)
    if len({t.device for t in tensors}) != 1:
        raise ValueError(
            f"fill_dspark_ring_window_buffer_hip needs one device, got "
            f"{sorted({str(t.device) for t in tensors})}"
        )
    # A window is at most sliding_window_size keys, so this bounds every int32 offset.
    if bs * int(sliding_window_size) > torch.iinfo(torch.int32).max:
        raise ValueError(
            f"{bs} requests x a {sliding_window_size}-key window overflow int32 offsets"
        )
    if window_kv_indptr.dtype != torch.int32:
        raise ValueError(
            f"window_kv_indptr must be int32, got {window_kv_indptr.dtype}"
        )
    if window_kv_indices is not None:
        _validate_graph_indices_buffer(
            window_kv_indices=window_kv_indices,
            bs=bs,
            sliding_window_size=sliding_window_size,
        )


def _validate_graph_indices_buffer(
    *, window_kv_indices: torch.Tensor, bs: int, sliding_window_size: int
) -> None:
    # Shapes only, so this holds under CUDA graph capture.
    # The kernel stores unchecked; a window holds at most sliding_window_size keys.
    if (
        window_kv_indices.dim() != 1
        or not window_kv_indices.is_contiguous()
        or window_kv_indices.dtype != torch.int64
    ):
        raise ValueError(
            "window_kv_indices must be a contiguous 1-D int64 tensor, got "
            f"shape {tuple(window_kv_indices.shape)}, stride "
            f"{window_kv_indices.stride()}, {window_kv_indices.dtype}"
        )
    if window_kv_indices.numel() < bs * int(sliding_window_size):
        raise ValueError(
            f"window_kv_indices holds {window_kv_indices.numel()} indices, fewer than "
            f"{bs} requests x a {sliding_window_size}-key window"
        )


def _reject_aliased_outputs(
    *,
    min_pos: torch.Tensor,
    window_kv_indptr: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
    window_kv_indices: Optional[torch.Tensor],
) -> None:
    # Pointer ranges only, so this check also holds under CUDA graph capture.
    outputs = [("window_kv_indptr", window_kv_indptr[: bs + 1])]
    if window_kv_indices is not None:
        outputs.append(("window_kv_indices", window_kv_indices))
    reads = outputs[1:] + [
        ("req_pool_indices", req_pool_indices[:bs]),
        ("seq_lens", seq_lens[:bs]),
        ("min_pos", min_pos),
    ]
    for out_name, out in outputs:
        for read_name, read in reads:
            if read_name != out_name and _share_storage(out, read):
                raise ValueError(f"{out_name} and {read_name} share storage")


def _fill_ring_window_meta(
    *,
    min_pos: torch.Tensor,
    window_kv_indptr: torch.Tensor,
    req_slots: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
    window: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Writes ``window_kv_indptr[: bs + 1]`` and returns ``(kv_lens, starts)``."""
    if seq_lens.is_cuda and 0 < bs <= _TRITON_MAX_META_BS:
        starts = torch.empty((bs,), dtype=torch.int64, device=seq_lens.device)
        kv_lens = torch.empty((bs,), dtype=torch.int64, device=seq_lens.device)
        block_bs = max(16, triton.next_power_of_2(bs))
        _dspark_ring_window_meta_kernel[(1,)](
            req_slots,
            seq_lens,
            min_pos,
            min_pos.stride(0),
            window_kv_indptr,
            kv_lens,
            starts,
            bs,
            window,
            BLOCK_BS=block_bs,
        )
        return kv_lens, starts
    # Nonnegative int64, so each kv_len stays within [0, window] and the offsets in bound.
    lens = seq_lens[:bs].to(torch.int64).clamp_min(0)
    floors = min_pos.index_select(0, req_slots.to(torch.int64)).to(torch.int64)
    starts = torch.maximum(floors, lens - window).clamp_min(0)
    kv_lens = (lens - starts).clamp_min(0)
    # Avoid window_kv_indptr[0] = 0: pageable host-to-device copy stalls HIP streams.
    window_kv_indptr[:1].zero_()
    if bs > 0:
        torch.cumsum(
            kv_lens, dim=0, dtype=torch.int32, out=window_kv_indptr[1 : bs + 1]
        )
    return kv_lens, starts


def fill_dspark_ring_window_buffer_hip(
    *,
    min_pos: torch.Tensor,
    rows_per_req: int,
    dcp_size: int,
    window_kv_indptr: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    bs: int,
    sliding_window_size: int,
    window_kv_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fill sliding-window rail indices from a per-request draft ring.

    Coverage: ROCm (Triton), ``dcp_size == 1``, a non-paged ring (one sink row)
    with at least ``sliding_window_size`` rows per request. All tensors 1-D on one
    device; ``req_pool_indices``, ``seq_lens`` and ``min_pos`` (indexed by request
    slot) int32 or int64, every slot in ``[0, min_pos.numel())`` and inside the
    ring's ``req_to_token`` rows; ``window_kv_indptr`` int32, ``window_kv_indices``
    int64.
    Request ``b`` reads keys ``[start_b, seq_lens[b])`` with ``start_b =
    max(min_pos[slot_b], seq_lens[b] - sliding_window_size, 0)``, from ring row
    ``1 + slot_b * rows_per_req + pos % rows_per_req``. Returns ``(kv_indptr``
    int32 ``[bs + 1]``, ``kv_indices`` int64, ``kv_lens``, ``starts)``. A given
    ``window_kv_indices`` (the CUDA graph buffer) is filled in place without a
    host sync; otherwise it is sized with one ``.item()``. An output
    (``window_kv_indptr``, ``window_kv_indices``) sharing storage with an input or
    the other output is rejected: it is written while the inputs are still read."""
    _validate_ring_window_args(
        min_pos=min_pos,
        rows_per_req=rows_per_req,
        dcp_size=dcp_size,
        window_kv_indptr=window_kv_indptr,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        bs=bs,
        sliding_window_size=sliding_window_size,
        window_kv_indices=window_kv_indices,
    )
    _reject_aliased_outputs(
        min_pos=min_pos,
        window_kv_indptr=window_kv_indptr,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        bs=bs,
        window_kv_indices=window_kv_indices,
    )
    req_slots = req_pool_indices[:bs]
    kv_lens, starts = _fill_ring_window_meta(
        min_pos=min_pos,
        window_kv_indptr=window_kv_indptr,
        req_slots=req_slots,
        seq_lens=seq_lens,
        bs=bs,
        window=int(sliding_window_size),
    )
    indptr = window_kv_indptr[: bs + 1]
    if window_kv_indices is None:
        total = int(indptr[-1].item()) if bs > 0 else 0
        window_kv_indices = torch.empty(
            total, dtype=torch.int64, device=seq_lens.device
        )
    if bs > 0 and window_kv_indices.numel() > 0:
        block_size = 256
        num_tiles = triton.cdiv(int(sliding_window_size), block_size)
        _dspark_ring_window_kv_indices_kernel[(bs, num_tiles)](
            req_slots,
            starts,
            kv_lens,
            indptr,
            window_kv_indices,
            ROWS_PER_REQ=rows_per_req,
            BLOCK_SIZE=block_size,
        )
    return indptr, window_kv_indices, kv_lens, starts

"""Gather the live FP4 attention window into graph-owned QToken pages."""

import torch
import triton
import triton.language as tl

# 512 complete groups of four plus up to three tokens from a causal tail.
_PAGE = 64
_PAGES = 33
_HEADS = 2


@triton.jit
def _pack_qtoken_rows(
    k,
    v,
    ks,
    vs,
    slots,
    req,
    lengths,
    blocks,
    dst_k,
    dst_v,
    dst_ks,
    dst_vs,
    counts,
    invalid,
    faults,
    slot_stride: tl.constexpr,
    slot_rows: tl.constexpr,
    slot_cols: tl.constexpr,
    pool_slots: tl.constexpr,
    heads: tl.constexpr,
    pages: tl.constexpr,
    tile: tl.constexpr,
):
    row, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    request = tl.load(req + row).to(tl.int64)
    length = tl.load(lengths + row).to(tl.int64)
    live = (request > 0) & (request < slot_rows) & (length > 0) & (length <= slot_cols)
    length = tl.where(live, length, 0)
    full = length // 4
    selected = tl.minimum(full, 512)
    extent = selected * 4 + length % 4
    if (head == 0) & (block == 0):
        # Padding rows read one explicitly zeroed value and are masked below.
        tl.store(counts + row, tl.maximum(extent, 1))
        if (request != 0) & ~live:
            tl.atomic_or(invalid + row, 1)
            tl.atomic_or(
                faults + tl.where((request > 0) & (request < slot_rows), request, 0), 1
            )
    # Clear every byte of the last TMA page, even after a shorter reuse.
    if block * tile >= tl.cdiv(tl.maximum(extent, 1), 64) * 64:
        return
    col = block * tile + tl.arange(0, tile)
    rank = col // 4
    active = col < extent
    chosen = tl.load(blocks + row * 512 + rank, rank < selected, 0).to(tl.int64)
    logical = tl.where(rank < selected, chosen, full) * 4 + col % 4
    legal = active & (logical >= 0) & (logical < length)
    legal &= (rank >= selected) | ((chosen >= 0) & (chosen < full))
    slot = tl.load(slots + request * slot_stride + logical, legal, 0).to(tl.int64)
    # PagedTokenToKVPoolAllocator reserves the whole first page for sinks.
    valid = legal & (slot >= 64) & (slot < pool_slots)
    if (head == 0) & (tl.max((active & ~valid).to(tl.int32), 0) != 0):
        tl.atomic_or(invalid + row, 1)
        tl.atomic_or(faults + request, 1)

    src = (tl.where(valid, slot, 0) * heads + head)[:, None]
    dst = (((row * pages + col // 64) * heads + head) * 64 + col % 64)[:, None]
    payload = tl.arange(0, 128)[None, :]
    group = tl.arange(0, 16)[None, :]
    mask = valid[:, None]
    tl.store(dst_k + dst * 128 + payload, tl.load(k + src * 128 + payload, mask, 0))
    tl.store(dst_v + dst * 128 + payload, tl.load(v + src * 128 + payload, mask, 0))
    tl.store(dst_ks + dst * 16 + group, tl.load(ks + src * 16 + group, mask, 0))
    lane = (col % 4)[:, None]
    tl.store(
        dst_vs + (dst - lane) * 16 + group * 4 + lane,
        tl.load(vs + src * 16 + group, mask, 0),
    )


def pack_qtoken_rows(
    planes, slots, requests, lengths, blocks, packed, counts, invalid, faults
):
    """Pack up to 16 selected KV rows for two heads with FP4 payloads and block scales."""
    k, v, (ks, vs) = planes
    rows = requests.numel()
    if (
        not 0 < rows <= 16
        or k.ndim != 3
        or not k.shape[0]
        or k.shape[0] % _PAGE
        or requests.shape != (rows,)
        or lengths.shape != (rows,)
        or blocks.shape != (rows, 512)
        or slots.ndim != 2
        or min(slots.shape) < 1
        or slots.stride(1) != 1
        or requests.dtype not in (torch.int32, torch.int64)
        or lengths.dtype not in (torch.int32, torch.int64)
        or slots.dtype not in (torch.int32, torch.int64)
        or blocks.dtype != torch.int32
        or counts.shape != (rows,)
        or invalid.shape != (rows,)
        or faults.shape != (slots.shape[0],)
        or len(packed) != 4
    ):
        raise ValueError("unsupported QToken row or slot geometry")
    for tensor, width in zip(packed, (128, 128, 16, 16)):
        if tensor.shape != (rows * _PAGES, _HEADS, _PAGE, width):
            raise ValueError("wrong QToken destination plane shape")
    for tensor, width in zip((k, v, ks, vs), (128, 128, 16, 16)):
        if tensor.shape != (k.shape[0], _HEADS, width):
            raise ValueError("wrong FP4 source plane shape")
    for tensor in (*packed, k, v, ks, vs):
        if (
            not tensor.is_contiguous()
            or tensor.dtype != torch.uint8
            or tensor.device != slots.device
        ):
            raise ValueError("expected dense byte planes on the slot device")
    for tensor in (counts, invalid, faults):
        if (
            not tensor.is_contiguous()
            or tensor.dtype != torch.int32
            or tensor.device != slots.device
        ):
            raise ValueError("expected contiguous Int32 status buffers")
    if not requests.device == lengths.device == blocks.device == slots.device:
        raise ValueError("QToken input devices do not match")
    invalid.zero_()
    _pack_qtoken_rows[(rows, _HEADS, _PAGES * 2)](
        k,
        v,
        ks,
        vs,
        slots,
        requests.contiguous(),
        lengths.contiguous(),
        blocks.contiguous(),
        *packed,
        counts,
        invalid,
        faults,
        slots.stride(0),
        slots.shape[0],
        slots.shape[1],
        k.shape[0],
        _HEADS,
        _PAGES,
        32,
        num_warps=4,
    )

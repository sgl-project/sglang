"""Fuse V4.1 window indices and compressed lengths into one Ascend kernel."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fill_window_and_cmp_lengths_npu_kernel(
    pos_ptr,
    live_ptr,
    floor_ptr,
    win_idx_ptr,
    win_len_ptr,
    cmp_c1_ptr,
    raw_c1_ptr,
    cmp_c2_ptr,
    raw_c2_ptr,
    num_rows,
    index_topk,
    TOPK: tl.constexpr,
    TOPK_PAD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    WRITE_C1: tl.constexpr,
    WRITE_C2: tl.constexpr,
    WRITE_RAW: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = rows < num_rows
    p = tl.load(pos_ptr + rows, mask=rmask, other=0).to(tl.int64)

    valid_len = tl.minimum(p + 1, TOPK)
    window_start = p - valid_len + 1
    if HAS_FLOOR:
        fl = tl.load(floor_ptr + rows, mask=rmask, other=0).to(tl.int64)
        window_start = tl.maximum(window_start, fl)
        valid_len = tl.maximum(p - window_start + 1, 0)

    zero64 = tl.zeros((BLOCK_R,), tl.int64)
    if HAS_LIVE:
        live = tl.load(live_ptr + rows, mask=rmask, other=0) != 0
        valid_len = tl.where(live, valid_len, zero64)

    offs = tl.arange(0, TOPK_PAD)
    cmask = offs < TOPK
    ids = (window_start[:, None] + offs[None, :]).to(tl.int32)
    valid_2d = offs[None, :] < valid_len[:, None]
    neg1_2d = tl.zeros((BLOCK_R, TOPK_PAD), tl.int32) - 1
    out_ids = tl.where(valid_2d, ids, neg1_2d)
    tl.store(
        win_idx_ptr + rows[:, None] * TOPK + offs[None, :],
        out_ids,
        mask=rmask[:, None] & cmask[None, :],
    )
    tl.store(win_len_ptr + rows, valid_len.to(tl.int32), mask=rmask)

    topk64 = zero64 + index_topk
    if WRITE_C1:
        raw1 = p + 1
        c1 = tl.minimum(raw1, topk64)
        if HAS_LIVE:
            c1 = tl.where(live, c1, zero64)
        tl.store(cmp_c1_ptr + rows, c1.to(tl.int32), mask=rmask)
        if WRITE_RAW:
            tl.store(raw_c1_ptr + rows, raw1.to(tl.int32), mask=rmask)

    if WRITE_C2:
        raw2 = (p + 1) >> 1
        c2 = tl.minimum(raw2, topk64)
        if HAS_LIVE:
            c2 = tl.where(live, c2, zero64)
        tl.store(cmp_c2_ptr + rows, c2.to(tl.int32), mask=rmask)
        if WRITE_RAW:
            tl.store(raw_c2_ptr + rows, raw2.to(tl.int32), mask=rmask)


def fill_window_and_cmp_lengths_npu(
    *,
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    floor: Optional[torch.Tensor],
    win_indices: torch.Tensor,
    win_lengths: torch.Tensor,
    cmp_lengths_by_ratio: Dict[int, torch.Tensor],
    index_topk: int,
    emit_unclamped: bool = True,
) -> Dict[int, torch.Tensor]:
    """Fill window ``(indices, lengths)`` and per-ratio compressed lengths in 1 launch.

    Returns ``{ratio: unclamped_lens_1d_i32}`` when ``emit_unclamped`` is True so
    DeepInfer's ``_prefill_plan`` can reuse ``compress_lens`` with zero device ops.
    """
    pos_1d = positions.reshape(-1)
    if not pos_1d.is_contiguous():
        pos_1d = pos_1d.contiguous()
    t = int(pos_1d.numel())
    topk = int(win_indices.shape[-1])
    device = pos_1d.device

    write_c1 = 1 in cmp_lengths_by_ratio
    write_c2 = 2 in cmp_lengths_by_ratio
    unclamped: Dict[int, torch.Tensor] = {}
    if emit_unclamped:
        if write_c1:
            unclamped[1] = torch.empty((t,), dtype=torch.int32, device=device)
        if write_c2:
            unclamped[2] = torch.empty((t,), dtype=torch.int32, device=device)

    if t == 0:
        return unclamped

    live_1d = None
    if live_mask is not None:
        live_1d = live_mask.reshape(-1)
        if live_1d.dtype == torch.bool:
            live_1d = live_1d.view(torch.uint8)
        if not live_1d.is_contiguous():
            live_1d = live_1d.contiguous()

    floor_1d = None
    if floor is not None:
        floor_1d = floor.reshape(-1)
        if not floor_1d.is_contiguous():
            floor_1d = floor_1d.contiguous()

    dummy = win_lengths.view(-1)
    cmp_c1 = cmp_lengths_by_ratio[1].view(-1) if write_c1 else dummy
    cmp_c2 = cmp_lengths_by_ratio[2].view(-1) if write_c2 else dummy
    raw_c1 = unclamped[1] if (emit_unclamped and write_c1) else dummy
    raw_c2 = unclamped[2] if (emit_unclamped and write_c2) else dummy

    block_r = 8 if t <= 128 else 32
    topk_pad = max(16, triton.next_power_of_2(topk))
    _fill_window_and_cmp_lengths_npu_kernel[(triton.cdiv(t, block_r),)](
        pos_1d,
        live_1d if live_1d is not None else dummy,
        floor_1d if floor_1d is not None else dummy,
        win_indices.view(t, topk),
        win_lengths.view(t),
        cmp_c1,
        raw_c1,
        cmp_c2,
        raw_c2,
        t,
        int(index_topk),
        TOPK=topk,
        TOPK_PAD=topk_pad,
        BLOCK_R=block_r,
        HAS_LIVE=live_1d is not None,
        HAS_FLOOR=floor_1d is not None,
        WRITE_C1=write_c1,
        WRITE_C2=write_c2,
        WRITE_RAW=emit_unclamped,
        num_warps=4,
    )
    return unclamped

"""Decode-side row permutation of a PD DCP-kN -> DCP-N fan-in transfer.

A DCP-N decode rank holds the tokens of k prefill DCP ranks ("slots")
interleaved: row ``r = k * j + s`` of a decode page is the j-th token the page
takes from slot s. Prefill page V covers decode pages kV .. kV+k-1 (its row
``i * page/k + j`` is slot s's token j of decode page kV + i).

The transfer lands in "slot-major page groups" (see
``sglang.srt.disaggregation.common.utils``): in a group of Ge decode pages
(Ge a multiple of k), slot s's Ge/k prefill pages are copied whole into group
pages ``[s * Ge/k, (s+1) * Ge/k)``; a trailing odd page holds slot s's page/k
rows at rows ``s * page/k + j``. Once every slot has landed,
``dcp_fan_in_permute_request`` restores token order in place:

  group page t, row r = k*j + s  <-  group page s*Ge/k + t//k, row (t%k)*page/k + j
  trailing page,  row r = k*j + s  <-  same page, row s*page/k + j

for every entry (MLA KV, DCP-collapsed draft KV, DSA index-K keys and scales).
Each program holds a whole group (one column block at a time) before storing.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import torch
import triton
import triton.language as tl

# Per-entry metadata: byte address of row 0 of page 0, row length, row stride
# and page stride, the last three in copy units.
META_FIELDS = 4


@triton.jit
def _dcp_fan_in_group_kernel(
    metadata,
    pages,
    typed,
    num_pages,
    K: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_UNITS: tl.constexpr,
):
    entry_id = tl.program_id(0)
    group_id = tl.program_id(1)
    meta = metadata + entry_id * 4
    base = tl.load(meta).to(typed.dtype)
    row_units = tl.load(meta + 1)
    row_stride = tl.load(meta + 2)
    page_stride = tl.load(meta + 3)

    g0 = group_id * GROUP
    gg = tl.minimum(num_pages - g0, GROUP)
    ge = gg - gg % K
    q = ge // K
    H: tl.constexpr = PAGE_ROWS // K
    R: tl.constexpr = GROUP * PAGE_ROWS
    rows = tl.arange(0, R)
    t = rows // PAGE_ROWS
    r = rows % PAGE_ROWS
    valid = t < ge
    s = r % K
    j = r // K
    src_t = s * q + t // K
    src_r = (t % K) * H + j
    tgt_page = tl.load(pages + g0 + t, mask=valid, other=0).to(tl.int64)
    src_page = tl.load(pages + g0 + src_t, mask=valid, other=0).to(tl.int64)
    tgt_off = tgt_page * page_stride + r.to(tl.int64) * row_stride
    src_off = src_page * page_stride + src_r.to(tl.int64) * row_stride
    for u0 in range(0, row_units, BLOCK_UNITS):
        units = u0 + tl.arange(0, BLOCK_UNITS)
        mask = valid[:, None] & (units[None, :] < row_units)
        values = tl.load(base + src_off[:, None] + units[None, :], mask=mask)
        # In place: every thread must have read the group before any writes.
        tl.debug_barrier()
        tl.store(base + tgt_off[:, None] + units[None, :], values, mask=mask)
        tl.debug_barrier()


@triton.jit
def _dcp_fan_in_page_kernel(
    metadata,
    pages,
    typed,
    K: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    BLOCK_UNITS: tl.constexpr,
):
    entry_id = tl.program_id(0)
    page_id = tl.program_id(1)
    meta = metadata + entry_id * 4
    base = tl.load(meta).to(typed.dtype)
    row_units = tl.load(meta + 1)
    row_stride = tl.load(meta + 2)
    page_stride = tl.load(meta + 3)
    page = tl.load(pages + page_id).to(tl.int64)
    start = base + page * page_stride

    H: tl.constexpr = PAGE_ROWS // K
    rows = tl.arange(0, PAGE_ROWS).to(tl.int64)
    src_rows = (rows % K) * H + rows // K
    for u0 in range(0, row_units, BLOCK_UNITS):
        units = u0 + tl.arange(0, BLOCK_UNITS)
        mask = (rows[:, None] >= 0) & (units[None, :] < row_units)
        values = tl.load(
            start + src_rows[:, None] * row_stride + units[None, :], mask=mask
        )
        tl.debug_barrier()
        tl.store(start + rows[:, None] * row_stride + units[None, :], values, mask=mask)
        tl.debug_barrier()


def _unit_bytes(fields: Sequence[int]) -> int:
    return 4 if all(int(x) % 4 == 0 for x in fields) else 1


_META_CACHE: Dict[Tuple, Tuple[torch.Tensor, torch.Tensor]] = {}


def _meta(entries, device):
    key = (tuple(entries), device)
    cached = _META_CACHE.get(key)
    if cached is None:
        unit = _unit_bytes([x for e in entries for x in e])
        meta = torch.tensor(
            [
                (ptr, row_bytes // unit, row_stride // unit, page_stride // unit)
                for ptr, row_bytes, row_stride, page_stride in entries
            ],
            dtype=torch.int64,
        ).to(device)
        typed = torch.empty(
            1, dtype=torch.int32 if unit == 4 else torch.uint8, device=device
        )
        cached = (meta, typed)
        _META_CACHE[key] = cached
    return cached


def dcp_fan_in_permute_request(
    entries: Sequence[Tuple[int, int, int, int]],
    pages: torch.Tensor,
    *,
    page_rows: int,
    k: int,
    group_pages: int,
) -> None:
    """Restore token order in every received page of one fan-in transfer.

    ``entries`` holds ``(byte_ptr, row_bytes, row_stride_bytes,
    page_stride_bytes)``; row ``r`` of page ``p`` of an entry starts at
    ``byte_ptr + p * page_stride_bytes + r * row_stride_bytes``. ``pages`` is a
    device tensor of the transfer's decode page ids, in transfer order. Runs on
    the current stream; byte copies only (bit-exact)."""
    num_pages = int(pages.numel())
    if num_pages == 0 or not entries or k <= 1:
        return
    if page_rows % k or page_rows & (page_rows - 1) or group_pages % k:
        raise ValueError(
            f"PD DCP fan-in permute needs a power-of-two page ({page_rows}) and "
            f"group ({group_pages}) divisible by k={k}"
        )
    meta, typed = _meta(entries, pages.device)
    pages64 = pages.to(torch.int64)
    num_groups = -(-num_pages // group_pages)
    _dcp_fan_in_group_kernel[(len(entries), num_groups)](
        meta,
        pages64,
        typed,
        num_pages,
        K=k,
        PAGE_ROWS=page_rows,
        GROUP=group_pages,
        BLOCK_UNITS=8,
        num_warps=8,
    )
    last = num_pages % group_pages
    trailing = (last % k) if last else 0
    if trailing:
        # Only a transfer's last group can end on pages that do not fill a
        # prefill page; they hold in-page slot-major rows.
        _dcp_fan_in_page_kernel[(len(entries), trailing)](
            meta,
            pages64[num_pages - trailing :],
            typed,
            K=k,
            PAGE_ROWS=page_rows,
            BLOCK_UNITS=64,
            num_warps=4,
        )

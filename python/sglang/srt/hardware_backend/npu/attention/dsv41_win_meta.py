# SPDX-License-Identifier: Apache-2.0
"""Fused DSV4.1 per-forward metadata builders for Ascend NPU.

The eager builders assemble capacity-sized buffers with a long chain of tiny
elementwise ops (``arange`` / ``clamp`` / ``maximum`` / ``where`` / ``copy_``).
Each of those costs one host dispatch on a path that runs once per forward, so
the chain shows up as launch traffic rather than arithmetic.  Both builders are
pure per-row arithmetic over ``positions`` and a live mask, so one launch
replaces each chain.

Kept beside the NPU attention backend on purpose: importing the shared
``sglang.kernels.ops.attention.dsv4`` package pulls in CUDA-only modules that
do not exist on this platform.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_BLOCK = 1024


@triton.jit
def _fill_window_metadata_kernel(
    pos_ptr,
    live_ptr,
    floor_ptr,
    idx_ptr,
    len_ptr,
    n_col_blocks,
    topk,
    HAS_LIVE: tl.constexpr,
    HAS_FLOOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (row, column block) of the window index table.

    ``valid_len`` is seeded from ``min(pos + 1, topk)``; a bounded-replay
    ``floor`` raises the window start and re-derives the length from it, and
    the live mask then zeroes dead rows.  That order mirrors the torch chain
    exactly: floor first, live last.
    """
    pid = tl.program_id(0)
    row = pid // n_col_blocks
    col_block = pid % n_col_blocks
    col = col_block * BLOCK + tl.arange(0, BLOCK)

    pos = tl.load(pos_ptr + row).to(tl.int32)
    valid_len = tl.minimum(pos + 1, topk)
    start = pos - valid_len + 1
    if HAS_FLOOR:
        floor_value = tl.load(floor_ptr + row).to(tl.int32)
        start = tl.maximum(start, floor_value)
        valid_len = tl.maximum(pos - start + 1, 0)
    if HAS_LIVE:
        live = tl.load(live_ptr + row) != 0
        valid_len = tl.where(live, valid_len, 0)

    tl.store(
        idx_ptr + row * topk + col,
        tl.where(col < valid_len, start + col, -1),
        mask=col < topk,
    )
    # Uniform per program, so exactly one column block publishes the length.
    if col_block == 0:
        tl.store(len_ptr + row, valid_len)


@triton.jit
def _fill_cmp_lengths_kernel(
    pos_ptr,
    live_ptr,
    dst_ptr,
    n_rows,
    index_topk,
    RATIO: tl.constexpr,
    HAS_LIVE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``min((pos + 1) // RATIO, index_topk)``, zeroed on dead rows."""
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_rows
    pos = tl.load(pos_ptr + off, mask=mask, other=0).to(tl.int32)
    lens = tl.minimum((pos + 1) // RATIO, index_topk)
    if HAS_LIVE:
        live = tl.load(live_ptr + off, mask=mask, other=0) != 0
        lens = tl.where(live, lens, 0)
    tl.store(dst_ptr + off, lens, mask=mask)


def fill_window_metadata(
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    indices: torch.Tensor,
    lengths: torch.Tensor,
    floor: Optional[torch.Tensor] = None,
) -> None:
    """Fused replacement for the torch window-buffer chain, in place."""
    n_rows = int(positions.numel())
    topk = int(indices.shape[-1])
    block = _BLOCK if topk >= _BLOCK else triton.next_power_of_2(topk)
    n_col_blocks = triton.cdiv(topk, block)

    pos = positions.reshape(-1)
    # Unused pointers are never dereferenced: the variant is a constexpr.
    live = pos if live_mask is None else live_mask.reshape(-1)
    flr = pos if floor is None else floor.reshape(-1)
    _fill_window_metadata_kernel[(n_rows * n_col_blocks,)](
        pos,
        live,
        flr,
        indices,
        lengths,
        n_col_blocks,
        topk,
        HAS_LIVE=live_mask is not None,
        HAS_FLOOR=floor is not None,
        BLOCK=block,
    )


def fill_cmp_lengths(
    positions: torch.Tensor,
    live_mask: Optional[torch.Tensor],
    dst: torch.Tensor,
    ratio: int,
    index_topk: int,
) -> None:
    """Fused replacement for one ratio's compressed top-k length buffer."""
    n_rows = int(positions.numel())
    pos = positions.reshape(-1)
    live = pos if live_mask is None else live_mask.reshape(-1)
    _fill_cmp_lengths_kernel[(triton.cdiv(n_rows, _BLOCK),)](
        pos,
        live,
        dst,
        n_rows,
        int(index_topk),
        RATIO=int(ratio),
        HAS_LIVE=live_mask is not None,
        BLOCK=_BLOCK,
    )

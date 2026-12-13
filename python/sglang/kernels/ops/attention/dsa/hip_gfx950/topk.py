"""Top-2048 + page-table transform of DSA index logits (gfx950): the rows'
histograms, then the selection from them, without a memset.

Covers finite and +/-inf fp32 [rows, width] logits from any scorer (NaN
ordering is unspecified), row r mapped through
page-table row r, blocks_per_row blocks a row. Rows up to 2048 long emit
positions 0..len-1, longer rows the exact top-2048 set: every key above the
2048th largest value and as many of the keys equal to it as fill the row,
picked arbitrarily. Both are mapped through the table, padded with -1 and
unsorted. A row ends at its length or at the narrower of the logits and the
page-table views (in keys), never at a row stride; columns past that are never
read. Either view may be strided and the logits need no alignment.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

TOPK = 2048


def topk_from_logits(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    ghist: torch.Tensor,
    cursor: torch.Tensor,
    cand_idx: torch.Tensor,
    cand_val: torch.Tensor,
    blocks_per_row: int,
    page_size: int = 1,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[rows, 2048] int32 slots. ghist [>=rows, hist_stride()] and cursor
    [>=rows, 32] int32 must be zero on entry and are left zero. cand_idx int32
    and cand_val fp32 are contiguous [>=rows, cap] scratch, cap at least
    max(row_width, 2048): a threshold bin may hold every key of a row."""
    loader.require_gfx950()
    rows = logits.shape[0]
    if out is None:
        out = torch.empty((rows, TOPK), dtype=torch.int32, device=logits.device)
    else:
        if (
            out.ndim != 2
            or out.shape[0] < rows
            or out.shape[1] != TOPK
            or out.dtype != torch.int32
            or out.device != logits.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"out must be contiguous int32 [>={rows}, {TOPK}] on {logits.device}"
            )
    if rows == 0:
        return out
    loader.topk_select_module().topk_from_logits(
        logits,
        lengths,
        page_table,
        out,
        ghist[:rows],
        cursor[:rows],
        cand_idx[:rows],
        cand_val[:rows],
        blocks_per_row,
        page_size,
    )
    return out


def hist_stride() -> int:
    """The ghist row stride the kernel was compiled for."""
    return loader.topk_select_module().hist_stride()

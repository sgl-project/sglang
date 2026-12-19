"""Top-2048 + page-table transform of the FP4 DSA indexer's paged MQA logits
(gfx950), in three launches (or one mapping launch when row_cap <= 2048):
fp4_mqa_logits.cuh scores the keys and bins the scores, then topk_select.cuh
runs k_scatter and k_refine (splitting crowded bins pre-scan with no spin wait).

The logits are bit-identical to AITER FlyDSL's pa_mqa_logits_fp4_rowgroup, and
the selection follows topk_from_logits (topk.py): rows up to 2048 long emit
positions 0..len-1, longer rows the exact top-2048 set, both mapped through
page_table_1, padded with -1 and unsorted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader
from sglang.kernels.ops.attention.dsa.hip_gfx950.topk import TOPK

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.dsa.fp4_index_hip import Fp4IndexQuery

# A row's histogram is HIST_COPIES histograms, scorer block b adding into copy
# b % HIST_COPIES: a row's blocks all flush the same bins at about one time.
HIST_COPIES = 4
MAX_ROWS_PER_SEQ = 8
# the selector's host check on its row count, enforced before the scorer runs
SELECTOR_MAX_ROWS = 65535
# one block a CU, shared out between the requests
SCORER_BLOCKS = 256
TOPK_BLOCKS_PER_ROW = 64
# the query geometry the scorer is built for: 32 heads of 128 e2m1, each row's
# ue8m0 scales in 256 bytes
HEADS = 32
HEAD_BYTES = 64
QUERY_SCALE_BYTES = 256


def takes(query: Fp4IndexQuery, weights: torch.Tensor) -> bool:
    """Whether fp4_paged_mqa_topk scores these queries and weights: contiguous,
    16-byte aligned uint8 payload [rows, 32, 64] and scales, and fp32 weights
    [rows, 32]."""
    rows = query.shape[0]
    payload, scale = query.payload, query.scale
    return (
        payload.shape == (rows, HEADS, HEAD_BYTES)
        and payload.dtype == scale.dtype == torch.uint8
        and scale.numel() == rows * QUERY_SCALE_BYTES
        and weights.shape == (rows, HEADS)
        and weights.dtype == torch.float32
        and all(
            t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (payload, scale, weights)
        )
    )


def fp4_paged_mqa_topk(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    payload: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_seq_len: int,
    page_table_1: torch.Tensor,
    ghist: torch.Tensor,
    cursor: torch.Tensor,
    cand_idx: torch.Tensor,
    cand_val: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """[rows, 2048] int32 page_table_1 slots of each row's top-2048 keys.

    The scorer arguments are fp4_index_hip.fp4_paged_mqa_logits's: payload
    [pages, 4096] and scale [pages, 256] uint8, weights [rows, 32] fp32, and
    request s owning block-table row s and query rows s * rows_per_seq onward,
    rows_per_seq <= 8 for every request. Only query_start_loc's length is read:
    its contents must be that uniform split, arange(0, rows + 1, rows_per_seq),
    as every decode / verify caller builds it. Row r is mapped
    through page_table_1 row r. ghist [>=rows, hist_stride()] and cursor
    [>=rows, 32] int32 must be zero on entry and are left zero; cand_idx int32
    and cand_val fp32 are contiguous [>=rows, cap] scratch with
    cap >= max(min(max_seq_len, page_table_1.shape[1]), 2048).
    """
    loader.require_gfx950()
    rows = query.shape[0]
    if rows > SELECTOR_MAX_ROWS:
        raise ValueError(
            f"{rows} rows exceed the selector's {SELECTOR_MAX_ROWS}-row limit"
        )
    dev = payload.device
    if out is None:
        out = torch.empty((rows, TOPK), dtype=torch.int32, device=dev)
    else:
        if (
            out.ndim != 2
            or out.shape[0] != rows
            or out.shape[1] != TOPK
            or out.dtype != torch.int32
            or out.device != dev
            or not out.is_contiguous()
        ):
            raise ValueError(f"out must be contiguous int32 [{rows}, {TOPK}] on {dev}")
    if rows == 0:
        return out
    seqs = block_tables.shape[0]
    if seqs <= 0:
        raise ValueError(
            f"{rows} rows over {seqs} requests: need positive request count"
        )
    rows_per_seq = rows // seqs
    if rows_per_seq * seqs != rows or rows_per_seq > MAX_ROWS_PER_SEQ:
        raise ValueError(
            f"{rows} rows over {seqs} requests: need the same 1..8 rows a request"
        )
    row_cap = min(max_seq_len, page_table_1.shape[1])
    min_cap = max(row_cap, TOPK)
    cursor_slice = cursor[:rows]
    cand_idx_slice = cand_idx[:rows]
    cand_val_slice = cand_val[:rows]
    ghist_slice = ghist[:rows]
    if (
        cursor_slice.device != dev
        or cand_idx_slice.device != dev
        or cand_val_slice.device != dev
        or page_table_1.device != dev
        or ghist_slice.device != dev
        or cursor_slice.dtype != torch.int32
        or cand_idx_slice.dtype != torch.int32
        or cand_val_slice.dtype != torch.float32
        or page_table_1.dtype != torch.int32
        or ghist_slice.dtype != torch.int32
        or page_table_1.ndim != 2
        or page_table_1.shape[0] < rows
        or page_table_1.stride(1) != 1
        or not (
            cursor_slice.is_contiguous()
            and cand_idx_slice.is_contiguous()
            and cand_val_slice.is_contiguous()
            and ghist_slice.is_contiguous()
        )
        or (ghist_slice.data_ptr() % 16 != 0)
        or (cursor_slice.data_ptr() % 16 != 0)
        or cursor_slice.numel() != rows * 32
        or cand_idx_slice.ndim != 2
        or cand_val_slice.ndim != 2
        or cand_idx_slice.shape[0] < rows
        or cand_val_slice.shape[0] < rows
        or cand_idx_slice.shape[1] < min_cap
        or cand_idx_slice.shape[1] > 0xFFFFFFFF
        or cand_val_slice.shape[1] < cand_idx_slice.shape[1]
    ):
        raise ValueError(
            f"invalid page_table_1 or selection scratch for {rows} rows (need cap >= {min_cap})"
        )
    fp4_mod = loader.fp4_logits_module()
    tk_mod = loader.topk_select_module(loader.FP4_LOGITS_HIST_BITS)
    logits = torch.empty(
        (rows, max_seq_len), dtype=torch.float32, device=payload.device
    )
    if row_cap > TOPK:
        fp4_mod.fp4_logits_hist(
            query.payload,
            query.scale.view(rows, -1),
            weights,
            payload,
            scale,
            block_tables,
            query_start_loc,
            row_ends,
            logits,
            ghist[:rows],
            # the top-k reads a row up to its page_table_1 width (not its row stride),
            # and the histogram must count exactly the keys it reads
            row_cap,
            rows_per_seq,
            max(1, SCORER_BLOCKS // seqs),
        )
    topk_blocks = 64 if rows <= 8 else (32 if rows <= 16 else 16)
    tk_mod.topk_transform(
        logits,
        row_ends,
        page_table_1,
        out,
        ghist[:rows],
        cursor_slice,
        cand_idx_slice,
        cand_val_slice,
        topk_blocks,
        1,
    )
    return out


def hist_stride() -> int:
    """The ghist row stride: HIST_COPIES histograms of the compiled width."""
    return (
        HIST_COPIES
        * loader.topk_select_module(loader.FP4_LOGITS_HIST_BITS).hist_stride()
    )

"""Fused, graph-capturable DSpark SWA-ring draft metadata build."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl


class DraftMetadataPlan(msgspec.Struct, frozen=True):
    """Per-bucket static config and persistent output buffers for draft glue."""

    start_pos: torch.Tensor
    seqused: torch.Tensor
    actual_kv: torch.Tensor
    sparse_indices: torch.Tensor
    sparse_lengths: torch.Tensor
    swa_loc: torch.Tensor
    page_table: torch.Tensor
    window: int
    draft_width: int
    ring: int
    page_size: int


@triton.jit
def _draft_row_meta_kernel(
    Positions,
    SeqLens,
    FinalLens,
    ReqPool,
    ValidFrom,
    StartPos,
    Seqused,
    ActualKv,
    SparseIndices,
    SparseLengths,
    SwaLoc,
    PageTable,
    RAW_ROWS,
    RAW_REQ,
    PAGE_STRIDE,
    SPARSE_WIDTH: tl.constexpr,
    SPARSE_P2: tl.constexpr,
    DRAFT_WIDTH: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_VALID_FROM: tl.constexpr,
    RING: tl.constexpr,
    RING_PAGES: tl.constexpr,
    PAGE_COLS: tl.constexpr,
    PAGE_P2: tl.constexpr,
):
    row = tl.program_id(0)
    request = row // DRAFT_WIDTH
    j = row - request * DRAFT_WIDTH

    pos = tl.load(Positions + row).to(tl.int64)
    final = tl.load(FinalLens + request).to(tl.int64)
    live = final > DRAFT_WIDTH

    # Draft sparse positions wrapped into the per-request SWA ring:
    # prefix window then the draft block, matching _build_dspark_sparse_metadata.
    raw = row < RAW_ROWS
    prefix = tl.load(SeqLens + request, mask=raw, other=0).to(tl.int64)
    start = tl.maximum(prefix - WINDOW, 0)
    if HAS_VALID_FROM:
        slot = tl.load(ReqPool + request, mask=raw, other=0).to(tl.int64)
        vf = tl.load(ValidFrom + slot, mask=raw, other=0).to(tl.int64)
        start = tl.maximum(start, vf)
    window_len = tl.maximum(prefix - start, 0)
    length = tl.where(raw & (prefix > 0), window_len + DRAFT_WIDTH, 0)
    cols = tl.arange(0, SPARSE_P2)
    p = tl.where(cols < window_len, start + cols, prefix + cols - window_len)
    p = p % RING
    out = tl.where(cols < length, p, -1)
    # Zero-length / padded rows keep a legal first column for sparse attention.
    # Remaining columns stay -1 because attention does not read past length == 0
    # (the unfused backend leaves 0..block-1 in cols 0..block-1, also unread).
    out = tl.where((length == 0) & (cols == 0), 0, out)
    tl.store(
        SparseIndices + row * SPARSE_WIDTH + cols,
        out.to(tl.int32),
        cols < SPARSE_WIDTH,
    )
    tl.store(SparseLengths + row, length.to(tl.int32))

    # Ring row for the SWA slot map: slot * ring + position % ring.
    slot_full = tl.load(ReqPool + request).to(tl.int64)
    tl.store(SwaLoc + row, slot_full * RING + pos % RING)

    # Shared per-request scalars and fixed ring page table: only the head row
    # (j == 0) of each request writes them, avoiding duplicate concurrent stores.
    if j == 0:
        live_len = tl.load(SeqLens + request).to(tl.int32)
        tl.store(StartPos + request, live_len)
        tl.store(Seqused + request, tl.where(live, DRAFT_WIDTH, 0).to(tl.int32))
        attn = tl.where(live, final, live_len.to(tl.int64))
        tl.store(ActualKv + request, tl.maximum(attn, 1).to(tl.int32))

        q = tl.arange(0, PAGE_P2)
        pt = slot_full.to(tl.int32) * RING_PAGES + (q % RING_PAGES)
        pt_mask = (q < PAGE_COLS) & (request < RAW_REQ)
        tl.store(PageTable + request * PAGE_STRIDE + q, pt, pt_mask)


def build_draft_metadata(
    *,
    plan: DraftMetadataPlan,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    final_lens: torch.Tensor,
    req_pool: torch.Tensor,
    num_reqs: int,
    valid_from: Optional[torch.Tensor] = None,
) -> None:
    """Fill every draft-glue buffer bound in ``plan`` in place."""
    t = int(positions.numel())
    if t == 0:
        return
    if int(plan.sparse_indices.shape[0]) < t:
        raise RuntimeError(
            "draft glue capacity mismatch: "
            f"positions={t} sparse={tuple(plan.sparse_indices.shape)}"
        )

    sparse_width = int(plan.sparse_indices.shape[-1])
    page_cols = int(plan.page_table.shape[1])
    ring_pages = int(plan.ring) // int(plan.page_size)
    raw_req = int(num_reqs)
    raw_rows = raw_req * int(plan.draft_width)

    _draft_row_meta_kernel[(t,)](
        positions,
        seq_lens,
        final_lens,
        req_pool,
        positions if valid_from is None else valid_from,
        plan.start_pos,
        plan.seqused,
        plan.actual_kv,
        plan.sparse_indices,
        plan.sparse_lengths,
        plan.swa_loc,
        plan.page_table,
        raw_rows,
        raw_req,
        int(plan.page_table.stride(0)),
        sparse_width,
        triton.next_power_of_2(sparse_width),
        int(plan.draft_width),
        int(plan.window),
        valid_from is not None,
        int(plan.ring),
        ring_pages,
        page_cols,
        triton.next_power_of_2(page_cols),
        num_warps=4,
    )

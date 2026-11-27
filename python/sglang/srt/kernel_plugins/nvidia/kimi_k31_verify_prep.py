# SPDX-License-Identifier: Apache-2.0
"""Kimi K3.1 sparse verify: the step view's index tensors in one launch.

The verify graph builds, before its embedding, the per-request KDA valid flags, the
request page table (one row per request out of the stock q-repeated table), the
indexer's per-row score contexts and, under DCP, the rank-local cache write slots.
As separate torch ops these are ~16 one-CTA kernels at the head of every verify
replay. ``prepare_sparse_verify_view`` writes the same values (integer copies and
compares: bit for bit) with one launch, or returns None when the inputs are not in
the layout the kernel reads, and the caller then runs the torch ops.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

_PAGE_BLOCK = 1024
_ROW_BLOCK = 16


@triton.jit
def _sparse_verify_view_kernel(
    slots_ptr,
    valid_ptr,
    src_table_ptr,
    src_table_stride,
    table_ptr,
    pages,
    seqlens_ptr,
    contexts_ptr,
    write_ptr,
    local_ptr,
    q,
    dcp_size,
    dcp_rank,
    HAS_DCP: tl.constexpr,
    PAGE_BLOCK: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
):
    request = tl.program_id(0)
    chunk = tl.program_id(1)
    # The request's page-table row: stock row request * q (every query row of a
    # request repeats it).
    offs = chunk * PAGE_BLOCK + tl.arange(0, PAGE_BLOCK)
    in_row = offs < pages
    src = src_table_ptr + (request * q).to(tl.int64) * src_table_stride
    row = tl.load(src + offs, mask=in_row)
    tl.store(table_ptr + request.to(tl.int64) * pages + offs, row, mask=in_row)
    if chunk == 0:
        slot = tl.load(slots_ptr + request)
        tl.store(valid_ptr + request, (slot >= 0).to(tl.int32))
        cols = tl.arange(0, ROW_BLOCK)
        in_q = cols < q
        length = tl.load(seqlens_ptr + request)
        rows = request * q + cols
        tl.store(contexts_ptr + rows, tl.zeros_like(cols) + length, mask=in_q)
        if HAS_DCP:
            # localize_dcp_indices at interleave 1: the owner's row, else -1.
            loc = tl.load(write_ptr + rows, mask=in_q, other=-1)
            local = (loc >= 0) & ((loc % dcp_size) == dcp_rank)
            out = tl.where(local, loc // dcp_size, tl.full(loc.shape, -1, loc.dtype))
            tl.store(local_ptr + rows, out, mask=in_q)


def prepare_sparse_verify_view(
    *,
    slots: torch.Tensor,
    real_page_table: torch.Tensor,
    table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    write_slots: torch.Tensor,
    b: int,
    q: int,
    dcp_size: int,
    dcp_rank: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    """(valid int32[b], score contexts int32[b, q], local write slots int64[b * q] or
    None without DCP), with ``table`` [b, pages] filled from every q-th row of
    ``real_page_table``; the same values as the stock ops. None, launching nothing,
    when an input is outside the kernel's layout."""
    rows = b * q
    pages = int(real_page_table.shape[1])
    if (
        not slots.is_cuda
        or q > _ROW_BLOCK
        or slots.dim() != 1
        or slots.shape[0] < b
        or slots.dtype not in (torch.int32, torch.int64)
        or real_page_table.dim() != 2
        or real_page_table.stride(1) != 1
        or real_page_table.shape[0] < rows
        or table.shape != (b, pages)
        or not table.is_contiguous()
        or table.dtype != real_page_table.dtype
        or cache_seqlens.dtype != torch.int32
        or cache_seqlens.shape[0] < b
        or cache_seqlens.stride(0) != 1
        or slots.stride(0) != 1
        or (
            dcp_size > 1
            and (
                write_slots.dtype != torch.int64
                or write_slots.shape[0] < rows
                or write_slots.stride(0) != 1
            )
        )
    ):
        return None
    device = slots.device
    valid = torch.empty(b, dtype=torch.int32, device=device)
    contexts = torch.empty((b, q), dtype=torch.int32, device=device)
    local = (
        torch.empty(rows, dtype=torch.int64, device=device) if dcp_size > 1 else None
    )
    grid = (b, triton.cdiv(pages, _PAGE_BLOCK))
    _sparse_verify_view_kernel[grid](
        slots,
        valid,
        real_page_table,
        real_page_table.stride(0),
        table,
        pages,
        cache_seqlens,
        contexts,
        write_slots,
        local if local is not None else write_slots,
        q,
        max(dcp_size, 1),
        dcp_rank,
        HAS_DCP=dcp_size > 1,
        PAGE_BLOCK=_PAGE_BLOCK,
        ROW_BLOCK=_ROW_BLOCK,
        num_warps=4,
    )
    return valid, contexts, local

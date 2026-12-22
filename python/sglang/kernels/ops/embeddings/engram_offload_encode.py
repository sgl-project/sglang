# Copyright 2023-2026 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Fused index encoding for Ascend Engram offload."""
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _engram_offload_encode_kernel(
    ids_ptr,
    owners_ptr,
    out_ptr,
    count_ptr,
    num_ids,
    ids_c,
    ids_s0,
    ids_s1,
    table_rows,
    rows_per_slot,
    block_off,
    HAS_OWNERS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``encode_ids`` + the ids copy_ + the count fill_ in one launch.

    ids [num_ids // ids_c, ids_c] int64 hash ids (the layer's possibly strided
    [T, C] slice); entry = owner * rows_per_slot + block_off + id % table_rows
    with owner = id // table_rows, mapped through ``owners`` when the pool
    ranks are not the chunk ranks."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < num_ids
    ids = tl.load(
        ids_ptr + (offs // ids_c) * ids_s0 + (offs % ids_c) * ids_s1,
        mask=m,
        other=0,
    ).to(tl.int64)
    q = ids // table_rows
    if HAS_OWNERS:
        q = tl.load(owners_ptr + q, mask=m, other=0)
    entry = q * rows_per_slot + block_off + ids % table_rows
    tl.store(out_ptr + offs, entry, mask=m)
    if tl.program_id(0) == 0:
        tl.store(count_ptr + tl.arange(0, 1), tl.full((1,), num_ids, tl.int32))


def engram_offload_encode(
    ids: torch.Tensor,
    owners: Optional[torch.Tensor],
    out: torch.Tensor,
    count_ptr: torch.Tensor,
    *,
    table_rows: int,
    rows_per_slot: int,
    block_off: int,
) -> None:
    """Encode ``ids`` ([T, C] int64, possibly a strided layer slice) into the
    frozen ``out`` buffer (int64 [capacity]) and set ``count_ptr`` to
    ``ids.numel()``; ``entry_gather`` consumes both."""
    num_ids = ids.numel()
    if num_ids == 0:
        count_ptr.zero_()
        return
    if ids.ndim != 2 or ids.dtype != torch.int64:
        raise ValueError("ids must be a 2D int64 tensor")
    if out.numel() < num_ids:
        raise ValueError("output buffer is too small")
    _engram_offload_encode_kernel[(triton.cdiv(num_ids, 1024),)](
        ids,
        owners if owners is not None else out,
        out,
        count_ptr,
        num_ids,
        ids.shape[-1],
        ids.stride(0),
        ids.stride(-1),
        table_rows,
        rows_per_slot,
        block_off,
        HAS_OWNERS=owners is not None,
        BLOCK=1024,
        num_warps=4,
    )

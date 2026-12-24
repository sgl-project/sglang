"""A DFLASH draft block's KV ring locs in one launch, bitwise equal to
``DFlashDraftKVRing.locs(req_pool_indices.repeat_interleave(block_size), positions)``."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def dflash_ring_locs_from_positions(req, pos, rows_per_req, dcp_size, sink_add):
    # Floor division and remainder as torch computes them (the divisors are positive).
    q = pos // dcp_size
    r = pos - q * dcp_size
    q = tl.where(r < 0, q - 1, q)
    r = tl.where(r < 0, r + dcp_size, r)
    row = q % rows_per_req
    row = tl.where(row < 0, row + rows_per_req, row)
    local = 1 + req * rows_per_req + row
    return local * dcp_size + r + sink_add


@triton.jit
def _dflash_ring_block_locs_kernel(
    req_pool_indices_ptr,
    positions_ptr,
    min_pos_ptr,
    out_ptr,
    num_tokens,
    req_pool_indices_stride,
    positions_stride,
    min_pos_stride,
    block_size,
    rows_per_req,
    dcp_size,
    sink_add,
    HAS_MIN_POS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_tokens
    req = tl.load(
        req_pool_indices_ptr + (offs // block_size) * req_pool_indices_stride,
        mask=mask,
        other=0,
    ).to(tl.int64)
    pos = tl.load(positions_ptr + offs * positions_stride, mask=mask, other=0)
    if HAS_MIN_POS:
        pos -= tl.load(min_pos_ptr + req * min_pos_stride, mask=mask, other=0).to(
            pos.dtype
        )
    locs = dflash_ring_locs_from_positions(
        req, pos.to(tl.int64), rows_per_req, dcp_size, sink_add
    )
    tl.store(out_ptr + offs, locs, mask=mask)


def dflash_ring_block_locs(
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    *,
    block_size: int,
    rows_per_req: int,
    dcp_size: int,
    min_pos: Optional[torch.Tensor] = None,
    sink_add: int = 0,
) -> torch.Tensor:
    """Ring locs (int64 [num_tokens]) of ``positions``, ``block_size`` per request of
    ``req_pool_indices`` in order. ``min_pos`` (per req pool row) is subtracted from
    the positions first and ``sink_add`` added to every loc, as a paged ring needs."""
    if req_pool_indices.dim() != 1 or positions.dim() != 1:
        raise ValueError(
            "DFLASH ring block locs take 1-D req_pool_indices and positions."
        )
    num_tokens = int(positions.numel())
    if int(req_pool_indices.numel()) * int(block_size) != num_tokens:
        raise ValueError(
            f"DFLASH ring block locs: {req_pool_indices.numel()} requests x block "
            f"{block_size} != {num_tokens} positions."
        )
    if min_pos is not None and min_pos.dim() != 1:
        raise ValueError("DFLASH ring block locs take a 1-D min_pos.")
    out = torch.empty(num_tokens, dtype=torch.int64, device=positions.device)
    if num_tokens == 0:
        return out
    block = min(1024, triton.next_power_of_2(num_tokens))
    _dflash_ring_block_locs_kernel[(triton.cdiv(num_tokens, block),)](
        req_pool_indices,
        positions,
        positions if min_pos is None else min_pos,
        out,
        num_tokens,
        req_pool_indices.stride(0),
        positions.stride(0),
        0 if min_pos is None else min_pos.stride(0),
        int(block_size),
        int(rows_per_req),
        int(dcp_size),
        int(sink_add),
        HAS_MIN_POS=min_pos is not None,
        BLOCK=block,
        num_warps=1 if block <= 128 else 4,
    )
    return out


@triton.jit
def _dflash_ring_pack_kv_indices_kernel(
    req_pool_indices_ptr,
    indptr_ptr,
    kv_start_idx_ptr,
    out_ptr,
    req_pool_indices_stride,
    kv_start_idx_stride,
    rows_per_req,
    sink_rows,
    HAS_START_IDX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_out = tl.load(indptr_ptr + req_idx)
    end_out = tl.load(indptr_ptr + req_idx + 1)
    length = end_out - start_out
    if length <= 0:
        return
    req = tl.load(req_pool_indices_ptr + req_idx * req_pool_indices_stride).to(tl.int64)
    base = sink_rows + req * rows_per_req
    kv_start = (
        tl.load(kv_start_idx_ptr + req_idx * kv_start_idx_stride).to(tl.int64)
        if HAS_START_IDX
        else tl.full((), 0, tl.int64)
    )
    for off in range(0, length, BLOCK):
        j = off + tl.arange(0, BLOCK)
        mask = j < length
        pos = kv_start + j.to(tl.int64)
        row = pos % rows_per_req
        row = tl.where(row < 0, row + rows_per_req, row)
        val = (base + row).to(tl.int32)
        tl.store(out_ptr + start_out + j, val, mask=mask)


def dflash_ring_pack_kv_indices(
    *,
    req_pool_indices: torch.Tensor,
    indptr: torch.Tensor,
    out: torch.Tensor,
    rows_per_req: int,
    sink_rows: int,
    kv_start_idx: Optional[torch.Tensor] = None,
) -> None:
    """Pack paged-ring KV token locs directly into CSR ``out`` for FlashInfer.

    For each request ``i`` and offset ``j in [0, indptr[i+1] - indptr[i])``:
      ``out[indptr[i] + j] = sink_rows + req[i] * rows_per_req + (start[i] + j) % rows_per_req``.
    """
    bs = int(req_pool_indices.numel())
    if bs == 0:
        return
    if req_pool_indices.device.type == "cpu":
        indptr_list = indptr[: bs + 1].tolist()
        reqs_list = req_pool_indices.tolist()
        starts_list = (
            kv_start_idx[:bs].tolist() if kv_start_idx is not None else [0] * bs
        )
        for i in range(bs):
            s_out, e_out = int(indptr_list[i]), int(indptr_list[i + 1])
            length = e_out - s_out
            if length <= 0:
                continue
            j = torch.arange(length, dtype=torch.int64)
            pos = int(starts_list[i]) + j
            locs = (
                sink_rows
                + int(reqs_list[i]) * rows_per_req
                + torch.remainder(pos, rows_per_req)
            )
            out[s_out:e_out] = locs.to(out.dtype)
        return
    _dflash_ring_pack_kv_indices_kernel[(bs,)](
        req_pool_indices,
        indptr,
        req_pool_indices if kv_start_idx is None else kv_start_idx,
        out,
        req_pool_indices.stride(0),
        0 if kv_start_idx is None else kv_start_idx.stride(0),
        int(rows_per_req),
        int(sink_rows),
        HAS_START_IDX=kv_start_idx is not None,
        BLOCK=256,
        num_warps=4,
    )

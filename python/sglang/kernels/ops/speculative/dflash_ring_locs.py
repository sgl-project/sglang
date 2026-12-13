"""A DFLASH draft block's KV ring locs in one launch, bitwise equal to
``DFlashDraftKVRing.locs(req_pool_indices.repeat_interleave(block_size), positions)``."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def dflash_ring_locs_from_positions(req, pos, rows_per_req, dcp_size, sink_add):
    """Ring locs of int64 ``pos`` for int64 ``req``: the ring formula of
    ``DFlashDraftKVRing.locs`` with a one-row sink, plus ``sink_add``."""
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
        # Subtracted in the positions' dtype, as ``positions - min_pos.to(positions.dtype)``.
        min_pos = tl.load(min_pos_ptr + req * min_pos_stride, mask=mask, other=0)
        pos = pos - min_pos.to(pos.dtype)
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
    ``req_pool_indices`` in order.

    ``min_pos`` (indexed by request pool index) is subtracted from each position
    first, and ``sink_add`` is added to every loc: a paged ring's
    ``block_locs`` in the same launch.
    """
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

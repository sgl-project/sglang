from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _eplb_map_record_hist_kernel(
    topk_ids_ptr,
    dispatch_ptr,
    out_ids_ptr,
    load_ptr,
    num_valid_tokens_ptr,
    num_logical,
    num_physical,
    numel,
    HAS_DISPATCH: tl.constexpr,
    HAS_VALID_COUNT: tl.constexpr,
    WRITE_IDS: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    TOP_K: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    logical_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int64)
    valid_logical = (logical_id >= 0) & (logical_id < num_logical)
    safe_logical = tl.where(valid_logical, logical_id, 0)
    if HAS_DISPATCH:
        physical_id = tl.load(
            dispatch_ptr + safe_logical,
            mask=mask & valid_logical,
            other=0,
        ).to(tl.int64)
    else:
        physical_id = logical_id
    if WRITE_IDS:
        output_id = tl.where(valid_logical, physical_id, logical_id)
        tl.store(out_ids_ptr + offs, output_id, mask=mask)

    valid_row = mask
    if HAS_VALID_COUNT:
        num_valid_tokens = tl.load(num_valid_tokens_ptr).to(tl.int64)
        valid_row &= (offs // TOP_K) < num_valid_tokens
    in_range = (
        valid_row & valid_logical & (physical_id >= 0) & (physical_id < num_physical)
    )
    bin_idx = tl.where(in_range, physical_id, num_physical).to(tl.int32)
    histogram = tl.histogram(bin_idx, NUM_BINS)
    bins = tl.arange(0, NUM_BINS)
    tl.atomic_add(load_ptr + bins, histogram, mask=bins < num_physical)


def _launch_map_record_hist(
    topk_ids: torch.Tensor,
    load_buffer: torch.Tensor,
    *,
    dispatch: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    num_token_non_padded: Optional[torch.Tensor] = None,
) -> None:
    num_physical = load_buffer.numel()
    numel = topk_ids.numel()
    _eplb_map_record_hist_kernel[(triton.cdiv(numel, 256),)](
        topk_ids,
        dispatch if dispatch is not None else topk_ids,
        output if output is not None else topk_ids,
        load_buffer,
        num_token_non_padded if num_token_non_padded is not None else topk_ids,
        dispatch.numel() if dispatch is not None else num_physical,
        num_physical,
        numel,
        HAS_DISPATCH=dispatch is not None,
        HAS_VALID_COUNT=num_token_non_padded is not None,
        WRITE_IDS=output is not None,
        BLOCK=256,
        NUM_BINS=1 << num_physical.bit_length(),
        TOP_K=topk_ids.shape[-1],
    )


@triton.jit
def _eplb_map_rank_invariant_kernel(
    topk_ids_ptr,
    all_physical_ptr,
    num_valid_ptr,
    out_ids_ptr,
    numel,
    num_logical,
    map_stride,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    logical_id = tl.load(topk_ids_ptr + offs, mask=mask, other=-1).to(tl.int64)
    # padded / masked slots (-1) and out-of-range ids read nothing and stay -1
    valid = mask & (logical_id >= 0) & (logical_id < num_logical)
    num_valid = tl.load(num_valid_ptr + logical_id, mask=valid, other=0).to(tl.int64)
    valid &= num_valid > 0
    replica = (offs // TOP_K) % tl.maximum(num_valid, 1)
    physical_id = tl.load(
        all_physical_ptr + logical_id * map_stride + replica, mask=valid, other=-1
    )
    tl.store(
        out_ids_ptr + offs,
        tl.where(valid, physical_id, -1).to(out_ids_ptr.dtype.element_ty),
        mask=mask,
    )


def eplb_map_rank_invariant(
    topk_ids: torch.Tensor,
    logical_to_all_physical_map: torch.Tensor,
    num_valid: torch.Tensor,
) -> torch.Tensor:
    """One launch of the row-indexed replica pick: (token row) % replicas of the
    logical expert, the same on every rank. Same result and dtype as the torch path
    in expert_location_dispatch for valid ids; an id outside [0, num_logical) (e.g. a
    -1 padded slot) or one without replicas maps to -1."""
    topk_ids = topk_ids.contiguous()
    output = torch.empty_like(topk_ids)
    numel = topk_ids.numel()
    if numel:
        _eplb_map_rank_invariant_kernel[(triton.cdiv(numel, 256),)](
            topk_ids,
            logical_to_all_physical_map,
            num_valid,
            output,
            numel,
            logical_to_all_physical_map.shape[0],
            logical_to_all_physical_map.stride(0),
            TOP_K=topk_ids.shape[-1] if topk_ids.dim() > 1 else 1,
            BLOCK=256,
        )
    return output


def eplb_map_and_record(
    topk_ids: torch.Tensor,
    dispatch: Optional[torch.Tensor],
    load_buffer: torch.Tensor,
    num_token_non_padded: Optional[torch.Tensor],
) -> torch.Tensor:
    topk_ids = topk_ids.contiguous()
    output = torch.empty_like(topk_ids)
    _launch_map_record_hist(
        topk_ids,
        load_buffer,
        dispatch=dispatch,
        output=output,
        num_token_non_padded=num_token_non_padded,
    )
    return output


def record_physical_counts(topk_ids: torch.Tensor, load_buffer: torch.Tensor) -> None:
    _launch_map_record_hist(topk_ids.contiguous(), load_buffer)


__all__ = [
    "eplb_map_and_record",
    "eplb_map_rank_invariant",
    "record_physical_counts",
]


@triton.jit
def _mask_record_ids(
    ids,
    live,
    output,
    size,
    first: tl.constexpr,
    count: tl.constexpr,
    top_k: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(ids + offs, offs < size, other=-1)
    valid = (offs // top_k < tl.load(live)) & (value >= first) & (value < first + count)
    tl.store(output + offs, tl.where(valid, value, -1), offs < size)


def mask_record_ids(
    ids: torch.Tensor, live: torch.Tensor, first: int, count: int
) -> torch.Tensor:
    ids = ids.contiguous()
    if not ids.is_cuda:
        valid = (
            (torch.arange(ids.shape[0], device=ids.device)[:, None] < live)
            & (ids >= first)
            & (ids < first + count)
        )
        return ids.masked_fill(~valid, -1)
    output = torch.empty_like(ids)
    _mask_record_ids[(triton.cdiv(ids.numel(), 256),)](
        ids, live, output, ids.numel(), first, count, ids.shape[-1], BLOCK=256
    )
    return output

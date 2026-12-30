"""NPU routing masks and physical padding IDs."""

from __future__ import annotations

import functools
import weakref

import torch

from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.utils.device import is_npu


@functools.cache
def get_padding_expert_ids(
    topk: int, device: torch.device, *, expert_start: int, num_experts: int
) -> torch.Tensor:
    # Dispatch needs distinct physical IDs even for zero-weight rows.
    ids = torch.arange(
        expert_start, expert_start + topk, dtype=torch.int32, device=device
    )
    # When a shard is narrower than Top-K, wrap the last rank onto rank zero.
    if expert_start + topk > num_experts:
        ids.remainder_(num_experts)
    return ids


_ROW_INDICES: dict[tuple[torch.device, int], torch.Tensor] = {}


def _row_indices(rows: int, device: torch.device) -> torch.Tensor:
    # Keep old buckets alive for captured graphs that still read them.
    capacity = 1 << (rows - 1).bit_length()
    key = (device, capacity)
    index = _ROW_INDICES.get(key)
    if index is None:
        index = torch.arange(capacity, dtype=torch.int32, device=device)
        if not (is_npu() and torch.npu.is_current_stream_capturing()):
            _ROW_INDICES[key] = index
    return index[:rows]


def get_num_token_non_padded() -> torch.Tensor | None:
    if not has_forward_context():
        return None
    get_bound = get_forward_context().moe_num_token_non_padded
    return get_bound() if get_bound is not None else None


_MASK_CACHE: dict[tuple, torch.Tensor] = {}
_MASK_CACHE_OWNER: weakref.ReferenceType | None = None
_MASK_CACHE_CAPTURING = False


def _mask_cache_for_current_forward() -> dict[tuple, torch.Tensor] | None:
    global _MASK_CACHE_OWNER, _MASK_CACHE_CAPTURING

    if not has_forward_context():
        return None
    # Each forward binds a fresh getter, even when it reuses the same tensors.
    # Nested contexts within the forward share that getter.
    owner = get_forward_context().moe_num_token_non_padded
    if owner is None:
        return None

    # Capture must record the mask ops. Eager may reuse the same buffers with new data.
    capturing = is_npu() and torch.npu.is_current_stream_capturing()
    same_forward = _MASK_CACHE_OWNER is not None and _MASK_CACHE_OWNER() is owner
    if same_forward and _MASK_CACHE_CAPTURING == capturing:
        return _MASK_CACHE

    try:
        _MASK_CACHE_OWNER = weakref.ref(owner)
    except TypeError:
        return None
    _MASK_CACHE_CAPTURING = capturing
    _MASK_CACHE.clear()
    return _MASK_CACHE


def get_active_mask(
    rows: int,
    num_token_non_padded: torch.Tensor,
    dtype: torch.dtype = torch.int8,
) -> torch.Tensor:
    cache = _mask_cache_for_current_forward()
    key = (rows, num_token_non_padded.device, num_token_non_padded.data_ptr(), dtype)
    if cache is not None and key in cache:
        return cache[key]

    mask = (_row_indices(rows, num_token_non_padded.device) < num_token_non_padded).to(
        dtype
    )
    if cache is not None:
        cache[key] = mask
    return mask


def get_image_mask(
    rows: int, input_ids: torch.Tensor, image_token_id: int
) -> torch.Tensor:
    cache = _mask_cache_for_current_forward()
    key = ("image", rows, input_ids, image_token_id)
    if cache is not None and key in cache:
        return cache[key]

    mask = (input_ids[:rows] == image_token_id).contiguous()
    if cache is not None:
        cache[key] = mask
    return mask

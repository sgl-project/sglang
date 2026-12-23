# SPDX-License-Identifier: Apache-2.0
"""Bulk GPU staging gather/scatter for page-row KV pools (MiniMax M3.1 NVFP4).

Packs all page-row buffers (main NVFP4 KV slab, NVFP4 sparse index K slab,
and optional draft KV buffers) for a chunk of scattered pages into one
contiguous GPU staging slab so Mooncake transfers the entire chunk (main KV +
index K + draft KV) in a SINGLE bulk RDMA WRITE WQE instead of
``O(num_entries * num_runs)`` tiny scatter-gather WQEs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from sglang.srt.utils import (
    create_device_event,
    create_device_stream,
    device_stream_context,
)

logger = logging.getLogger(__name__)

# Device-cached metadata tables keyed by (device_index, entry_ptrs, entry_row_bytes).
_META_CACHE: Dict[
    Tuple[Optional[int], Tuple[int, ...], Tuple[int, ...]],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


@triton.jit
def _page_row_gather_kernel(
    entry_ptrs,
    entry_row_u32,
    entry_off_u32,
    page_indices,
    staging_ptr,
    page_stride_u32,
    BLOCK_U32: tl.constexpr,
):
    """Gather scattered [entry, page, row_bytes] -> contiguous [page_slot, entry, row_bytes]."""
    page_slot = tl.program_id(0)
    entry_id = tl.program_id(1)

    pool_page = tl.load(page_indices + page_slot).to(tl.int64)
    row_u32 = tl.load(entry_row_u32 + entry_id).to(tl.int64)
    off_u32 = tl.load(entry_off_u32 + entry_id).to(tl.int64)
    entry_base = tl.load(entry_ptrs + entry_id).to(tl.pointer_type(tl.int32))

    src_row = entry_base + pool_page * row_u32
    dst_row = staging_ptr + page_slot.to(tl.int64) * page_stride_u32 + off_u32

    src_row = tl.multiple_of(src_row, 4)
    dst_row = tl.multiple_of(dst_row, 4)

    for base in range(0, row_u32, BLOCK_U32):
        offs = base + tl.arange(0, BLOCK_U32)
        mask = offs < row_u32
        vals = tl.load(src_row + offs, mask=mask)
        tl.store(dst_row + offs, vals, mask=mask)


@triton.jit
def _page_row_scatter_kernel(
    entry_ptrs,
    entry_row_u32,
    entry_off_u32,
    page_indices,
    staging_ptr,
    page_stride_u32,
    BLOCK_U32: tl.constexpr,
):
    """Scatter contiguous [page_slot, entry, row_bytes] -> scattered [entry, page, row_bytes]."""
    page_slot = tl.program_id(0)
    entry_id = tl.program_id(1)

    pool_page = tl.load(page_indices + page_slot).to(tl.int64)
    row_u32 = tl.load(entry_row_u32 + entry_id).to(tl.int64)
    off_u32 = tl.load(entry_off_u32 + entry_id).to(tl.int64)
    entry_base = tl.load(entry_ptrs + entry_id).to(tl.pointer_type(tl.int32))

    src_row = staging_ptr + page_slot.to(tl.int64) * page_stride_u32 + off_u32
    dst_row = entry_base + pool_page * row_u32

    src_row = tl.multiple_of(src_row, 4)
    dst_row = tl.multiple_of(dst_row, 4)

    for base in range(0, row_u32, BLOCK_U32):
        offs = base + tl.arange(0, BLOCK_U32)
        mask = offs < row_u32
        vals = tl.load(src_row + offs, mask=mask)
        tl.store(dst_row + offs, vals, mask=mask)


def collect_page_row_staging_entries(
    kv_pool: Any,
    draft_kv_pool: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Collect ordered page-row tensors for MiniMax M3.1 NVFP4 bulk staging.

    Order (must match identically on prefill and decode):
      1. main_kv_pool.rows (60 layers, [num_pages, main_row_bytes] uint8)
      2. index_k_pool.rows (60 layers, [num_pages, index_row_bytes] uint8)
      3. draft_kv_pool.k_buffer + draft_kv_pool.v_buffer (optional, contiguous)

    Returns None when ``kv_pool`` is not a compatible NVFP4 page-row pool.
    """
    main_pool = getattr(kv_pool, "main_pool", None) or getattr(
        kv_pool, "main_kv_pool", None
    )
    index_pool = getattr(kv_pool, "index_k_pool", None)
    if main_pool is None or not getattr(main_pool, "is_minimax_m3_nvfp4_main", False):
        return None
    if index_pool is not None and not getattr(
        index_pool, "is_minimax_m3_nvfp4_index", False
    ):
        return None

    page_size = int(main_pool.page_size)
    entries: List[torch.Tensor] = []
    entry_row_bytes: List[int] = []

    for row in main_pool.rows:
        if not row.is_contiguous():
            return None
        entries.append(row)
        entry_row_bytes.append(int(main_pool.row_bytes))

    has_index_k = index_pool is not None
    if index_pool is not None:
        if int(index_pool.page_size) != page_size:
            return None
        for row in index_pool.rows:
            if not row.is_contiguous():
                return None
            entries.append(row)
            entry_row_bytes.append(int(index_pool.row_bytes))

    if draft_kv_pool is not None:
        k_bufs = getattr(draft_kv_pool, "k_buffer", None)
        v_bufs = getattr(draft_kv_pool, "v_buffer", None)
        if not k_bufs or not v_bufs:
            return None
        for buf in list(k_bufs) + list(v_bufs):
            if not buf.is_contiguous():
                return None
            draft_row_bytes = int(buf.stride(0) * buf.element_size() * page_size)
            if draft_row_bytes <= 0 or buf.nbytes < draft_row_bytes:
                return None
            entries.append(buf)
            entry_row_bytes.append(draft_row_bytes)

    if not entries:
        return None

    device = entries[0].device
    if device.type != "cuda" or device.index is None:
        return None

    entry_ptrs: List[int] = []
    entry_offsets: List[int] = []
    offset = 0
    for tensor, row_bytes in zip(entries, entry_row_bytes):
        if tensor.device != device:
            return None
        ptr = int(tensor.data_ptr())
        if ptr % 16 != 0 or row_bytes % 16 != 0:
            logger.warning(
                "[PageRowStaging] Unaligned buffer ptr=0x%x row_bytes=%d; declining",
                ptr,
                row_bytes,
            )
            return None
        entry_ptrs.append(ptr)
        entry_offsets.append(offset)
        offset += row_bytes

    return {
        "mode": "page_row",
        "entries": entries,
        "entry_ptrs": entry_ptrs,
        "entry_row_bytes": entry_row_bytes,
        "entry_offsets": entry_offsets,
        "bytes_per_page": offset,
        "page_size": page_size,
        "has_index_k": has_index_k,
        "device": device,
        "slot_layer_ids": [],
    }


def _get_device_meta(
    info: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device: torch.device = info["device"]
    ptrs = tuple(info["entry_ptrs"])
    row_bytes = tuple(info["entry_row_bytes"])
    key = (device.index, ptrs, row_bytes)
    cached = _META_CACHE.get(key)
    if cached is not None:
        return cached

    # Build on an auxiliary stream so pageable->device copies never stall forward.
    with device_stream_context(create_device_stream(device)):
        ptrs_t = torch.tensor(ptrs, dtype=torch.int64, device=device)
        row_u32_t = torch.tensor(
            [rb // 4 for rb in row_bytes], dtype=torch.int32, device=device
        )
        off_u32_t = torch.tensor(
            [off // 4 for off in info["entry_offsets"]], dtype=torch.int64, device=device
        )
    cached = (ptrs_t, row_u32_t, off_u32_t)
    _META_CACHE[key] = cached
    return cached


def gather_page_row_to_staging(
    info: Dict[str, Any],
    src_page_indices: Any,
    staging_buffer: Any,
) -> int:
    """Gather ``src_page_indices`` into ``staging_buffer``; returns total bytes."""
    num_pages = len(src_page_indices)
    bytes_per_page = int(info["bytes_per_page"])
    total_bytes = num_pages * bytes_per_page
    if num_pages == 0:
        return 0
    if not staging_buffer.fits(total_bytes):
        raise ValueError(
            f"Prefill staging buffer too small: need {total_bytes}, have {staging_buffer.size_bytes}"
        )

    device: torch.device = info["device"]
    assert staging_buffer.buffer.device == device, (
        f"Page-row buffers on {device} vs staging on {staging_buffer.buffer.device}"
    )
    assert staging_buffer.data_ptr % 16 == 0, "Staging buffer must be 16-byte aligned"

    ptrs_t, row_u32_t, off_u32_t = _get_device_meta(info)
    gather_stream = staging_buffer.get_gather_stream()
    producer_stream = staging_buffer.producer_stream()
    ev = create_device_event(device)
    ev.record(producer_stream)
    gather_stream.wait_event(ev)

    if isinstance(src_page_indices, torch.Tensor):
        pages_cpu = src_page_indices.to(dtype=torch.int64)
    else:
        pages_cpu = torch.from_numpy(np.asarray(src_page_indices, dtype=np.int64))

    with device_stream_context(gather_stream):
        pages_gpu = pages_cpu.to(device=device, non_blocking=True)
        staging_u32 = staging_buffer.buffer[:total_bytes].view(torch.int32)
        grid = (num_pages, len(info["entry_ptrs"]))
        _page_row_gather_kernel[grid](
            ptrs_t,
            row_u32_t,
            off_u32_t,
            pages_gpu,
            staging_u32,
            bytes_per_page // 4,
            BLOCK_U32=1024,
        )
    gather_stream.synchronize()
    return total_bytes


def scatter_staging_to_page_row(
    staging_view: torch.Tensor,
    info: Dict[str, Any],
    dst_page_indices: torch.Tensor,
) -> None:
    """Scatter ``staging_view`` asynchronously on the caller's active stream."""
    num_pages = int(dst_page_indices.numel())
    if num_pages == 0:
        return
    bytes_per_page = int(info["bytes_per_page"])
    total_bytes = num_pages * bytes_per_page
    device: torch.device = info["device"]
    assert staging_view.device == device, (
        f"Staging view on {staging_view.device} vs page-row buffers on {device}"
    )
    assert staging_view.data_ptr() % 16 == 0, "Staging view must be 16-byte aligned"

    ptrs_t, row_u32_t, off_u32_t = _get_device_meta(info)
    pages_gpu = dst_page_indices.to(device=device, dtype=torch.int64, non_blocking=True)
    staging_u32 = staging_view[:total_bytes].view(torch.int32)
    grid = (num_pages, len(info["entry_ptrs"]))
    _page_row_scatter_kernel[grid](
        ptrs_t,
        row_u32_t,
        off_u32_t,
        pages_gpu,
        staging_u32,
        bytes_per_page // 4,
        BLOCK_U32=1024,
    )

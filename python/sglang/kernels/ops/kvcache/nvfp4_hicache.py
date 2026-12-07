# SPDX-License-Identifier: Apache-2.0
"""Opaque page-row transfers for paged MiniMax NVFP4 caches."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_hip_runtime,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Sixteen 16 B loads in flight per lane measured fastest on B300 PCIe for MSA
# rows: ~51 GB/s H2D and ~52 GB/s D2H, vs 46 / 35 GB/s with 8 / 32 per lane.
_VECS_PER_LANE = 16
_BLOCK_SIZE = 512


@functools.cache
def _block_quota(device_index: int) -> int:
    # Two CTAs saturate B300 PCIe. NVLink-C2C needs eight: on GB300 with four
    # GPUs loading at once, ~173 GB/s per GPU vs ~78 GB/s with two, close to the
    # copy engine's ~185. MI350X needs 16 or more (measured on gfx950).
    if is_hip_runtime():
        return 32
    from cuda.bindings import driver

    # Only a coherent host link (NVLink-C2C) serves GPU reads of host memory
    # through the host page tables; B300 and GB300 share an SM version.
    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    err, uses_host_page_tables = driver.cuDeviceGetAttribute(attr, device_index)
    c2c = err == driver.CUresult.CUDA_SUCCESS and uses_host_page_tables == 1
    return 8 if c2c else 2


@cache_once
def _jit_page_row_module(*, load: bool, block_quota: int) -> Module:
    args = make_cpp_args(load, _VECS_PER_LANE, _BLOCK_SIZE, block_quota)
    return load_jit(
        "page_row",
        *args,
        cuda_files=["kvcacheio/page_row.cuh"],
        cuda_wrappers=[("run", f"&PageRowKernel<{args}>::run")],
    )


def warmup_page_row_transfer(device: torch.device) -> None:
    """Compile both directions before requests can submit transfers, so compile
    errors surface at pool construction rather than mid-serving."""
    block_quota = _block_quota(device.index)
    _jit_page_row_module(load=True, block_quota=block_quota)
    _jit_page_row_module(load=False, block_quota=block_quota)


def transfer_page_rows(
    host_ptrs: torch.Tensor,
    device_ptrs: torch.Tensor,
    host_pages: torch.Tensor,
    device_pages: torch.Tensor,
    *,
    host_stride: int,
    device_stride: int,
    row_bytes: int,
    load: bool,
) -> None:
    """Copy ``row_bytes`` per (layer, page) on the current stream.

    ``host_ptrs`` / ``device_ptrs`` are CUDA uint64 ``[layers]`` row-0 addresses
    (host addresses are mapped pinned memory); page ``p`` of a layer starts at
    ``ptr + p * stride``. Pages are validated, same-device CUDA int32/int64 ids.
    Bases, strides and ``row_bytes`` must be 128-byte aligned. The caller owns
    buffers and indices until its stream completion event fires.
    """
    if host_pages.numel() == 0 or host_ptrs.numel() == 0:
        return
    block_quota = _block_quota(host_pages.device.index)
    _jit_page_row_module(load=load, block_quota=block_quota).run(
        host_ptrs,
        device_ptrs,
        host_pages,
        device_pages,
        host_stride,
        device_stride,
        row_bytes,
    )


@triton.jit
def _validate_pages(
    HI, DI, HP, DP, VALID, N, HC, DC, HS: tl.constexpr, DS: tl.constexpr
):
    offset = tl.program_id(0) * 1024 + tl.arange(0, 1024)
    mask = offset < N
    start = offset // 128 * 128
    h = tl.load(HI + offset * HS, mask, 0).to(tl.int64)
    d = tl.load(DI + offset * DS, mask, 0).to(tl.int64)
    hs = tl.load(HI + start * HS, mask, 0).to(tl.int64)
    ds = tl.load(DI + start * DS, mask, 0).to(tl.int64)
    valid = (
        (hs % 128 == 0)
        & (ds % 128 == 0)
        & (h == hs + offset % 128)
        & (d == ds + offset % 128)
        & (h >= 0)
        & (h < HC)
        & (d >= 0)
        & (d < DC)
    )
    tl.store(VALID + tl.program_id(0), tl.sum((valid | ~mask).to(tl.int32), 0) == 1024)
    first = mask & (offset % 128 == 0)
    tl.store(HP + offset // 128, hs // 128, first)
    tl.store(DP + offset // 128, ds // 128, first)


def prepare_nvfp4_pages(host_indices, device_indices, host_capacity, device_capacity):
    """Validate full 128-token pages on one CUDA device, then return their IDs."""
    if (
        host_indices.ndim != 1
        or device_indices.ndim != 1
        or host_indices.numel() != device_indices.numel()
        or host_indices.numel() % 128
    ):
        raise ValueError(
            "MiniMax NVFP4 HiCache transfers require equal, full-page index lists."
        )
    if any(
        x.dtype not in (torch.int32, torch.int64)
        for x in (host_indices, device_indices)
    ):
        raise ValueError("MiniMax NVFP4 HiCache requires integer indices.")
    if not host_indices.is_cuda or host_indices.device != device_indices.device:
        raise ValueError("NVFP4 page preparation requires same-device CUDA indices.")
    count = host_indices.numel()
    h = torch.empty(count // 128, device=host_indices.device, dtype=host_indices.dtype)
    d = torch.empty(
        count // 128, device=device_indices.device, dtype=device_indices.dtype
    )
    if count:
        flags = torch.empty(
            triton.cdiv(count, 1024), device=host_indices.device, dtype=torch.bool
        )
        _validate_pages[(flags.numel(),)](
            host_indices,
            device_indices,
            h,
            d,
            flags,
            count,
            host_capacity,
            device_capacity,
            host_indices.stride(0),
            device_indices.stride(0),
            num_warps=4,
        )
        torch._assert_async(
            flags.all(),
            "MiniMax NVFP4 HiCache requires aligned, ordered, in-range full pages.",
        )
    return h, d

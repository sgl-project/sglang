#
# Copyright (c) 2026 Cambricon Technologies Co., Ltd. All Rights Reserved.
# Adapted from SGLang-MLU for in-place translation through paged KV tables.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""MLU Triton implementation of the in-place DSA top-k page-table transform."""

from functools import cache

import torch
import triton
import triton.language as tl


@triton.jit
def _topk_page_table_transform_kernel(
    indices,
    page_table,
    row_batch,
    num_rows,
    indices_stride,
    table_stride,
    TOPK: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MASK_PADDING: tl.constexpr,
    WIDE_INDICES: tl.constexpr,
    WIDE_TABLE: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tiles_k = tl.cdiv(TOPK, BLOCK_K)
    tasks = tl.cdiv(num_rows, BLOCK_ROWS) * tiles_k
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        rows = (task // tiles_k) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        cols = (task % tiles_k) * BLOCK_K + tl.arange(0, BLOCK_K)
        active = (rows[:, None] < num_rows) & (cols[None, :] < TOPK)
        # A large prefill can span >2 GiB of indices with a small page table.
        index_rows = rows.to(tl.int64) if WIDE_INDICES else rows
        ptrs = indices + index_rows[:, None] * indices_stride + cols[None, :]
        pos = tl.load(ptrs, mask=active, other=0)
        if row_batch is not None:
            req = tl.load(row_batch + rows, mask=rows < num_rows, other=0)
        else:
            req = rows
        req = req.to(tl.int64) if WIDE_TABLE else req.to(tl.int32)
        valid = active
        if MASK_PADDING:
            valid = active & (pos >= 0)
            pos = tl.maximum(pos, 0)
        page = tl.load(
            page_table + req[:, None] * table_stride + pos // PAGE_SIZE,
            mask=valid,
            other=0,
            cache_modifier=".ca",
        )
        slots = page * PAGE_SIZE + pos % PAGE_SIZE
        if MASK_PADDING:
            slots = tl.where(valid, slots, -1)
        tl.store(ptrs, slots, mask=active)


@cache
def _device_info(device_index: int) -> tuple[int, int]:
    from triton.backends.mlu import driver

    props = driver.BangUtils().get_device_properties(device_index)
    cores = int(props["cluster_num"]) * int(props["core_num_per_cluster"])
    return cores, int(props["isa_version"])


def topk_page_table_transform_(
    indices: torch.Tensor,
    page_table: torch.Tensor,
    row_batch: torch.Tensor | None,
    page_size: int,
    *,
    mask_padding: bool = True,
) -> torch.Tensor:
    """Replace int32 TMO positions in place with physical slots, preserving -1.

    Each prefill row uses a contiguous row_batch to select its request. Decode
    passes the matching page-table slice directly. Both matrices have unit
    column stride. Only disable masking when every position is valid.
    """
    num_rows, topk = indices.shape
    if not indices.numel():
        return indices
    cores, isa = _device_info(indices.device.index)
    if num_rows <= 4:
        br, bk = 1, 512 if isa >= 600 else 256
    elif num_rows <= 16:
        br, bk = 1, 1024
    elif num_rows <= 32:
        br, bk = 1, 2048
    else:
        br, bk = (4, 2048) if isa >= 600 else (8, 1024)
    tasks = triton.cdiv(num_rows, br) * triton.cdiv(topk, bk)
    index_bytes = num_rows * indices.stride(0) * indices.element_size()
    table_bytes = page_table.shape[0] * page_table.stride(0) * page_table.element_size()
    _topk_page_table_transform_kernel[(min(tasks, cores),)](
        indices,
        page_table,
        row_batch,
        num_rows,
        indices.stride(0),
        page_table.stride(0),
        TOPK=topk,
        PAGE_SIZE=page_size,
        MASK_PADDING=mask_padding,
        WIDE_INDICES=index_bytes >= 2**31,
        WIDE_TABLE=table_bytes >= 2**31,
        BLOCK_ROWS=br,
        BLOCK_K=bk,
        num_warps=1,
        num_stages=3 if row_batch is not None and num_rows >= 1024 else 1,
    )
    return indices

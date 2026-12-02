# Copyright 2023-2026 SGLang Team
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
# ==============================================================================
"""Stores K and V rows into paged per-layer buffers.

A paged buffer is ``(pages, page_size, head_num, head_dim)``: pages a page
stride apart, a page's rows a row stride apart, each row contiguous. Token
``loc`` is row ``loc % page_size`` of page ``loc // page_size``.
"""

import torch
import triton
import triton.language as tl

from sglang.srt.platforms import current_platform


def paged_kv_strides(buffer: torch.Tensor, page_size: int):
    """``(page_stride, row_stride)`` in elements of a paged K or V buffer."""
    assert buffer.dim() == 4 and buffer.shape[1] == page_size, (
        f"expected a paged buffer (pages, {page_size}, head_num, head_dim); got "
        f"shape {tuple(buffer.shape)}"
    )
    assert buffer.stride(2) == buffer.shape[3] and buffer.stride(3) == 1, (
        f"a paged KV buffer holds one contiguous row per token; got strides "
        f"{buffer.stride()}"
    )
    return buffer.stride(0), buffer.stride(1)


@triton.jit
def _store_kv_rows_paged_kernel(
    k_ptr,  # in: [N, K_ROW]
    v_ptr,  # in: [N, V_ROW]
    k_buffer_ptr,  # out: paged K rows
    v_buffer_ptr,  # out: paged V rows
    loc_ptr,  # in: [N] token ids
    k_stride,
    v_stride,
    k_page_stride,
    k_row_stride,
    v_page_stride,
    v_row_stride,
    K_ROW: tl.constexpr,
    V_ROW: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    loc = tl.load(loc_ptr + pid).to(tl.int64)
    page = loc // PAGE_SIZE
    tok = loc % PAGE_SIZE

    offs_k = tl.arange(0, BLOCK_K)
    mask_k = offs_k < K_ROW
    key = tl.load(k_ptr + pid * k_stride + offs_k, mask=mask_k)
    tl.store(
        k_buffer_ptr + page * k_page_stride + tok * k_row_stride + offs_k,
        key,
        mask=mask_k,
    )

    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V_ROW
    value = tl.load(v_ptr + pid * v_stride + offs_v, mask=mask_v)
    tl.store(
        v_buffer_ptr + page * v_page_stride + tok * v_row_stride + offs_v,
        value,
        mask=mask_v,
    )


def store_kv_rows_paged(
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    loc: torch.Tensor,
) -> None:
    """Writes row ``i`` of ``k`` and ``v`` at token ``loc[i]`` of the paged
    ``k_buffer`` and ``v_buffer``; ``k`` and ``v`` are in the buffers' dtype.

    One launch stores both row families of a multi-head layer, of any dtype
    and any K and V widths; off CUDA it indexes in torch. The MLA paged writer
    (`mla_buffer.set_mla_kv_buffer_triton`) stores one latent row per token."""
    n = int(loc.numel())
    if n == 0:
        return
    page_size = k_buffer.shape[1]
    k_page_stride, k_row_stride = paged_kv_strides(k_buffer, page_size)
    v_page_stride, v_row_stride = paged_kv_strides(v_buffer, page_size)
    k_rows = k.reshape(n, -1)
    v_rows = v.reshape(n, -1)
    assert k_rows.dtype == k_buffer.dtype and v_rows.dtype == v_buffer.dtype, (
        f"rows {k_rows.dtype}/{v_rows.dtype} do not match the buffers "
        f"{k_buffer.dtype}/{v_buffer.dtype}"
    )
    k_row = k_buffer.shape[2] * k_buffer.shape[3]
    v_row = v_buffer.shape[2] * v_buffer.shape[3]
    assert k_rows.shape[1] == k_row and v_rows.shape[1] == v_row, (
        f"rows of {k_rows.shape[1]}/{v_rows.shape[1]} elements do not match the "
        f"buffers' {k_row}/{v_row}"
    )
    if not (loc.is_cuda and current_platform.capabilities.supports_triton):
        ids = loc.reshape(-1).to(torch.int64)
        page = torch.div(ids, page_size, rounding_mode="floor")
        tok = ids % page_size
        k_buffer[page, tok] = k_rows.view(n, *k_buffer.shape[2:])
        v_buffer[page, tok] = v_rows.view(n, *v_buffer.shape[2:])
        return
    if k_rows.stride(1) != 1:
        k_rows = k_rows.contiguous()
    if v_rows.stride(1) != 1:
        v_rows = v_rows.contiguous()
    _store_kv_rows_paged_kernel[(n,)](
        k_rows,
        v_rows,
        k_buffer,
        v_buffer,
        loc,
        k_rows.stride(0),
        v_rows.stride(0),
        k_page_stride,
        k_row_stride,
        v_page_stride,
        v_row_stride,
        K_ROW=k_row,
        V_ROW=v_row,
        PAGE_SIZE=page_size,
        BLOCK_K=triton.next_power_of_2(k_row),
        BLOCK_V=triton.next_power_of_2(v_row),
    )

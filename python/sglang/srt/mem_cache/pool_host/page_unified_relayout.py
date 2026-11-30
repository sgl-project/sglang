# SPDX-License-Identifier: Apache-2.0
"""Torch relayout for the ``page_unified`` host layout.

Ascend has no JIT relayout kernel, so the page-unified write-back and load-back
are expressed as plain torch gathers, permutations and copies. The byte orders
they produce and consume are exactly ``PageUnifiedLayout.page_dims``:

    MHA: (head_group, layer, 2, page_size, head_in_group, head_dim)  K=0, V=1
    MLA: (layer, page_size, head_dim)

so a page is interchangeable with the one the CUDA kernels or L3 storage wrote.

Every function operates on a bounded chunk of whole pages: ``staging`` holds the
chunk in unified order, device buffers are page-major device allocations
(``(pages, page_size, ...)`` per layer, the shape Ascend's contiguous KV
buffers use), and ``host_buffer`` is the pool's unified ``kv_buffer``. Callers
chunk by ``staging_page_capacity``; a chunk must start on a page boundary.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch

from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout


def _to_device(index: torch.Tensor, device: torch.device) -> torch.Tensor:
    if index.device != device:
        index = index.to(device=device, non_blocking=False)
    return index


def _host_page_list(host_page_ids: torch.Tensor) -> list[int]:
    # Host pages address the CPU unified buffer, so the ids must be CPU even
    # when the controller left the transfer's host indices on the device.
    return host_page_ids.tolist()


def mha_write_back_chunk(
    *,
    layout: PageUnifiedLayout,
    device_k_layers: Sequence[torch.Tensor],
    device_v_layers: Sequence[torch.Tensor],
    device_page_ids: torch.Tensor,
    host_page_ids: torch.Tensor,
    staging: torch.Tensor,
    host_buffer: torch.Tensor,
) -> None:
    """Relayout one chunk of device pages into unified order and copy it out."""
    pages = int(host_page_ids.numel())
    if pages == 0:
        return
    if len(device_k_layers) != layout.layer_num:
        raise ValueError(
            f"page_unified page has {layout.layer_num} layers, device has "
            f"{len(device_k_layers)}"
        )
    page_size = layout.page_size
    head_group_num = layout.head_group_num
    heads_per_group = layout.heads_per_group
    head_dim = layout.head_dim
    device_pages = _to_device(device_page_ids, staging.device)

    for layer_id, (device_k, device_v) in enumerate(
        zip(device_k_layers, device_v_layers)
    ):
        k_rows = (
            device_k.index_select(0, device_pages)
            .reshape(pages, page_size, head_group_num, heads_per_group, head_dim)
            .permute(0, 2, 1, 3, 4)
        )
        staging[:pages, :, layer_id, 0].copy_(k_rows)
        v_rows = (
            device_v.index_select(0, device_pages)
            .reshape(pages, page_size, head_group_num, heads_per_group, head_dim)
            .permute(0, 2, 1, 3, 4)
        )
        staging[:pages, :, layer_id, 1].copy_(v_rows)

    for index, page in enumerate(_host_page_list(host_page_ids)):
        host_buffer[page].copy_(staging[index], non_blocking=True)


def mha_load_layer(
    *,
    layout: PageUnifiedLayout,
    device_k_layer: torch.Tensor,
    device_v_layer: torch.Tensor,
    device_page_ids: torch.Tensor,
    host_page_ids: torch.Tensor,
    host_buffer: torch.Tensor,
    host_layer_id: int,
) -> None:
    """Relayout one host layer of a page chunk back into device pages."""
    pages = int(host_page_ids.numel())
    if pages == 0:
        return
    page_size = layout.page_size
    host_pages = _host_page_list(host_page_ids)

    # Per host page the layer cell is (head_group, 2, page_size, head_in_group,
    # head_dim); take one component and fold head groups back into head rows.
    # The stack allocates pageable memory, so the upload below is synchronous
    # and the reshape that follows it is the only host-side copy.
    k_cpu = torch.stack([host_buffer[page][:, host_layer_id, 0] for page in host_pages])
    v_cpu = torch.stack([host_buffer[page][:, host_layer_id, 1] for page in host_pages])
    device_rows_shape = (pages, page_size, *device_k_layer.shape[2:])
    k_cpu = k_cpu.permute(0, 2, 1, 3, 4).reshape(device_rows_shape)
    v_cpu = v_cpu.permute(0, 2, 1, 3, 4).reshape(device_rows_shape)

    device_pages = _to_device(device_page_ids, device_k_layer.device)
    device_k_layer.index_copy_(0, device_pages, k_cpu.to(device_k_layer.device))
    device_v_layer.index_copy_(0, device_pages, v_cpu.to(device_v_layer.device))


def mla_write_back_chunk(
    *,
    layout: PageUnifiedLayout,
    native_k_layers: Sequence[torch.Tensor],
    native_v_layers: Optional[Sequence[torch.Tensor]],
    k_width: int,
    v_width: int,
    device_page_ids: torch.Tensor,
    host_page_ids: torch.Tensor,
    staging: torch.Tensor,
    host_buffer: torch.Tensor,
) -> None:
    """Relayout one chunk of device MLA pages into unified order and copy out."""
    pages = int(host_page_ids.numel())
    if pages == 0:
        return
    if len(native_k_layers) != layout.layer_num:
        raise ValueError(
            f"page_unified page has {layout.layer_num} layers, device has "
            f"{len(native_k_layers)}"
        )
    page_size = layout.page_size
    device_pages = _to_device(device_page_ids, staging.device)

    for layer_id in range(layout.layer_num):
        # A layer shard reserves the largest shard's rows; the rows this rank
        # does not own have no device buffer and keep no data.
        if native_k_layers[layer_id] is None:
            continue
        k_rows = native_k_layers[layer_id].index_select(0, device_pages)
        staging[:pages, layer_id, :, :k_width].copy_(
            k_rows.reshape(pages, page_size, k_width)
        )
        if v_width > 0:
            v_rows = native_v_layers[layer_id].index_select(0, device_pages)
            staging[:pages, layer_id, :, k_width:].copy_(
                v_rows.reshape(pages, page_size, v_width)
            )

    for index, page in enumerate(_host_page_list(host_page_ids)):
        host_buffer[page].copy_(staging[index], non_blocking=True)


def mla_load_layer(
    *,
    layout: PageUnifiedLayout,
    native_k_layer: torch.Tensor,
    native_v_layer: Optional[torch.Tensor],
    k_width: int,
    v_width: int,
    device_page_ids: torch.Tensor,
    host_page_ids: torch.Tensor,
    host_buffer: torch.Tensor,
    host_layer_id: int,
) -> None:
    """Relayout one host layer of an MLA page chunk back into device rows."""
    pages = int(host_page_ids.numel())
    if pages == 0:
        return
    page_size = layout.page_size
    host_pages = _host_page_list(host_page_ids)

    # MLA page blocks put a layer's whole (page_size, dim) cell contiguously.
    # The stack allocates pageable memory, so this upload is synchronous.
    staged = torch.stack([host_buffer[page][host_layer_id] for page in host_pages])
    staged = staged.to(native_k_layer.device)
    device_pages = _to_device(device_page_ids, native_k_layer.device)
    native_k_layer.index_copy_(
        0,
        device_pages,
        staged[:, :, :k_width].contiguous().reshape(pages, page_size, 1, k_width),
    )
    if v_width > 0:
        native_v_layer.index_copy_(
            0,
            device_pages,
            staged[:, :, k_width:].contiguous().reshape(pages, page_size, 1, v_width),
        )

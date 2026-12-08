# SPDX-License-Identifier: Apache-2.0
"""GPU staging for page-unified head-group objects in direct linkers.

When a rank holds several kv-head groups, each store object is one head group
of a page, ordered by layer, K/V, then token. Read in place from the
token-major pool, an object is one range per (layer, K/V, token), each a single
head group's row, and per-range costs swamp the link. Staging repacks pages on
the GPU into HiCache's page_unified byte order, so the store moves one range
per object: whole objects for offload and prefetch, one layer group of each
object for layer-wise loads.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from queue import Queue

import numpy as np
import torch

from sglang.kernels.ops.kvcache.hicache import (
    relayout_page_unified_lf,
    transfer_hicache_one_layer_page_unified_lf,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.utils import get_device_module

device_module = get_device_module()

# HBM per direction: one region for offloads, one split into load slots.
DEFAULT_STAGING_MB = 128
# CTAs per load-back copy. The TMA kernel scales with them; 32 scatter a page
# block several times faster than a 400 Gb/s link delivers it (0.5-0.8 TB/s on
# H200) while leaving most SMs to the forward. The relayout kernel needs many
# CTAs per SM to hide latency, so it takes the full grid, as HiCache's
# write-back does: about 0.3 ms per 512 MiB on H200.
LOAD_BACK_BLOCK_QUOTA = 32


class LinkerPageStaging:
    """Page-unified staging for one dense MHA KV entry cut into head groups.

    One allocation holds an offload region of whole page blocks and a load
    region split into slots, so the offload thread and each load worker own
    their memory. The store reads and writes only this allocation.
    """

    def __init__(
        self,
        entry: DevicePoolEntry,
        head_group_num: int,
        *,
        num_layers: int,
        region_bytes: int,
        load_slots: int,
        load_layers: int,
        max_objects: int,
    ):
        buffers = entry.components[0]
        self.k_buffers, self.v_buffers = buffers[0::2], buffers[1::2]
        first = self.k_buffers[0]
        self.page_size = entry.page_size
        self.layout = layout = PageUnifiedLayout(
            page_size=entry.page_size,
            layer_num=num_layers,
            head_num=first.shape[1],
            head_group_num=head_group_num,
            head_dim=first.shape[2],
            itemsize=first.element_size(),
        )
        self.device = first.device
        self.is_cuda = first.is_cuda
        self.max_objects = max_objects
        # Whole layer cells keep every slot base aligned for the copy kernels.
        cell = layout.layer_bytes
        self.slot_bytes = region_bytes // load_slots // cell * cell
        self.offload_pages = min(
            region_bytes // layout.bytes_per_page, max_objects // head_group_num
        )
        if self.offload_pages < 1 or self.slot_pages(load_layers) < 1:
            raise ValueError(
                f"Linker staging of {region_bytes / (1 << 20):g} MiB per direction "
                f"cannot hold a {layout.bytes_per_page / (1 << 20):g} MiB page and "
                f"a {load_layers}-layer group in each of {load_slots} load slots; "
                "raise linker_staging_mb."
            )
        offload_bytes = self.offload_pages * layout.bytes_per_page
        self.buffer = torch.empty(
            (offload_bytes + load_slots * self.slot_bytes) // layout.itemsize,
            dtype=first.dtype,
            device=self.device,
        )
        self._load_base = offload_bytes // layout.itemsize
        self.offload = self.buffer[: self._load_base].view(
            layout.page_dims(self.offload_pages)
        )
        blocks = self.offload.view(self.offload_pages, head_group_num, -1)
        # One pointer per object, a page's head groups in order: the order of
        # the page's unified key suffixes.
        self.offload_entry = DevicePoolEntry(
            name=entry.name,
            indices_from_pool=entry.indices_from_pool,
            device_pool=None,
            components=[[blocks[:, group]] for group in range(head_group_num)],
            layer_mapping={layer: 0 for layer in range(num_layers)},
            page_size=entry.page_size,
            rows_are_pages=True,
            packed=False,
        )
        self.offload_stream = None
        self._slot_streams = [None] * load_slots
        if self.is_cuda:
            self.k_ptrs, self.v_ptrs = (
                torch.tensor(
                    [b.data_ptr() for b in part], dtype=torch.uint64, device=self.device
                )
                for part in (self.k_buffers, self.v_buffers)
            )
            self.offload_stream = device_module.Stream(device=self.device)
            self._slot_streams = [
                device_module.Stream(device=self.device) for _ in range(load_slots)
            ]
        self._free_slots: Queue[int] = Queue()
        for slot in range(load_slots):
            self._free_slots.put(slot)

    def token_slots(self, pages: int) -> torch.Tensor:
        """Staging token slots of the first ``pages`` offload page blocks."""
        return torch.arange(pages * self.page_size)

    def gather(self, pages: torch.Tensor) -> None:
        """Repack device ``pages`` into the first offload page blocks, then wait."""
        if not self.is_cuda:
            _gather_reference(
                self.offload, self.k_buffers, self.v_buffers, pages, self.page_size
            )
            return
        with device_module.stream(self.offload_stream):
            relayout_page_unified_lf(
                self.k_ptrs, self.v_ptrs, pages.to(self.device), self.offload
            )
        self.offload_stream.synchronize()

    def slot_pages(self, layers: int) -> int:
        """Pages a load slot holds for ``layers`` layers of every head group."""
        groups = self.layout.head_group_num
        per_page = groups * layers * self.layout.layer_bytes
        return min(self.slot_bytes // per_page, self.max_objects // groups)

    @contextmanager
    def load_slot(self, layers: int) -> Iterator[tuple[torch.Tensor, object]]:
        """Borrow a load slot as page blocks of ``layers`` layers, with its stream."""
        slot = self._free_slots.get()
        try:
            layout = self.layout
            dims = (
                self.slot_pages(layers),
                layout.head_group_num,
                layers,
                2,
                layout.page_size,
                layout.heads_per_group,
                layout.head_dim,
            )
            start = self._load_base + slot * self.slot_bytes // layout.itemsize
            view = self.buffer[start : start + math.prod(dims)].view(dims)
            yield view, self._slot_streams[slot]
        finally:
            self._free_slots.put(slot)

    def object_ranges(self, view: torch.Tensor, pages: int) -> tuple[list, list]:
        """One (ptr, size) per whole object of the first ``pages`` page blocks."""
        size = view[0, 0].nbytes
        objects = pages * self.layout.head_group_num
        base = view.data_ptr()
        return [base + i * size for i in range(objects)], [size] * objects

    def read_ranges(
        self, view: torch.Tensor, pages: int, layers: range
    ) -> tuple[list, list, list]:
        """One range per object: layers ``layers`` of each head group, which
        lands as the object's block in a ``len(layers)``-layer slot view."""
        cell = self.layout.layer_bytes
        size = len(layers) * cell
        objects = pages * self.layout.head_group_num
        base = view.data_ptr()
        return (
            [[base + i * size] for i in range(objects)],
            [[size]] * objects,
            [[layers.start * cell]] * objects,
        )

    def scatter(
        self,
        view: torch.Tensor,
        starts: Sequence[int] | np.ndarray,
        layers: range,
        stream,
    ) -> None:
        """Write the first page blocks of ``view`` (layers ``layers``) to the
        pool pages whose first tokens are ``starts``, then wait."""
        rows = (
            torch.as_tensor(np.asarray(starts, dtype=np.int64))[:, None]
            + torch.arange(self.page_size)
        ).reshape(-1)
        if not self.is_cuda:
            _scatter_reference(view, self.k_buffers, self.v_buffers, rows, layers)
            return
        with device_module.stream(stream):
            dst = rows.to(self.device)
            src = torch.arange(len(rows), device=self.device)
            for index, layer in enumerate(layers):
                transfer_hicache_one_layer_page_unified_lf(
                    self.k_buffers[layer],
                    self.v_buffers[layer],
                    view,
                    src,
                    dst,
                    index,
                    block_quota=LOAD_BACK_BLOCK_QUOTA,
                )
        stream.synchronize()


def _gather_reference(staging, k_buffers, v_buffers, pages, page_size) -> None:
    """The relayout kernel's byte order, for pools off CUDA."""
    pages = torch.as_tensor(pages).cpu()
    rows = (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)
    count, groups = len(pages), staging.shape[1]
    for layer, pair in enumerate(zip(k_buffers, v_buffers, strict=True)):
        for kv, buffer in enumerate(pair):
            block = buffer[rows].view(count, page_size, groups, -1, buffer.shape[-1])
            staging[:count, :, layer, kv] = block.transpose(1, 2)


def _scatter_reference(staging, k_buffers, v_buffers, rows, layers) -> None:
    """The load-back kernel's effect, for pools off CUDA."""
    page_size = staging.shape[4]
    count = len(rows) // page_size
    for index, layer in enumerate(layers):
        for kv, buffer in enumerate((k_buffers[layer], v_buffers[layer])):
            block = staging[:count, :, index, kv].transpose(1, 2)
            buffer[rows] = block.reshape(len(rows), *buffer.shape[1:])

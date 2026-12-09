# SPDX-License-Identifier: Apache-2.0
"""GPU staging for page-unified head-group objects in direct linkers.

When a rank holds several kv-head groups, each store object is one head group
of a page, ordered by layer, K/V, then token. Read in place from the
token-major pool, an object is one range per (layer, K/V, token), each a single
head group's row, and per-range costs swamp the link. Staging repacks pages on
the GPU into HiCache's page_unified byte order, so the store moves one range
per object: whole objects for offload and prefetch, one layer group of each
object for layer-wise loads.

Two parts:

* A ``StagingLayout`` owns one byte order: the shape of a staged block, the
  kernel that gathers device pages into it and the one that scatters it back.
  ``PageUnifiedMHAStagingLayout`` and ``PageUnifiedMLAStagingLayout``
  implement page_unified.
* ``LinkerPageStaging`` owns the memory: one allocation cut into equal slots
  that offloads and loads borrow alike, so neither direction holds HBM the
  other cannot use.
"""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import torch

from sglang.kernels.ops.kvcache.hicache import (
    relayout_page_unified_lf,
    relayout_page_unified_mla_lf,
    transfer_hicache_one_layer_mla_page_unified_lf,
    transfer_hicache_one_layer_page_unified_lf,
)
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.pool_host.page_unified import PageUnifiedLayout
from sglang.srt.utils import get_device_module

device_module = get_device_module()

# HBM for all slots together; offloads and loads share it.
DEFAULT_STAGING_MB = 256
# CTAs per load-back copy. The TMA kernel scales with them; 32 scatter a page
# block several times faster than a 400 Gb/s link delivers it (0.5-0.8 TB/s on
# H200) while leaving most SMs to the forward. The relayout kernel needs many
# CTAs per SM to hide latency, so it takes the full grid, as HiCache's
# write-back does: about 0.3 ms per 512 MiB on H200.
LOAD_BACK_BLOCK_QUOTA = 32


class StagingLayout(ABC):
    """One staged byte order and the kernels that fill and drain it.

    The contract ``LinkerPageStaging`` relies on: a staged page is
    ``objects_per_page`` contiguous object blocks, and each object block holds
    its layers one after another, ``object_layer_bytes`` each. Any layer range
    of any object is then one run, and ``view_dims`` is the C-contiguous shape
    of that order for a given page and layer count.
    """

    page_size: int
    num_layers: int
    # Store objects one page splits into, one per unified key suffix: the
    # head groups under MHA, the whole page under MLA.
    objects_per_page: int
    # One layer of one object: every component and token of the page.
    object_layer_bytes: int
    dtype: torch.dtype
    device: torch.device

    @property
    def itemsize(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def block_bytes(self, layers: int) -> int:
        """One staged page holding ``layers`` layers of every object."""
        return self.objects_per_page * layers * self.object_layer_bytes

    @property
    def bytes_per_page(self) -> int:
        return self.block_bytes(self.num_layers)

    @abstractmethod
    def view_dims(self, pages: int, layers: int) -> tuple[int, ...]:
        """Shape of ``pages`` staged pages of ``layers`` layers."""

    @abstractmethod
    def gather(self, view: torch.Tensor, pages: torch.Tensor) -> None:
        """Write every layer of device ``pages`` into the first page blocks of
        ``view``, on the current stream."""

    @abstractmethod
    def scatter(self, view: torch.Tensor, rows: torch.Tensor, layers: range) -> None:
        """Write the first page blocks of ``view``, holding ``layers``, to the
        pool token ``rows`` (whole pages, in order), on the current stream."""

    def _validate(self) -> None:
        if self.device.type != "cuda":
            raise ValueError(
                f"{type(self).__name__}: staging copies run on CUDA, not {self.device}."
            )
        dims = self.view_dims(1, self.num_layers)
        if math.prod(dims) * self.itemsize != self.bytes_per_page:
            raise ValueError(
                f"{type(self).__name__}: view_dims {dims} disagree with "
                f"{self.bytes_per_page} bytes per page."
            )


class PageUnifiedMHAStagingLayout(StagingLayout):
    """page_unified MHA: (page, head_group, layer, 2, page_size, head_in_group, dim)."""

    def __init__(
        self,
        k_buffers: Sequence[torch.Tensor],
        v_buffers: Sequence[torch.Tensor],
        *,
        head_group_num: int,
        page_size: int,
    ):
        if len(k_buffers) != len(v_buffers) or not k_buffers:
            raise ValueError("Expected one K and one V buffer per layer.")
        self.k_buffers, self.v_buffers = list(k_buffers), list(v_buffers)
        first = self.k_buffers[0]
        self.page_layout = layout = PageUnifiedLayout(
            page_size=page_size,
            layer_num=len(self.k_buffers),
            head_num=first.shape[1],
            head_group_num=head_group_num,
            head_dim=first.shape[2],
            itemsize=first.element_size(),
        )
        self.page_size = page_size
        self.num_layers = layout.layer_num
        self.objects_per_page = head_group_num
        self.object_layer_bytes = layout.layer_bytes
        self.dtype, self.device = first.dtype, first.device
        self.k_ptrs, self.v_ptrs = (
            torch.tensor(
                [b.data_ptr() for b in part], dtype=torch.uint64, device=self.device
            )
            for part in (self.k_buffers, self.v_buffers)
        )
        self._validate()

    def view_dims(self, pages: int, layers: int) -> tuple[int, ...]:
        layout = self.page_layout
        return (
            pages,
            layout.head_group_num,
            layers,
            2,
            layout.page_size,
            layout.heads_per_group,
            layout.head_dim,
        )

    def gather(self, view: torch.Tensor, pages: torch.Tensor) -> None:
        relayout_page_unified_lf(self.k_ptrs, self.v_ptrs, pages, view)

    def scatter(self, view: torch.Tensor, rows: torch.Tensor, layers: range) -> None:
        src = torch.arange(len(rows), device=rows.device)
        for index, layer in enumerate(layers):
            transfer_hicache_one_layer_page_unified_lf(
                self.k_buffers[layer],
                self.v_buffers[layer],
                view,
                src,
                rows,
                index,
                block_quota=LOAD_BACK_BLOCK_QUOTA,
            )


class PageUnifiedMLAStagingLayout(StagingLayout):
    """page_unified MLA: (page, layer, page_size, dim), one object per page."""

    def __init__(self, buffers: Sequence[torch.Tensor], *, page_size: int):
        if not buffers:
            raise ValueError("Expected one latent buffer per layer.")
        self.buffers = list(buffers)
        first = self.buffers[0]
        self.page_layout = layout = PageUnifiedLayout(
            page_size=page_size,
            layer_num=len(self.buffers),
            head_num=1,
            head_group_num=1,
            head_dim=first.shape[-1],
            itemsize=first.element_size(),
            is_mla=True,
        )
        self.page_size = page_size
        self.num_layers = layout.layer_num
        self.objects_per_page = 1
        self.object_layer_bytes = layout.layer_bytes
        self.dtype, self.device = first.dtype, first.device
        self.ptrs = torch.tensor(
            [b.data_ptr() for b in self.buffers],
            dtype=torch.uint64,
            device=self.device,
        )
        self._validate()

    def view_dims(self, pages: int, layers: int) -> tuple[int, ...]:
        return (pages, layers, self.page_layout.page_size, self.page_layout.head_dim)

    def gather(self, view: torch.Tensor, pages: torch.Tensor) -> None:
        relayout_page_unified_mla_lf(self.ptrs, pages, view)

    def scatter(self, view: torch.Tensor, rows: torch.Tensor, layers: range) -> None:
        src = torch.arange(len(rows), device=rows.device)
        for index, layer in enumerate(layers):
            transfer_hicache_one_layer_mla_page_unified_lf(
                self.buffers[layer],
                view,
                src,
                rows,
                index,
                block_quota=LOAD_BACK_BLOCK_QUOTA,
            )


def page_unified_staging_layout(
    entry: DevicePoolEntry, head_group_num: int, *, num_layers: int
) -> StagingLayout:
    """The page_unified staging layout of a dense KV entry, from its layer mapping.

    Staged layer ``i`` is the entry's ``i``-th mapped layer. An MHA layer maps
    to (K, V); an MLA layer to its one latent buffer. Entries carrying scale
    or draft buffers are not staged: page_unified has no place for them.
    """
    if len(entry.components) != 1:
        raise ValueError(f"Pool {entry.name}: staging expects one component.")
    buffers = entry.components[0]
    mapped = [entry.layer_mapping[layer] for layer in sorted(entry.layer_mapping)]
    if len(mapped) != num_layers:
        raise ValueError(
            f"Pool {entry.name} maps {len(mapped)} layers; staging expects "
            f"{num_layers}."
        )
    if all(isinstance(m, int) for m in mapped):
        if head_group_num != 1:
            raise ValueError("MLA pages have no head groups to stage.")
        return PageUnifiedMLAStagingLayout(
            [buffers[m] for m in mapped], page_size=entry.page_size
        )
    if all(not isinstance(m, int) and len(m) == 2 for m in mapped):
        return PageUnifiedMHAStagingLayout(
            [buffers[k] for k, _ in mapped],
            [buffers[v] for _, v in mapped],
            head_group_num=head_group_num,
            page_size=entry.page_size,
        )
    raise ValueError(
        f"Pool {entry.name}: page_unified staging supports plain K/V or MLA "
        "layers, not scale or draft buffers."
    )


class StagingSlot(NamedTuple):
    """A borrowed slot, viewed as ``pages`` page blocks of ``layers`` layers."""

    index: int
    view: torch.Tensor
    pages: int
    layers: int
    stream: object


class LinkerPageStaging:
    """Staging slots in one allocation, shared by offloads and loads.

    Every slot holds at least one whole page of every layer, so any slot
    serves an offload, a whole-object load or a layer-group load; a borrower
    only picks how many layers to view it as. ``reserved_load_slots`` slots
    are never handed to offloads, so a burst of write-backs cannot stall a
    load the forward waits on. The store reads and writes only this
    allocation, which ``offload_entry`` exposes as page rows.

    ``offload`` and ``load`` take any number of pages and move them a slot
    at a time, calling back into the store for each round::

        staging.offload(pages, lambda tokens, chunk: put(keys_of(chunk), tokens))
        staging.load(starts, layers, lambda ptrs, sizes, offsets, chunk: ...)

    The slot-level methods below them stay public for callers that spread
    one transfer's rounds over several workers.
    """

    def __init__(
        self,
        entry: DevicePoolEntry,
        layout: StagingLayout,
        *,
        slots: int,
        max_objects: int,
        region_bytes: int = DEFAULT_STAGING_MB << 20,
        reserved_load_slots: int | None = None,
    ):
        if reserved_load_slots is None:
            reserved_load_slots = 1 if slots > 1 else 0
        if slots < 1 or not 0 <= reserved_load_slots < slots:
            raise ValueError(
                f"Linker staging needs a slot offloads may use: slots={slots}, "
                f"reserved_load_slots={reserved_load_slots}."
            )
        self.layout = layout
        self.page_size = layout.page_size
        self.num_layers = layout.num_layers
        self.device = layout.device
        self.max_objects = max_objects
        self.reserved_load_slots = reserved_load_slots
        page_bytes = layout.bytes_per_page
        # No view may exceed max_objects, so memory past that many pages of
        # every layer would never be read: cap each slot there.
        self._max_pages = max_objects // layout.objects_per_page
        # Whole pages keep every slot base aligned for the copy kernels.
        self.slot_full_pages = min(region_bytes // slots // page_bytes, self._max_pages)
        if self.slot_full_pages < 1:
            raise ValueError(
                f"Linker staging of {region_bytes / (1 << 20):g} MiB cannot hold a "
                f"{page_bytes / (1 << 20):g} MiB page in each of {slots} slots "
                f"(max_objects={max_objects}); raise linker_staging_mb to at least "
                f"{slots * page_bytes / (1 << 20):g}."
            )
        self.slot_bytes = self.slot_full_pages * page_bytes
        self.buffer = torch.empty(
            slots * self.slot_bytes // layout.itemsize,
            dtype=layout.dtype,
            device=self.device,
        )
        blocks = self.buffer.view(
            slots * self.slot_full_pages, layout.objects_per_page, -1
        )
        # One pointer per object, a page's head groups in order: the order of
        # the page's unified key suffixes.
        self.offload_entry = DevicePoolEntry(
            name=entry.name,
            indices_from_pool=entry.indices_from_pool,
            device_pool=None,
            components=[[blocks[:, obj]] for obj in range(layout.objects_per_page)],
            layer_mapping={layer: 0 for layer in range(self.num_layers)},
            page_size=self.page_size,
            rows_are_pages=True,
            packed=False,
        )
        self._streams = [device_module.Stream(device=self.device) for _ in range(slots)]
        self._free = list(range(slots))
        self._cond = threading.Condition()

    @classmethod
    def page_unified(
        cls,
        entry: DevicePoolEntry,
        head_group_num: int,
        *,
        num_layers: int,
        **kwargs,
    ) -> LinkerPageStaging:
        return cls(
            entry,
            page_unified_staging_layout(entry, head_group_num, num_layers=num_layers),
            **kwargs,
        )

    @property
    def num_slots(self) -> int:
        return len(self._streams)

    @property
    def offload_pages(self) -> int:
        """Pages one offload slot gathers at a time."""
        return self.slot_pages(self.num_layers)

    def slot_pages(self, layers: int) -> int:
        """Pages a slot holds for ``layers`` layers of every object."""
        if not 0 < layers <= self.num_layers:
            raise ValueError(f"Cannot view a slot as {layers} layers.")
        return min(self.slot_bytes // self.layout.block_bytes(layers), self._max_pages)

    def load_slot(self, layers: int):
        """Borrow any free slot as page blocks of ``layers`` layers."""
        return self._borrow(layers, keep=0)

    def offload_slot(self):
        """Borrow a slot as whole pages, leaving the reserved slots to loads."""
        return self._borrow(self.num_layers, keep=self.reserved_load_slots)

    @contextmanager
    def _borrow(self, layers: int, keep: int) -> Iterator[StagingSlot]:
        pages = self.slot_pages(layers)
        with self._cond:
            self._cond.wait_for(lambda: len(self._free) > keep)
            index = self._free.pop()
        try:
            dims = self.layout.view_dims(pages, layers)
            start = index * self.slot_bytes // self.layout.itemsize
            view = self.buffer[start : start + math.prod(dims)].view(dims)
            yield StagingSlot(index, view, pages, layers, self._streams[index])
        finally:
            with self._cond:
                self._free.append(index)
                self._cond.notify_all()

    def offload(
        self,
        pages: torch.Tensor,
        put: Callable[[torch.Tensor, range], bool],
        ready=None,
    ) -> bool:
        """Gather device ``pages`` a slot at a time and hand each round to the store.

        ``put(tokens, chunk)`` stores the pages ``chunk`` indexes in ``pages``
        from ``offload_entry`` token slots ``tokens``; their keys are objects
        ``chunk.start * objects_per_page`` up to ``chunk.stop * objects_per_page``.
        The slot is reused once ``put`` returns, so ``put`` must block until the
        store has read it. Stops at the first failed round. ``ready`` is as for
        ``gather``.
        """
        step = self.offload_pages
        for start in range(0, len(pages), step):
            chunk = range(start, min(start + step, len(pages)))
            with self.offload_slot() as slot:
                self.gather(slot, pages[chunk.start : chunk.stop], ready)
                if not put(self.token_slots(slot, len(chunk)), chunk):
                    return False
        return True

    def load(
        self,
        starts: Sequence[int] | np.ndarray,
        layers: range,
        read: Callable[[list, list, list, range], bool],
    ) -> bool:
        """Read the pages whose first tokens are ``starts`` a slot at a time,
        then scatter layers ``layers`` of each round into the pool.

        ``read(ptrs, sizes, offsets, chunk)`` fills the slot from the store for
        the pages ``chunk`` indexes in ``starts``, one range per object as
        ``read_ranges`` gives it (whole objects when ``layers`` covers every
        layer), and must block until those bytes have landed. Stops at the
        first failed round.
        """
        step = self.slot_pages(len(layers))
        for start in range(0, len(starts), step):
            chunk = range(start, min(start + step, len(starts)))
            with self.load_slot(len(layers)) as slot:
                ptrs, sizes, offsets = self.read_ranges(slot, len(chunk), layers)
                if not read(ptrs, sizes, offsets, chunk):
                    return False
                self.scatter(slot, starts[chunk.start : chunk.stop], layers)
        return True

    def gather(self, slot: StagingSlot, pages: torch.Tensor, ready=None) -> None:
        """Repack device ``pages`` into the slot's first page blocks, then wait.

        The relayout reads the pool and ``pages`` on the slot's own stream.
        ``ready`` orders it after the writes that produced them: anything whose
        ``wait(stream)`` makes a stream wait, such as a CUDA event recorded on
        the producing stream. Without it, those writes must already be complete.
        """
        self._check(slot, len(pages), self.num_layers)
        with device_module.stream(slot.stream):
            if ready is not None:
                ready.wait(slot.stream)
            self.layout.gather(slot.view, pages.to(self.device))
        slot.stream.synchronize()

    def token_slots(self, slot: StagingSlot, pages: int) -> torch.Tensor:
        """``offload_entry`` token slots of the slot's first ``pages`` page blocks."""
        self._check(slot, pages, self.num_layers)
        first = slot.index * self.slot_full_pages * self.page_size
        return torch.arange(first, first + pages * self.page_size)

    def object_ranges(self, slot: StagingSlot, pages: int) -> tuple[list, list]:
        """One (ptr, size) per whole object of the first ``pages`` page blocks."""
        self._check(slot, pages, slot.layers)
        size = slot.layers * self.layout.object_layer_bytes
        objects = pages * self.layout.objects_per_page
        base = slot.view.data_ptr()
        return [base + i * size for i in range(objects)], [size] * objects

    def read_ranges(
        self, slot: StagingSlot, pages: int, layers: range
    ) -> tuple[list, list, list]:
        """One range per object: layers ``layers`` of each object, which lands
        as the object's block in a ``len(layers)``-layer slot."""
        self._check(slot, pages, len(layers))
        layer_bytes = self.layout.object_layer_bytes
        size = len(layers) * layer_bytes
        objects = pages * self.layout.objects_per_page
        base = slot.view.data_ptr()
        return (
            [[base + i * size] for i in range(objects)],
            [[size]] * objects,
            [[layers.start * layer_bytes]] * objects,
        )

    def scatter(
        self,
        slot: StagingSlot,
        starts: Sequence[int] | np.ndarray,
        layers: range,
    ) -> None:
        """Write the slot's first page blocks (layers ``layers``) to the pool
        pages whose first tokens are ``starts``, then wait."""
        self._check(slot, len(starts), len(layers))
        rows = (
            torch.as_tensor(np.asarray(starts, dtype=np.int64))[:, None]
            + torch.arange(self.page_size)
        ).reshape(-1)
        with device_module.stream(slot.stream):
            self.layout.scatter(slot.view, rows.to(self.device), layers)
        slot.stream.synchronize()

    @staticmethod
    def _check(slot: StagingSlot, pages: int, layers: int) -> None:
        if layers != slot.layers:
            raise ValueError(f"Slot viewed as {slot.layers} layers, not {layers}.")
        if not 0 <= pages <= slot.pages:
            raise ValueError(f"{pages} pages exceed the slot's {slot.pages}.")

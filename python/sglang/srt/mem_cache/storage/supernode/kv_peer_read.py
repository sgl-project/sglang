# SPDX-License-Identifier: Apache-2.0
"""Read KV pages out of a peer engine's GPU memory over NVLink (CUDA FABRIC handles).

The owner describes a FABRIC allocation with :func:`export_region`; its control
plane hands the descriptor bytes to a reader. :class:`KvPeerReader` maps it
read-only and copies pages into the caller's own destination buffers on a
private stream: by default with a page-index gather kernel on the SMs, or with
the copy engines (``copy_engine=True``).

Contract:

- A batch is checked as a whole before anything is enqueued: page bounds on both
  sides, alignment, that both ends of every destination buffer are memory of the
  reader's device, and that no destination is an imported region. A rejected
  batch (ValueError, or PeerReadError from a fail-stopped reader) touches nothing.
- The caller vouches that each destination buffer is its own memory and that the
  dst_pages of a group are distinct; one source page may go to several.
- Until a batch is released, the caller keeps its source pages unchanged and its
  destination pages allocated and free of other writers, including other reads.
- Groups of a batch complete in order, one event each.
- A failed batch is FAILED_DRAINED when the reader's stream then synchronizes
  cleanly, FAILED_UNCERTAIN otherwise. An uncertain batch fail-stops the reader
  and is never released, so its regions stay mapped for the life of the process.
- Any other error from read() comes from enqueueing: no batch is returned, and
  groups enqueued before it may have written their destinations. If the stream
  then drains, nothing is left in flight; otherwise the reader fail-stops as above.
- A descriptor is refused only when both fabric cliques are known and differ.
- The owner may reuse an exported allocation only after every reader it went to
  has released its batches on it and unmapped it.
"""

from __future__ import annotations

import enum
import functools
import math
import threading
import time
import uuid
from typing import Any, Optional, Sequence

import msgspec
import numpy as np
import torch
from cuda.bindings import driver as drv

from sglang.kernels.ops.kvcache.peer_page_gather import gather_pages
from sglang.srt.utils.cuda_vmm_utils import (
    check_drv,
    export_fabric_handle,
    get_gpu_fabric_clique,
    map_fabric_import,
    unmap_fabric_import,
)

# page_row.cuh copies 128-byte rows.
PAGE_ALIGN_BYTES = 128

_DESCRIPTOR_VERSION = 1
_FABRIC_HANDLE_BYTES = 64

# A GPU's fabric clique does not change while the process runs; NVML init is slow.
_fabric_clique = functools.cache(get_gpu_fabric_clique)


class ReadState(str, enum.Enum):
    IN_FLIGHT = "IN_FLIGHT"
    SUCCESS = "SUCCESS"
    FAILED_DRAINED = "FAILED_DRAINED"
    FAILED_UNCERTAIN = "FAILED_UNCERTAIN"


class PeerReadError(RuntimeError):
    pass


class PeerReadBusy(PeerReadError):
    """The batch or region is still in use."""


class PeerRegionDescriptor(msgspec.Struct, frozen=True):
    """What a reader needs to map one exported allocation. Opaque to the control plane."""

    version: int
    size: int
    fabric_handle: bytes
    # (cluster_uuid, clique_id) of the owner GPU; None when NVML could not tell.
    fabric_clique: Optional[tuple[bytes, int]] = None

    def to_bytes(self) -> bytes:
        return msgspec.msgpack.encode(self)

    @classmethod
    def from_bytes(cls, data: bytes) -> PeerRegionDescriptor:
        try:
            return msgspec.msgpack.decode(data, type=cls)
        except msgspec.DecodeError as error:
            raise ValueError(f"malformed peer region descriptor: {error}") from None


class PeerRegion(msgspec.Struct, frozen=True):
    """Reader-side handle of an imported region, valid until the reader unmaps it."""

    region_id: str
    size: int
    address: int


class PeerBuffer(msgspec.Struct, frozen=True):
    """One per-layer buffer: page ``p`` lives at ``src_offset + p * page_bytes`` in
    ``src_region`` and goes to ``dst_base + p * page_bytes`` on the reader."""

    src_region: PeerRegion
    src_offset: int
    dst_base: int
    page_bytes: int
    # Capacity of the destination buffer in pages; bounds dst_pages.
    dst_num_pages: int


class ReadGroup(msgspec.Struct, frozen=True):
    """Buffers that share one page list and complete together (typically a layer group).

    ``src_pages`` / ``dst_pages`` are equal-length integer page ids on the host
    (numpy array, CPU tensor or sequence); every buffer copies the same pages.
    """

    buffers: Sequence[PeerBuffer]
    src_pages: Any
    dst_pages: Any


class ReadStatus(msgspec.Struct, frozen=True):
    state: ReadState
    groups_done: int
    num_groups: int
    error: str = ""


class ReadBatch(msgspec.Struct, frozen=True):
    batch_id: str


class _GroupPlan(msgspec.Struct, frozen=True):
    regions: frozenset
    src_pages: Any  # int64 host arrays, shared by the group's launches
    dst_pages: Any
    # One kernel launch per page size: (page_bytes, src bases, dst bases).
    launches: list


class _Batch(msgspec.Struct):
    regions: frozenset
    num_groups: int
    events: list = []
    groups_done: int = 0
    state: ReadState = ReadState.IN_FLIGHT
    error: str = ""
    # Device launch tables; kept until no kernel of the batch can still read them.
    tables: Any = None
    # Active lock-free event.synchronize() waiters; SUCCESS is withheld until 0.
    syncing: int = 0


def export_region(handle, size: int, device: int) -> PeerRegionDescriptor:
    """Describe the FABRIC allocation ``handle`` of ``size`` bytes on ``device`` for readers.

    The allocation stays the caller's: it must not be freed or reused while any
    reader still maps it.
    """
    return PeerRegionDescriptor(
        version=_DESCRIPTOR_VERSION,
        size=size,
        fabric_handle=export_fabric_handle(handle),
        fabric_clique=_fabric_clique(device),
    )


def _checked_int(value, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not minimum <= value < 2**63
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**63)")
    return int(value)


def _as_pages(value, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            raise ValueError(f"{name} must be on the host; it is checked before launch")
        value = value.numpy()
    pages = np.asarray(value)
    if pages.ndim != 1 or pages.size == 0 or pages.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a non-empty 1-D integer array")
    # Own an independent int64 snapshot so caller mutations cannot race with checks.
    pages = np.array(pages, dtype=np.int64, copy=True)
    if int(pages.min()) < 0:
        raise ValueError(f"{name} has a negative page id")
    return pages


def _copy_segments(plan: _GroupPlan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src_pages, dst_pages = plan.src_pages, plan.dst_pages
    adjacent = (np.diff(src_pages) == 1) & (np.diff(dst_pages) == 1)
    starts = np.flatnonzero(np.concatenate(([True], ~adjacent)))
    run_pages = np.diff(np.append(starts, src_pages.size))
    srcs, dsts, sizes = [], [], []
    for page_bytes, src_bases, dst_bases in plan.launches:
        srcs.append((src_bases[:, None] + src_pages[starts] * page_bytes).ravel())
        dsts.append((dst_bases[:, None] + dst_pages[starts] * page_bytes).ravel())
        sizes.append(np.tile(run_pages * page_bytes, src_bases.size))
    return np.concatenate(srcs), np.concatenate(dsts), np.concatenate(sizes)


def _pointer_device(pointer: int) -> Optional[int]:
    attr = drv.CUpointer_attribute
    err, kind = drv.cuPointerGetAttribute(
        attr.CU_POINTER_ATTRIBUTE_MEMORY_TYPE, pointer
    )
    if err != drv.CUresult.CUDA_SUCCESS or int(kind) != int(
        drv.CUmemorytype.CU_MEMORYTYPE_DEVICE
    ):
        return None
    err, ordinal = drv.cuPointerGetAttribute(
        attr.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, pointer
    )
    return int(ordinal) if err == drv.CUresult.CUDA_SUCCESS else None


def _make_copy_attrs():
    copy_attrs = drv.CUmemcpyAttributes()
    copy_attrs.srcAccessOrder = (
        drv.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    )
    return copy_attrs


def _warmup_gather(
    device: torch.device, stream: torch.cuda.Stream, num_blocks: int
) -> None:
    with torch.cuda.stream(stream):
        buf = torch.zeros(2 * PAGE_ALIGN_BYTES, dtype=torch.uint8, device=device)
        bases = torch.tensor(
            [buf.data_ptr(), buf.data_ptr() + PAGE_ALIGN_BYTES],
            dtype=torch.int64,
            device=device,
        )
        page = torch.zeros(1, dtype=torch.int64, device=device)
        gather_pages(
            src_ptrs=bases[:1].view(torch.uint64),
            dst_ptrs=bases[1:].view(torch.uint64),
            src_pages=page,
            dst_pages=page,
            page_bytes=PAGE_ALIGN_BYTES,
            num_blocks=num_blocks,
        )
    stream.synchronize()


def _upload_tables(
    arrays: list[np.ndarray], device: torch.device
) -> tuple[torch.Tensor, ...]:
    host = torch.from_numpy(np.concatenate(arrays)).pin_memory()
    device_buf = host.to(device, non_blocking=True)
    return device_buf.split([array.size for array in arrays])


def _copy_batch(
    srcs: np.ndarray,
    dsts: np.ndarray,
    sizes: np.ndarray,
    copy_attrs,
    stream: torch.cuda.Stream,
) -> None:
    check_drv(
        drv.cuMemcpyBatchAsync(
            [drv.CUdeviceptr(address) for address in dsts.tolist()],
            [drv.CUdeviceptr(address) for address in srcs.tolist()],
            sizes.tolist(),
            sizes.size,
            [copy_attrs],
            [0],
            1,
            stream.cuda_stream,
        ),
        "cuMemcpyBatchAsync",
    )


def _record_event(stream: torch.cuda.Stream) -> torch.cuda.Event:
    event = torch.cuda.Event()
    event.record(stream)
    return event


def _batch_status(item: _Batch) -> ReadStatus:
    return ReadStatus(
        state=item.state,
        groups_done=item.groups_done,
        num_groups=item.num_groups,
        error=item.error,
    )


def _locked(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return call


class KvPeerReader:
    """Imports peer regions and reads pages out of them on one device.

    ``num_blocks`` is the gather's CTA budget: more blocks copy faster but take
    SMs from whatever else runs on the device. ``copy_engine=True`` copies with
    the copy engines instead and takes no SMs, but the driver submits every
    (buffer, run of adjacent pages) as its own copy, on the host, inside ``read``.
    """

    def __init__(
        self,
        device: int,
        num_blocks: int = 64,
        copy_engine: bool = False,
    ):
        self.device = _checked_int(device, "device")
        self._torch_device = torch.device("cuda", self.device)
        self._num_blocks = _checked_int(num_blocks, "num_blocks", 1)
        self._copy_engine = bool(copy_engine)
        self._copy_attrs = _make_copy_attrs() if self._copy_engine else None
        self._stream = torch.cuda.Stream(device=self._torch_device)
        if not self._copy_engine:
            _warmup_gather(
                self._torch_device, self._stream, num_blocks=self._num_blocks
            )
        self._clique = _fabric_clique(self.device)
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._regions: set[PeerRegion] = set()
        self._retired_regions: set[PeerRegion] = set()
        self._batches: dict[ReadBatch, _Batch] = {}
        self._fail_stop = ""

    @property
    def fail_stopped(self) -> bool:
        return bool(self._fail_stop)

    @_locked
    def import_region(self, desc: PeerRegionDescriptor) -> PeerRegion:
        self._check_alive()
        if not isinstance(desc, PeerRegionDescriptor):
            raise ValueError("expected a PeerRegionDescriptor")
        if desc.version != _DESCRIPTOR_VERSION:
            raise ValueError(f"unsupported descriptor version {desc.version}")
        if len(desc.fabric_handle) != _FABRIC_HANDLE_BYTES:
            raise ValueError("FABRIC handle must be 64 bytes")
        size = _checked_int(desc.size, "region size", 1)
        if (
            desc.fabric_clique is not None
            and self._clique is not None
            and tuple(desc.fabric_clique) != tuple(self._clique)
        ):
            raise PeerReadError("owner GPU is in a different NVLink fabric clique")
        address = map_fabric_import(
            desc.fabric_handle, size, self.device, read_only=True
        )
        region = PeerRegion(region_id=uuid.uuid4().hex, size=size, address=address)
        self._regions.add(region)
        return region

    @_locked
    def unmap(self, region: PeerRegion) -> None:
        """Unmap after every batch reading the region is released."""
        if region not in self._regions:
            raise ValueError("region is not mapped by this reader")
        if any(region in batch.regions for batch in self._batches.values()):
            raise PeerReadBusy("region has unreleased batches")
        # Remove from readable regions before driver unmap so a partial failure
        # can never leave a torn-down VA usable by new reads, while retaining it
        # in _retired_regions if driver cleanup raises so destination exclusion
        # still sees the VA range.
        self._regions.remove(region)
        try:
            unmap_fabric_import(region.address, region.size)
        except BaseException:
            self._retired_regions.add(region)
            raise

    def read(self, groups: Sequence[ReadGroup], producer_stream=None) -> ReadBatch:
        """Check ``groups`` and enqueue them in order; return before they complete.

        ``producer_stream`` (a stream of this device) is waited on first, for
        destinations it is still writing.
        """
        # Materialize caller iterables and page snapshots outside self._lock so
        # lazy generators (e.g. calling import_region) cannot self-deadlock.
        raw_groups = []
        for index, group in enumerate(groups):
            if not isinstance(group, ReadGroup) or group.buffers is None:
                raise ValueError(f"group {index}: expected a ReadGroup with buffers")
            buffers = tuple(group.buffers)
            if not buffers:
                raise ValueError(f"group {index}: expected a ReadGroup with buffers")
            src_pages = _as_pages(group.src_pages, "src_pages")
            dst_pages = _as_pages(group.dst_pages, "dst_pages")
            if src_pages.size != dst_pages.size:
                raise ValueError(
                    f"group {index}: src_pages and dst_pages differ in length"
                )
            raw_groups.append((buffers, src_pages, dst_pages))
        if not raw_groups:
            raise ValueError("empty read batch")
        with self._lock:
            self._check_alive()
            plans = [
                self._plan(buffers, src_pages, dst_pages, index)
                for index, (buffers, src_pages, dst_pages) in enumerate(raw_groups)
            ]
            handle = ReadBatch(batch_id=uuid.uuid4().hex)
            batch = _Batch(
                regions=frozenset().union(*(plan.regions for plan in plans)),
                num_groups=len(plans),
            )
            self._batches[handle] = batch  # holds its regions mapped until release
            try:
                self._enqueue(batch, plans, producer_stream)
            except BaseException as error:
                try:
                    drained = self._drained()
                except BaseException as drain_error:
                    self._enter_fail_stop(
                        f"enqueue failed ({error!r}) and drain interrupted ({drain_error!r})"
                    )
                    drain_error.add_note(
                        "the read did not drain; the reader is fail-stopped"
                    )
                    raise
                if drained:
                    del self._batches[handle]
                else:
                    self._enter_fail_stop(
                        f"enqueue failed and did not drain: {error!r}"
                    )
                    error.add_note("the read did not drain; the reader is fail-stopped")
                raise
            return handle

    @_locked
    def status(self, batch: ReadBatch) -> ReadStatus:
        item = self._batch(batch)
        self._poll(item)
        return _batch_status(item)

    def wait(self, batch: ReadBatch, timeout: Optional[float] = None) -> ReadStatus:
        """Block until the batch leaves IN_FLIGHT. On timeout raise TimeoutError and keep everything."""
        if timeout is not None and not 0 <= timeout < math.inf:
            raise ValueError("timeout must be finite and non-negative")
        if timeout is None:
            with self._cond:
                item = self._batch(batch)
                while item.state == ReadState.IN_FLIGHT and item.syncing > 0:
                    self._cond.wait()
                self._poll(item)
                if item.state != ReadState.IN_FLIGHT:
                    return _batch_status(item)
                last_event = item.events[-1]
                item.syncing += 1
            sync_error = None
            interrupted = False
            result = None
            try:
                last_event.synchronize()
            except RuntimeError as error:
                sync_error = error
            except BaseException:
                interrupted = True
                raise
            finally:
                with self._cond:
                    item.syncing -= 1
                    try:
                        if not interrupted:
                            if item.state == ReadState.IN_FLIGHT:
                                self._poll(item, sync_error=sync_error)
                            elif (
                                sync_error is not None
                                and item.state == ReadState.FAILED_UNCERTAIN
                            ):
                                detail = (
                                    f"sync failed after {item.groups_done} "
                                    f"confirmed groups: {sync_error}"
                                )
                                if item.error and detail not in item.error:
                                    item.error = f"{item.error}; {detail}"
                                elif not item.error:
                                    item.error = detail
                            result = _batch_status(item)
                    finally:
                        self._cond.notify_all()
            return result
        deadline = time.monotonic() + timeout
        pause = 20e-6
        with self._lock:
            item = self._batch(batch)
            self._poll(item)
            if item.state != ReadState.IN_FLIGHT:
                return _batch_status(item)
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError("read still in flight; nothing may be released")
            time.sleep(pause)
            pause = min(pause * 2, 1e-3)
            with self._lock:
                self._poll(item)
                if item.state != ReadState.IN_FLIGHT:
                    return _batch_status(item)

    @_locked
    def release(self, batch: ReadBatch) -> None:
        item = self._batch(batch)
        self._poll(item)
        if item.state not in (ReadState.SUCCESS, ReadState.FAILED_DRAINED):
            raise PeerReadBusy(f"batch is {item.state.value}; it cannot be released")
        del self._batches[batch]

    def _check_alive(self) -> None:
        if self._fail_stop:
            raise PeerReadError(f"reader fail-stopped: {self._fail_stop}")

    def _batch(self, batch) -> _Batch:
        item = self._batches.get(batch) if isinstance(batch, ReadBatch) else None
        if item is None:
            raise ValueError("unknown or released batch")
        return item

    def _plan(
        self,
        buffers: tuple[PeerBuffer, ...],
        src_pages: np.ndarray,
        dst_pages: np.ndarray,
        index: int,
    ) -> _GroupPlan:
        src_end, dst_end = int(src_pages.max()) + 1, int(dst_pages.max()) + 1
        bases: dict[int, tuple[list, list]] = {}
        regions = set()
        for buf in buffers:
            src_offset, dst_base, page_bytes = self._check_buffer(
                buf, index, src_end, dst_end
            )
            regions.add(buf.src_region)
            src_bases, dst_bases = bases.setdefault(page_bytes, ([], []))
            src_bases.append(buf.src_region.address + src_offset)
            dst_bases.append(dst_base)
        return _GroupPlan(
            regions=frozenset(regions),
            src_pages=src_pages,
            dst_pages=dst_pages,
            launches=[
                (page_bytes, np.array(src, np.int64), np.array(dst, np.int64))
                for page_bytes, (src, dst) in bases.items()
            ],
        )

    def _check_buffer(
        self, buf, index: int, src_end: int, dst_end: int
    ) -> tuple[int, int, int]:
        if not isinstance(buf, PeerBuffer):
            raise ValueError(f"group {index}: expected PeerBuffer entries")
        if buf.src_region not in self._regions:
            raise ValueError(
                f"group {index}: source region is not mapped by this reader"
            )
        src_offset = _checked_int(buf.src_offset, "src_offset")
        dst_base = _checked_int(buf.dst_base, "dst_base", 1)
        page_bytes = _checked_int(buf.page_bytes, "page_bytes", 1)
        capacity = _checked_int(buf.dst_num_pages, "dst_num_pages", 1)
        if (src_offset | dst_base | page_bytes) % PAGE_ALIGN_BYTES:
            raise ValueError(
                f"group {index}: offsets, bases and page sizes must be "
                f"{PAGE_ALIGN_BYTES}-byte aligned"
            )
        if src_offset + src_end * page_bytes > buf.src_region.size:
            raise ValueError(f"group {index}: source page beyond its region")
        if dst_end > capacity:
            raise ValueError(f"group {index}: destination page beyond the buffer")
        dst_limit = dst_base + capacity * page_bytes
        for pointer in (dst_base, dst_limit - 1):
            if _pointer_device(pointer) != self.device:
                raise ValueError(
                    f"group {index}: destination is not memory of device {self.device}"
                )
        # Imported regions are mapped read-only: a write there faults.
        if any(
            dst_base < region.address + region.size and region.address < dst_limit
            for region in self._regions | self._retired_regions
        ):
            raise ValueError(f"group {index}: destination is an imported region")
        return src_offset, dst_base, page_bytes

    def _enqueue(self, batch: _Batch, plans: list[_GroupPlan], producer_stream) -> None:
        stream = self._stream
        with torch.cuda.stream(stream):
            if producer_stream is not None:
                stream.wait_stream(producer_stream)
            if self._copy_engine:
                for plan in plans:
                    srcs, dsts, sizes = _copy_segments(plan)
                    _copy_batch(srcs, dsts, sizes, self._copy_attrs, stream)
                    batch.events.append(_record_event(stream))
            else:
                self._enqueue_gathers(batch, plans)

    def _enqueue_gathers(self, batch: _Batch, plans: list[_GroupPlan]) -> None:
        stream = self._stream
        arrays = []  # per group: its page lists, then each launch's base tables
        for plan in plans:
            arrays += [plan.src_pages, plan.dst_pages]
            for _, src_bases, dst_bases in plan.launches:
                arrays += [src_bases, dst_bases]
        batch.tables = _upload_tables(arrays, self._torch_device)
        tables = iter(batch.tables)
        for plan in plans:
            src_pages, dst_pages = next(tables), next(tables)
            for page_bytes, _, _ in plan.launches:
                gather_pages(
                    src_ptrs=next(tables).view(torch.uint64),
                    dst_ptrs=next(tables).view(torch.uint64),
                    src_pages=src_pages,
                    dst_pages=dst_pages,
                    page_bytes=page_bytes,
                    num_blocks=self._num_blocks,
                )
            batch.events.append(_record_event(stream))

    def _drained(self) -> bool:
        try:
            self._stream.synchronize()
        except RuntimeError:
            return False
        return True

    def _fail_batch(self, batch: _Batch, reason: str) -> None:
        batch.error = reason
        try:
            drained = self._drained()
        except BaseException as drain_error:
            self._enter_fail_stop(
                f"{reason}; stream drain interrupted ({drain_error!r})"
            )
            raise
        if drained:
            batch.state = ReadState.FAILED_DRAINED
        else:
            self._enter_fail_stop(batch.error)

    def _poll(self, batch: _Batch, sync_error: Optional[RuntimeError] = None) -> None:
        if batch.state != ReadState.IN_FLIGHT:
            return
        if sync_error is not None:
            self._fail_batch(batch, f"group {batch.groups_done}: {sync_error}")
            return
        if batch.syncing > 0:
            # Withhold progress and SUCCESS while a waiter is reconciling
            # synchronize() so a one-shot sync error cannot be masked.
            return
        while batch.groups_done < batch.num_groups:
            try:
                if not batch.events[batch.groups_done].query():
                    return
            except RuntimeError as error:  # CUDA reports a kernel failure here
                self._fail_batch(batch, f"group {batch.groups_done}: {error}")
                return
            batch.groups_done += 1
        batch.state = ReadState.SUCCESS
        batch.tables = None

    def _enter_fail_stop(self, reason: str) -> None:
        self._fail_stop = reason
        for batch in self._batches.values():
            if batch.state == ReadState.IN_FLIGHT:
                batch.state = ReadState.FAILED_UNCERTAIN
                batch.error = batch.error or f"reader fail-stopped: {reason}"
        self._cond.notify_all()

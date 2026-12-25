# SPDX-License-Identifier: Apache-2.0
"""Read and write KV pages across peer GPU or host-NUMA FABRIC mappings over NVLink.

An owner describes a FABRIC allocation with :func:`export_region` (stateless) or
:class:`KvPeerExporter` (tracked per-reader leases); its control plane hands the
descriptor bytes to a reader. :class:`KvPeerReader` maps it read-only or writable
and copies pages between imported regions and local GPU buffers on private
streams: by default with the page-row gather/scatter kernel on the SMs, or with
the copy engines (``copy_engine=True`` / ``copy_engine_writes=True``).

Contract:

- A batch is checked as a whole before anything is enqueued: page bounds on both
  sides, alignment, stride, that both ends of every local buffer are memory of
  the reader's device and outside imported regions, and that no destination
  overlaps within the batch or with another in-flight batch. A rejected batch
  (ValueError, PeerReadBusy, or PeerReadError from a fail-stopped reader) touches
  nothing.
- Until a batch is released, the caller keeps its source pages unchanged and its
  destination pages allocated and free of other writers.
- Groups of a batch record one event each. Multi-stream reads parallelize across
  distinct source regions while keeping each region serialized on one stream.
- A failed batch is FAILED_DRAINED when its streams then synchronize cleanly,
  FAILED_UNCERTAIN otherwise. An uncertain batch fail-stops the reader and is
  never released, so its regions stay mapped for the life of the process.
- Any other error from read() / write() comes from enqueueing: no batch is
  returned, and groups enqueued before it may have written their destinations.
  If the streams then drain, nothing is left in flight; otherwise the reader
  fail-stops as above.
- A descriptor is refused only when both fabric cliques are known and differ.
- The owner may reuse an exported allocation only after every reader it went to
  has released its batches on it and unmapped it.
"""

from __future__ import annotations

import enum
import functools
import math
import os
import threading
import time
import uuid
import zlib
from typing import Any, Optional, Sequence

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.kvcache.peer_page_gather import gather_pages, scatter_pages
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
_MAX_LEASE_TOMBSTONES = 4096
_MAX_BUFFER_SETS = 4096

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
    """The batch, destination, or region is still in use."""


class PeerRegionDescriptor(msgspec.Struct, frozen=True):
    """What a reader needs to map one exported allocation. Opaque to the control plane."""

    version: int
    size: int
    fabric_handle: bytes
    # (cluster_uuid, clique_id) of the owner GPU; None when NVML could not tell.
    fabric_clique: Optional[tuple[bytes, int]] = None
    owner_id: str = ""
    region_id: str = ""
    lease_id: str = ""
    writable: bool = False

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
    writable: bool = False


class PeerBuffer(msgspec.Struct, frozen=True):
    """One per-layer buffer of a read: page ``p`` lives at ``src_offset + p * src_stride``
    in ``src_region`` and goes to ``dst_base + p * page_bytes`` on the reader."""

    src_region: PeerRegion
    src_offset: int
    dst_base: int
    page_bytes: int
    # Capacity of the destination buffer in pages; bounds dst_pages.
    dst_num_pages: int
    # Bytes between source pages; 0 means page_bytes.
    src_stride: int = 0


class ReadGroup(msgspec.Struct, frozen=True):
    """Buffers that share one page list and complete together (typically a layer group).

    ``src_pages`` / ``dst_pages`` are equal-length integer page ids on the host
    (numpy array, CPU tensor or sequence); every buffer copies the same pages.
    """

    buffers: Sequence[PeerBuffer]
    src_pages: Any
    dst_pages: Any


class PeerWriteBuffer(msgspec.Struct, frozen=True):
    """One per-layer buffer of a write: page ``p`` at ``src_base + p * page_bytes`` on the
    reader goes to ``dst_offset + p * dst_stride`` in ``dst_region``, a writable import."""

    dst_region: PeerRegion
    dst_offset: int
    src_base: int
    page_bytes: int
    # Capacity of the source buffer in pages; bounds src_pages.
    src_num_pages: int
    # Bytes between destination pages; 0 means page_bytes.
    dst_stride: int = 0
    # Pages of the destination buffer; 0 means as many as fit in the region.
    dst_num_pages: int = 0


class WriteGroup(msgspec.Struct, frozen=True):
    """The write counterpart of :class:`ReadGroup`: ``src_pages`` are local page ids,
    ``dst_pages`` page ids in the destination buffers."""

    buffers: Sequence[PeerWriteBuffer]
    src_pages: Any
    dst_pages: Any


class ReadStatus(msgspec.Struct, frozen=True):
    state: ReadState
    groups_done: int
    num_groups: int
    error: str = ""


class ReadBatch(msgspec.Struct, frozen=True):
    batch_id: str


class _RegionEntry:
    __slots__ = ("region", "desc", "batches")

    def __init__(self, region: PeerRegion, desc: PeerRegionDescriptor):
        self.region = region
        self.desc = desc
        self.batches: set[str] = set()


class _BufferSet:
    """Validated ``ReadGroup.buffers`` or ``WriteGroup.buffers`` with cached GPU tables."""

    __slots__ = (
        "buffers",
        "load",
        "regions",
        "launches",
        "dst_ends",
        "local_spans",
        "src_limit",
        "dst_limit",
        "tables",
    )

    def __init__(
        self,
        buffers,
        load: bool,
        regions: tuple[str, ...],
        launches: list,
        dst_ends: dict[tuple, int],
        local_spans: tuple[tuple[int, int], ...],
        src_limit: int,
        dst_limit: int,
    ):
        self.buffers = buffers
        self.load = load
        self.regions = regions
        # [(page_bytes, peer_stride, peer_bases, local_bases)]
        self.launches = launches
        self.dst_ends = dst_ends
        self.local_spans = local_spans
        self.src_limit = src_limit
        self.dst_limit = dst_limit
        # Device views [(peer_ptrs, local_ptrs), ...] once uploaded, or None.
        self.tables: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None


class _GroupPlan:
    __slots__ = ("buffer_set", "peer_pages", "local_pages", "dst_sorted")

    def __init__(
        self,
        buffer_set: _BufferSet,
        peer_pages: np.ndarray,
        local_pages: np.ndarray,
        dst_sorted: np.ndarray,
    ):
        self.buffer_set = buffer_set
        self.peer_pages = peer_pages
        self.local_pages = local_pages
        self.dst_sorted = dst_sorted


class _Shape:
    """A batch's destination keys: key -> furthest end, key -> writing group indices."""

    __slots__ = ("sets", "ends", "users", "shared", "distinct")

    def __init__(self, sets: list[_BufferSet]):
        self.sets = sets
        self.ends: dict[tuple, int] = {}
        self.users: dict[tuple, list[int]] = {}
        for i, buffer_set in enumerate(sets):
            for key, end in buffer_set.dst_ends.items():
                self.users.setdefault(key, []).append(i)
                if end > self.ends.get(key, 0):
                    self.ends[key] = end
        self.shared = [users for users in self.users.values() if len(users) > 1]
        self.distinct = len({id(buffer_set) for buffer_set in sets})


class _Batch:
    __slots__ = (
        "public",
        "regions",
        "num_groups",
        "events",
        "last_on_stream",
        "streams",
        "destinations",
        "groups_done",
        "state",
        "error",
        "tables",
        "waiters",
        "syncing",
    )

    def __init__(
        self,
        public: ReadBatch,
        regions: list[_RegionEntry],
        num_groups: int,
        destinations: list[tuple[_BufferSet, np.ndarray]],
    ):
        self.public = public
        self.regions = regions
        self.num_groups = num_groups
        self.events: list[torch.cuda.Event] = []
        self.last_on_stream: dict[int, int] = {}
        self.streams: list[torch.cuda.Stream] = []
        self.destinations = destinations
        self.groups_done = 0
        self.state = ReadState.IN_FLIGHT
        self.error = ""
        # Device launch tables kept alive until no kernel of the batch can still read them.
        self.tables: list[Any] = []
        self.waiters = 0
        # Active lock-free event.synchronize() waiters; SUCCESS is withheld until 0.
        self.syncing = 0


def export_region(handle, size: int, device: int) -> PeerRegionDescriptor:
    """Describe the FABRIC allocation ``handle`` of ``size`` bytes on ``device`` for readers.

    The allocation stays the caller's: it must not be freed or reused while any
    reader still maps it.
    """
    size = _checked_int(size, "size", 1)
    device = _checked_int(device, "device")
    clique = _fabric_clique(device)
    return PeerRegionDescriptor(
        version=_DESCRIPTOR_VERSION,
        size=size,
        fabric_handle=export_fabric_handle(handle),
        fabric_clique=None if clique is None else (bytes(clique[0]), int(clique[1])),
    )


def _checked_int(value, name: str, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, np.integer))
        or not minimum <= value < 2**63
    ):
        raise ValueError(f"{name} must be an integer in [{minimum}, 2**63)")
    return int(value)


def _check_timeout(timeout: Optional[float]) -> Optional[float]:
    if timeout is None:
        return None
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 <= timeout < math.inf
    ):
        raise ValueError("timeout must be finite and non-negative")
    return time.monotonic() + timeout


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


def _page_info(value, name: str, cache: dict):
    hit = cache.get(id(value))
    if hit is not None and hit[0] is value:
        return hit[1]
    pages = _as_pages(value, name)
    ordered = np.sort(pages)
    duplicates = ordered.size > 1 and bool((ordered[1:] == ordered[:-1]).any())
    info = (pages, ordered, int(ordered[-1]), duplicates)
    cache[id(value)] = (value, info)
    return info


def _pages_within(size: int, offset: int, page_bytes: int, stride: int) -> int:
    room = size - offset - page_bytes
    return room // stride + 1 if room >= 0 else 0


def _check_geometry(
    index: int, page_bytes: int, stride: int, peer_offset: int, local_base: int
) -> None:
    if (page_bytes | stride | peer_offset | local_base) % PAGE_ALIGN_BYTES:
        raise ValueError(
            f"group {index}: offsets, bases, strides and page sizes must be "
            f"{PAGE_ALIGN_BYTES}-byte aligned"
        )
    if stride < page_bytes:
        raise ValueError(f"group {index}: the peer stride is shorter than a page")


def _lanes_apart(keys, stride: int) -> bool:
    lanes = sorted((key[1] % stride, key[2]) for key in keys)
    for (start, width), (following, _) in zip(lanes, lanes[1:]):
        if start + width > following:
            return False
    last, width = lanes[-1]
    return last + width <= lanes[0][0] + stride


def _first_overlap(ends: dict):
    # Return two destination keys whose pages may share a byte, or None.
    spaces: dict = {}
    for key in ends:
        spaces.setdefault(key[0], []).append(key)
    for keys in spaces.values():
        spans, families = [], {}
        for key in keys:
            if key[3] > key[2]:
                families.setdefault(key[3], []).append(key)
            else:
                spans.append((key[1], ends[key], key))
        for stride, members in families.items():
            if _lanes_apart(members, stride):
                start = min(key[1] for key in members)
                spans.append((start, max(ends[key] for key in members), members[0]))
            else:
                spans.extend((key[1], ends[key], key) for key in members)
        spans.sort(key=lambda span: span[:2])
        previous = None
        for span in spans:
            if previous is not None and span[0] < previous[1]:
                return previous[2], span[2]
            if previous is None or span[1] > previous[1]:
                previous = span
    return None


def _copy_segments(plan: _GroupPlan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    load = plan.buffer_set.load
    peer_pages, local_pages = plan.peer_pages, plan.local_pages
    adjacent = (np.diff(peer_pages) == 1) & (np.diff(local_pages) == 1)
    starts = np.flatnonzero(np.concatenate(([True], ~adjacent)))
    run_pages = np.diff(np.append(starts, peer_pages.size))
    srcs, dsts, sizes = [], [], []
    for page_bytes, stride, peer_bases, local_bases in plan.buffer_set.launches:
        if stride == page_bytes:
            peer_addrs = (peer_bases[:, None] + peer_pages[starts] * page_bytes).ravel()
            local_addrs = (
                local_bases[:, None] + local_pages[starts] * page_bytes
            ).ravel()
            seg_sizes = np.tile(run_pages * page_bytes, peer_bases.size)
        else:
            peer_addrs = (peer_bases[:, None] + peer_pages * stride).ravel()
            local_addrs = (local_bases[:, None] + local_pages * page_bytes).ravel()
            seg_sizes = np.full(peer_addrs.size, page_bytes, dtype=np.int64)
        if load:
            srcs.append(peer_addrs)
            dsts.append(local_addrs)
        else:
            srcs.append(local_addrs)
            dsts.append(peer_addrs)
        sizes.append(seg_sizes)
    return np.concatenate(srcs), np.concatenate(dsts), np.concatenate(sizes)


@functools.cache
def _cuda_driver():
    from cuda.bindings import driver as drv

    return drv


def _pointer_device(pointer: int, device: int = 0) -> Optional[int]:
    drv = _cuda_driver()
    err, ctx = drv.cuCtxGetCurrent()
    if err == drv.CUresult.CUDA_SUCCESS and not ctx:
        torch.cuda.set_device(device)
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
    drv = _cuda_driver()
    copy_attrs = drv.CUmemcpyAttributes()
    copy_attrs.srcAccessOrder = (
        drv.CUmemcpySrcAccessOrder.CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
    )
    return copy_attrs


def _warmup_kernel(
    device: torch.device, stream: torch.cuda.Stream, num_blocks: int, load: bool = True
) -> None:
    with torch.cuda.stream(stream):
        buf = torch.zeros(2 * PAGE_ALIGN_BYTES, dtype=torch.uint8, device=device)
        bases = torch.tensor(
            [buf.data_ptr(), buf.data_ptr() + PAGE_ALIGN_BYTES],
            dtype=torch.int64,
            device=device,
        )
        page = torch.zeros(1, dtype=torch.int64, device=device)
        fn = gather_pages if load else scatter_pages
        fn(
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
    drv = _cuda_driver()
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


def _wait_producer(stream: torch.cuda.Stream, producer) -> None:
    if isinstance(producer, torch.cuda.Event):
        stream.wait_event(producer)
    else:
        stream.wait_stream(producer)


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
        if os.getpid() != self._pid:
            raise PeerReadError("peer KV objects cannot be used across fork")
        with self._lock:
            return method(self, *args, **kwargs)

    return call


class KvPeerExporter:
    """Hands out tracked leases on the owner's FABRIC allocations.

    The allocation stays the caller's; it must not be freed or remapped while
    :meth:`outstanding` reports a lease on it. Writable leases are not exclusive:
    an allocation may have any number of them, alongside read leases.
    """

    def __init__(self, device: int):
        self.device = _checked_int(device, "device")
        self.owner_id = uuid.uuid4().hex
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._leases: dict[str, str] = {}
        self._clique = _fabric_clique(self.device)

    @_locked
    def export(
        self, handle, size: int, region_id: str, writable: bool = False
    ) -> PeerRegionDescriptor:
        """Issue one lease on ``handle`` of ``size`` bytes under ``region_id``."""
        size = _checked_int(size, "size", 1)
        if not isinstance(region_id, str) or not region_id:
            raise ValueError("region_id must be a non-empty string")
        if not isinstance(writable, bool):
            raise ValueError("writable must be a bool")
        clique = self._clique
        desc = PeerRegionDescriptor(
            version=_DESCRIPTOR_VERSION,
            size=size,
            fabric_handle=export_fabric_handle(handle),
            fabric_clique=None
            if clique is None
            else (bytes(clique[0]), int(clique[1])),
            owner_id=self.owner_id,
            region_id=region_id,
            lease_id=uuid.uuid4().hex,
            writable=writable,
        )
        self._leases[desc.lease_id] = region_id
        return desc

    @_locked
    def release_export(self, lease_id: str) -> None:
        """Call only after the reader acknowledged release and unmap of this lease."""
        if self._leases.pop(lease_id, None) is None:
            raise ValueError("unknown or already released lease")

    @_locked
    def outstanding(self, region_id: Optional[str] = None) -> int:
        if region_id is None:
            return len(self._leases)
        return sum(r == region_id for r in self._leases.values())


class KvPeerReader:
    """Imports peer regions on one device, reads pages out of them, and writes
    pages into regions imported writable.

    ``num_blocks`` is the gather/scatter kernel's CTA budget: more blocks copy
    faster but take SMs from concurrent compute. ``copy_engine=True`` copies
    with the copy engines instead; ``copy_engine_writes=True`` uses copy engines
    for writes only while keeping the SM gather kernel for reads.
    ``num_read_streams`` parallelizes reads across distinct source regions.
    """

    def __init__(
        self,
        device: int,
        num_blocks: int = 64,
        copy_engine: bool = False,
        num_read_streams: int = 1,
        copy_engine_writes: bool = False,
    ):
        self.device = _checked_int(device, "device")
        self._torch_device = torch.device("cuda", self.device)
        self._num_blocks = _checked_int(num_blocks, "num_blocks", 1)
        self._num_read_streams = _checked_int(num_read_streams, "num_read_streams", 1)
        self._copy_engine = bool(copy_engine)
        self._copy_engine_writes = bool(copy_engine_writes)
        self._copy_attrs = (
            _make_copy_attrs()
            if (self._copy_engine or self._copy_engine_writes)
            else None
        )
        self._stream = torch.cuda.Stream(device=self._torch_device)
        self._read_streams = [self._stream] + [
            torch.cuda.Stream(device=self._torch_device)
            for _ in range(self._num_read_streams - 1)
        ]
        if not self._copy_engine:
            _warmup_kernel(
                self._torch_device, self._stream, self._num_blocks, load=True
            )
        self._write_stream: Optional[torch.cuda.Stream] = None
        self._clique = _fabric_clique(self.device)
        self._pid = os.getpid()
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._regions: dict[str, _RegionEntry] = {}
        self._retired_regions: list[PeerRegion] = []
        self._batches: dict[str, _Batch] = {}
        self._active_leases: set[tuple[str, str]] = set()
        self._retired_leases: dict[tuple[str, str], None] = {}
        self._buffer_sets: dict[int, _BufferSet] = {}
        self._busy_groups: dict[str, list[tuple[_BufferSet, np.ndarray]]] = {}
        self._busy: dict[tuple, list] = {}
        self._last_shape: dict[bool, _Shape] = {}
        self._fail_stop = ""

    @property
    def fail_stopped(self) -> bool:
        return bool(self._fail_stop)

    @_locked
    def import_region(
        self, desc: PeerRegionDescriptor, writable: bool = False
    ) -> PeerRegion:
        """Map the region read-only, or writable when the owner exported it so."""
        self._check_alive()
        if not isinstance(desc, PeerRegionDescriptor):
            raise ValueError("expected a PeerRegionDescriptor")
        if desc.version != _DESCRIPTOR_VERSION:
            raise ValueError(f"unsupported descriptor version {desc.version}")
        if len(desc.fabric_handle) != _FABRIC_HANDLE_BYTES:
            raise ValueError("FABRIC handle must be 64 bytes")
        if not isinstance(writable, bool):
            raise ValueError("writable must be a bool")
        if writable and not desc.writable:
            raise ValueError("the owner exported this lease read-only")
        size = _checked_int(desc.size, "region size", 1)
        lease_key = (desc.owner_id, desc.lease_id) if desc.lease_id else None
        if lease_key is not None and (
            lease_key in self._active_leases or lease_key in self._retired_leases
        ):
            raise ValueError("lease already imported; obtain a fresh export")
        if (
            desc.fabric_clique is not None
            and self._clique is not None
            and tuple(desc.fabric_clique) != tuple(self._clique)
        ):
            raise PeerReadError("owner GPU is in a different NVLink fabric clique")
        if writable and self._write_stream is None:
            stream = torch.cuda.Stream(device=self._torch_device)
            if not (self._copy_engine or self._copy_engine_writes):
                _warmup_kernel(self._torch_device, stream, self._num_blocks, load=False)
            self._write_stream = stream
        address = map_fabric_import(
            desc.fabric_handle, size, self.device, read_only=not writable
        )
        region = PeerRegion(
            region_id=uuid.uuid4().hex, size=size, address=address, writable=writable
        )
        self._regions[region.region_id] = _RegionEntry(region, desc)
        if lease_key is not None:
            self._active_leases.add(lease_key)
        return region

    @_locked
    def unmap(self, region: PeerRegion) -> None:
        """Unmap after every batch on the region is released."""
        entry = self._region(region)
        if entry.batches:
            raise PeerReadBusy("region has unreleased batches")
        # Remove before driver unmap so a partial failure (e.g. cuMemAddressFree
        # after cuMemUnmap) can never leave a torn-down VA usable by new transfers.
        del self._regions[region.region_id]
        for key in [
            k for k, v in self._buffer_sets.items() if region.region_id in v.regions
        ]:
            del self._buffer_sets[key]
        for load_key in [
            k
            for k, shape in self._last_shape.items()
            if any(region.region_id in bs.regions for bs in shape.sets)
        ]:
            del self._last_shape[load_key]
        lease_key = (
            (entry.desc.owner_id, entry.desc.lease_id) if entry.desc.lease_id else None
        )
        try:
            unmap_fabric_import(region.address, region.size)
        except BaseException:
            # Retain the torn-down VA range for destination exclusion and keep
            # the lease active so a failed unmap cannot retire it early.
            self._retired_regions.append(region)
            raise
        if lease_key is not None:
            self._active_leases.discard(lease_key)
            self._retired_leases[lease_key] = None
            if len(self._retired_leases) > _MAX_LEASE_TOMBSTONES:
                del self._retired_leases[next(iter(self._retired_leases))]

    def read(self, groups: Sequence[ReadGroup], producer_stream=None) -> ReadBatch:
        """Check ``groups`` and enqueue them in order; return before they complete.

        ``producer_stream`` (a CUDA stream or event of this device) is waited on
        first, for destinations it is still writing.
        """
        return self._submit(groups, producer_stream=producer_stream, load=True)

    def write(self, groups: Sequence[WriteGroup], producer_stream=None) -> ReadBatch:
        """Check ``groups`` and enqueue writes to writable regions on the write stream."""
        return self._submit(groups, producer_stream=producer_stream, load=False)

    @_locked
    def prewarm_read_buffers(self, buffers: tuple[PeerBuffer, ...]) -> None:
        """Validate and upload one read buffer tuple's address tables."""
        self._check_alive()
        if buffers is None:
            raise ValueError("group 0: expected a ReadGroup with buffers")
        is_tuple = isinstance(buffers, tuple)
        raw = buffers if is_tuple else tuple(buffers)
        if not raw:
            raise ValueError("group 0: expected a ReadGroup with buffers")
        buffer_set = self._buffer_set(raw, is_tuple, 0, load=True)
        if self._copy_engine or buffer_set.tables is not None:
            return
        arrays = [
            arr
            for _, _, peer_bases, local_bases in buffer_set.launches
            for arr in (peer_bases, local_bases)
        ]
        with torch.cuda.stream(self._stream):
            uploaded = _upload_tables(arrays, self._torch_device)
        try:
            self._stream.synchronize()
        except RuntimeError as error:
            raise PeerReadError(f"prewarm failed: {error}") from error
        it = iter(uploaded)
        buffer_set.tables = [
            (next(it).view(torch.uint64), next(it).view(torch.uint64))
            for _ in buffer_set.launches
        ]

    @_locked
    def status(self, batch: ReadBatch) -> ReadStatus:
        item = self._batch(batch)
        self._poll(item)
        return _batch_status(item)

    @_locked
    def group_done(self, batch: ReadBatch, index: int) -> bool:
        item = self._batch(batch)
        if not 0 <= index < item.num_groups:
            raise IndexError("group index out of range")
        self._poll(item)
        return index < item.groups_done

    def wait(self, batch: ReadBatch, timeout: Optional[float] = None) -> ReadStatus:
        """Block until the batch leaves IN_FLIGHT. On timeout raise TimeoutError and keep everything."""
        deadline = _check_timeout(timeout)
        if deadline is None:
            return self._block_on_events(batch, index=None)
        if os.getpid() != self._pid:
            raise PeerReadError("peer KV objects cannot be used across fork")
        pause = 20e-6
        with self._lock:
            item = self._batch(batch)
            self._poll(item)
            if item.state != ReadState.IN_FLIGHT:
                return _batch_status(item)
            item.waiters += 1
        try:
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("read still in flight; nothing may be released")
                time.sleep(pause)
                pause = min(pause * 2, 1e-3)
                with self._lock:
                    self._poll(item)
                    if item.state != ReadState.IN_FLIGHT:
                        return _batch_status(item)
        finally:
            with self._lock:
                item.waiters -= 1

    def wait_group(
        self, batch: ReadBatch, index: int, timeout: Optional[float] = None
    ) -> ReadStatus:
        """Block until group ``index`` has landed or the batch has failed."""
        deadline = _check_timeout(timeout)
        if deadline is None:
            return self._block_on_events(batch, index=index)
        if os.getpid() != self._pid:
            raise PeerReadError("peer KV objects cannot be used across fork")
        pause = 20e-6
        with self._lock:
            item = self._batch(batch)
            if not 0 <= index < item.num_groups:
                raise IndexError("group index out of range")
            self._poll(item)
            if item.groups_done > index or item.state != ReadState.IN_FLIGHT:
                return _batch_status(item)
            item.waiters += 1
        try:
            while True:
                if time.monotonic() >= deadline:
                    raise TimeoutError("group still in flight; nothing may be released")
                time.sleep(pause)
                pause = min(pause * 2, 1e-3)
                with self._lock:
                    self._poll(item)
                    if item.groups_done > index or item.state != ReadState.IN_FLIGHT:
                        return _batch_status(item)
        finally:
            with self._lock:
                item.waiters -= 1

    @_locked
    def release(self, batch: ReadBatch) -> None:
        item = self._batch(batch)
        self._poll(item)
        if item.state not in (ReadState.SUCCESS, ReadState.FAILED_DRAINED):
            raise PeerReadBusy(f"batch is {item.state.value}; it cannot be released")
        if item.waiters:
            raise PeerReadBusy("a thread is still waiting on the batch")
        self._retire(item)
        for entry in item.regions:
            entry.batches.discard(batch.batch_id)
        del self._batches[batch.batch_id]

    @_locked
    def close(self) -> None:
        if self._batches or self._regions:
            raise PeerReadBusy("release batches and unmap regions before close")
        self._buffer_sets.clear()
        self._last_shape.clear()

    def _check_alive(self) -> None:
        if self._fail_stop:
            raise PeerReadError(f"reader fail-stopped: {self._fail_stop}")

    def _region(self, region) -> _RegionEntry:
        entry = (
            self._regions.get(region.region_id)
            if isinstance(region, PeerRegion)
            else None
        )
        if entry is None or entry.region is not region:
            raise ValueError("region is not mapped by this reader")
        return entry

    def _batch(self, batch) -> _Batch:
        item = (
            self._batches.get(batch.batch_id) if isinstance(batch, ReadBatch) else None
        )
        if item is None:
            raise ValueError("unknown or released batch")
        return item

    @_locked
    def _group_status(self, batch: ReadBatch, index: int) -> ReadStatus:
        item = self._batch(batch)
        if not 0 <= index < item.num_groups:
            raise IndexError("group index out of range")
        self._poll(item)
        return _batch_status(item)

    def _block_on_events(self, batch: ReadBatch, index: Optional[int]) -> ReadStatus:
        if os.getpid() != self._pid:
            raise PeerReadError("peer KV objects cannot be used across fork")
        with self._cond:
            item = self._batch(batch)
            if index is not None and not 0 <= index < item.num_groups:
                raise IndexError("group index out of range")
            while item.state == ReadState.IN_FLIGHT and item.syncing > 0:
                self._cond.wait()
            self._poll(item)
            if item.state != ReadState.IN_FLIGHT or (
                index is not None and index < item.groups_done
            ):
                return _batch_status(item)
            if index is None:
                events = (
                    [item.events[i] for i in item.last_on_stream.values()]
                    if item.last_on_stream
                    else [item.events[-1]]
                )
            elif len(item.last_on_stream) > 1:
                events = item.events[item.groups_done : index + 1]
            else:
                events = [item.events[index]]
            item.waiters += 1
            item.syncing += 1
        sync_error = None
        interrupted = False
        status = None
        try:
            for event in events:
                try:
                    event.synchronize()
                except RuntimeError as error:
                    sync_error = error
                    break
        except BaseException:
            interrupted = True
            raise
        finally:
            with self._cond:
                item.syncing -= 1
                item.waiters -= 1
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
                        status = _batch_status(item)
                finally:
                    self._cond.notify_all()
        return status

    def _submit(self, groups, producer_stream, load: bool) -> ReadBatch:
        if os.getpid() != self._pid:
            raise PeerReadError("peer KV objects cannot be used across fork")
        # Materialize caller iterables outside self._lock so lazy generators
        # (e.g. calling import_region) cannot contend on the lock.
        kind = ReadGroup if load else WriteGroup
        materialized = []
        for i, group in enumerate(groups):
            if not isinstance(group, kind) or group.buffers is None:
                raise ValueError(f"group {i}: expected a {kind.__name__} with buffers")
            raw_buffers = group.buffers
            is_tuple = isinstance(raw_buffers, tuple)
            buffers = raw_buffers if is_tuple else tuple(raw_buffers)
            if not buffers:
                raise ValueError(f"group {i}: expected a {kind.__name__} with buffers")
            materialized.append((group, buffers, is_tuple))
        if not materialized:
            raise ValueError(f"empty {'read' if load else 'write'} batch")
        with self._lock:
            self._check_alive()
            page_cache: dict = {}
            sets = [
                self._buffer_set(buffers, is_tuple, i, load=load)
                for i, (_, buffers, is_tuple) in enumerate(materialized)
            ]
            plans = [
                self._plan_group(g, i, bs, page_cache)
                for i, ((g, _, _), bs) in enumerate(zip(materialized, sets))
            ]
            self._check_destinations(plans)
            self._check_alive()
            handle = ReadBatch(batch_id=uuid.uuid4().hex)
            regions = list(
                {rid: self._regions[rid] for bs in sets for rid in bs.regions}.values()
            )
            batch = _Batch(
                public=handle,
                regions=regions,
                num_groups=len(plans),
                destinations=[(p.buffer_set, p.dst_sorted) for p in plans],
            )
            stream = self._stream if load else self._write_stream
            self._admit(batch)
            try:
                self._enqueue(batch, plans, producer_stream, stream, load=load)
            except BaseException as error:
                try:
                    drained = self._drained(batch)
                except BaseException as drain_error:
                    self._enter_fail_stop(
                        f"enqueue failed ({error!r}) and drain interrupted ({drain_error!r})"
                    )
                    drain_error.add_note(
                        "the transfer did not drain; the reader is fail-stopped"
                    )
                    raise
                if drained:
                    self._retire(batch)
                    for entry in batch.regions:
                        entry.batches.discard(handle.batch_id)
                    del self._batches[handle.batch_id]
                else:
                    self._enter_fail_stop(
                        f"enqueue failed and did not drain: {error!r}"
                    )
                    error.add_note(
                        "the transfer did not drain; the reader is fail-stopped"
                    )
                raise
            return handle

    def _plan_group(
        self, group, index: int, buffer_set: _BufferSet, page_cache: dict
    ) -> _GroupPlan:
        src_pages, _, src_max, _ = _page_info(group.src_pages, "src_pages", page_cache)
        dst_pages, dst_sorted, dst_max, dst_duplicates = _page_info(
            group.dst_pages, "dst_pages", page_cache
        )
        if src_pages.size != dst_pages.size:
            raise ValueError(f"group {index}: src_pages and dst_pages differ in length")
        if dst_duplicates:
            raise ValueError(f"group {index}: overlapping destination pages")
        src_side, dst_side = (
            ("region", "buffer") if buffer_set.load else ("buffer", "region")
        )
        if src_max >= buffer_set.src_limit:
            raise ValueError(f"group {index}: source page beyond its {src_side}")
        if dst_max >= buffer_set.dst_limit:
            raise ValueError(f"group {index}: destination page beyond the {dst_side}")
        if buffer_set.load:
            return _GroupPlan(buffer_set, src_pages, dst_pages, dst_sorted)
        return _GroupPlan(buffer_set, dst_pages, src_pages, dst_sorted)

    def _buffer_set(
        self, buffers: tuple, is_tuple: bool, index: int, load: bool
    ) -> _BufferSet:
        cached = self._buffer_sets.get(id(buffers)) if is_tuple else None
        if cached is not None and cached.buffers is buffers:
            if cached.load != load:
                raise ValueError(
                    f"group {index}: these buffers are for the other direction"
                )
            what = "destination" if load else "source"
            for start, end in cached.local_spans:
                self._check_local(start, end, index, what)
            return cached
        buffer_set = (
            self._read_set(buffers, index) if load else self._write_set(buffers, index)
        )
        if _first_overlap(buffer_set.dst_ends) is not None:
            raise ValueError(f"group {index}: buffers overlap at the destination")
        if is_tuple:
            if len(self._buffer_sets) >= _MAX_BUFFER_SETS:
                del self._buffer_sets[next(iter(self._buffer_sets))]
            self._buffer_sets[id(buffers)] = buffer_set
        return buffer_set

    def _read_set(self, buffers, index: int) -> _BufferSet:
        by_shape: dict[tuple[int, int], tuple[list, list]] = {}
        dst_ends: dict[tuple, int] = {}
        local_spans: list[tuple[int, int]] = []
        regions: dict[str, None] = {}
        src_limit = dst_limit = 2**63
        for buf in buffers:
            if not isinstance(buf, PeerBuffer):
                raise ValueError(f"group {index}: expected PeerBuffer entries")
            entry = self._region(buf.src_region)
            page_bytes = _checked_int(buf.page_bytes, "page_bytes", 1)
            src_offset = _checked_int(buf.src_offset, "src_offset")
            stride = _checked_int(buf.src_stride, "src_stride") or page_bytes
            dst_base = _checked_int(buf.dst_base, "dst_base", 1)
            capacity = _checked_int(buf.dst_num_pages, "dst_num_pages", 1)
            _check_geometry(index, page_bytes, stride, src_offset, dst_base)
            end = dst_base + capacity * page_bytes
            self._check_local(dst_base, end, index, "destination")
            local_spans.append((dst_base, end))
            key = (None, dst_base, page_bytes, page_bytes)
            if key in dst_ends:
                raise ValueError(f"group {index}: two buffers share a destination")
            src_limit = min(
                src_limit,
                _pages_within(entry.region.size, src_offset, page_bytes, stride),
            )
            dst_limit = min(dst_limit, capacity)
            regions[entry.region.region_id] = None
            peers, locals_ = by_shape.setdefault((page_bytes, stride), ([], []))
            peers.append(entry.region.address + src_offset)
            locals_.append(dst_base)
            dst_ends[key] = end
        return _BufferSet(
            buffers=buffers,
            load=True,
            regions=tuple(regions),
            launches=[
                (pb, st, np.asarray(p, np.int64), np.asarray(loc, np.int64))
                for (pb, st), (p, loc) in by_shape.items()
            ],
            dst_ends=dst_ends,
            local_spans=tuple(local_spans),
            src_limit=src_limit,
            dst_limit=dst_limit,
        )

    def _write_set(self, buffers, index: int) -> _BufferSet:
        by_shape: dict[tuple[int, int], tuple[list, list]] = {}
        dst_ends: dict[tuple, int] = {}
        local_spans: list[tuple[int, int]] = []
        regions: dict[str, None] = {}
        src_limit = dst_limit = 2**63
        for buf in buffers:
            if not isinstance(buf, PeerWriteBuffer):
                raise ValueError(f"group {index}: expected PeerWriteBuffer entries")
            entry = self._region(buf.dst_region)
            if not entry.region.writable:
                raise ValueError(
                    f"group {index}: destination region is mapped read-only"
                )
            page_bytes = _checked_int(buf.page_bytes, "page_bytes", 1)
            dst_offset = _checked_int(buf.dst_offset, "dst_offset")
            stride = _checked_int(buf.dst_stride, "dst_stride") or page_bytes
            src_base = _checked_int(buf.src_base, "src_base", 1)
            capacity = _checked_int(buf.src_num_pages, "src_num_pages", 1)
            dst_pages = _checked_int(buf.dst_num_pages, "dst_num_pages")
            _check_geometry(index, page_bytes, stride, dst_offset, src_base)
            end = src_base + capacity * page_bytes
            self._check_local(src_base, end, index, "source")
            local_spans.append((src_base, end))
            fit = _pages_within(entry.region.size, dst_offset, page_bytes, stride)
            if fit == 0 or dst_pages > fit:
                raise ValueError(f"group {index}: destination runs past its region")
            dst_pages = dst_pages or fit
            space = (
                (entry.desc.owner_id, entry.desc.region_id)
                if entry.desc.region_id
                else ("region", entry.region.region_id)
            )
            key = (space, dst_offset, page_bytes, stride)
            if key in dst_ends:
                raise ValueError(f"group {index}: two buffers share a destination")
            src_limit = min(src_limit, capacity)
            dst_limit = min(dst_limit, dst_pages)
            regions[entry.region.region_id] = None
            peers, locals_ = by_shape.setdefault((page_bytes, stride), ([], []))
            peers.append(entry.region.address + dst_offset)
            locals_.append(src_base)
            dst_ends[key] = dst_offset + (dst_pages - 1) * stride + page_bytes
        return _BufferSet(
            buffers=buffers,
            load=False,
            regions=tuple(regions),
            launches=[
                (pb, st, np.asarray(p, np.int64), np.asarray(loc, np.int64))
                for (pb, st), (p, loc) in by_shape.items()
            ],
            dst_ends=dst_ends,
            local_spans=tuple(local_spans),
            src_limit=src_limit,
            dst_limit=dst_limit,
        )

    def _check_local(self, start: int, end: int, index: int, what: str) -> None:
        for pointer in (start, end - 1):
            if _pointer_device(pointer, self.device) != self.device:
                raise ValueError(
                    f"group {index}: {what} is not memory of device {self.device}"
                )
        if any(
            start < r.address + r.size and r.address < end
            for r in (
                *(e.region for e in self._regions.values()),
                *self._retired_regions,
            )
        ):
            raise ValueError(f"group {index}: {what} is an imported region")

    def _check_destinations(self, plans: list[_GroupPlan]) -> None:
        overlap: dict[tuple[int, int], bool] = {}

        def shared(a: np.ndarray, b: np.ndarray) -> bool:
            key = (id(a), id(b))
            if key not in overlap:
                overlap[key] = np.intersect1d(a, b, assume_unique=True).size > 0
            return overlap[key]

        shape = self._shape_of(plans)
        for users in shape.shared:
            for i, a in enumerate(users):
                for b in users[i + 1 :]:
                    if shared(plans[a].dst_sorted, plans[b].dst_sorted):
                        raise ValueError(
                            "overlapping destination pages within the batch"
                        )
        self._check_new_geometry(shape)
        busy = self._busy
        conflicts: dict[str, None] = {}
        for key, users in shape.users.items() if busy else ():
            entry = busy.get(key)
            for batch_id, pages in entry[1].items() if entry is not None else ():
                if batch_id not in conflicts and any(
                    shared(plans[i].dst_sorted, p) for i in users for p in pages
                ):
                    conflicts[batch_id] = None
        for batch_id in conflicts:
            self._poll(self._batches[batch_id])
            if batch_id in self._busy_groups:
                raise PeerReadBusy("destination pages of a batch in flight")

    def _shape_of(self, plans: list[_GroupPlan]) -> _Shape:
        sets = [plan.buffer_set for plan in plans]
        load = sets[0].load
        shape = self._last_shape.get(load)
        if shape is not None and shape.sets == sets:
            return shape
        shape = _Shape(sets)
        if shape.distinct > 1 and _first_overlap(shape.ends) is not None:
            raise ValueError("overlapping destination ranges within the batch")
        self._last_shape[load] = shape
        return shape

    def _check_new_geometry(self, shape: _Shape, polled: bool = False) -> None:
        busy = self._busy
        fresh = {}
        for key, end in shape.ends.items() if busy else ():
            entry = busy.get(key)
            if entry is None or end > entry[0]:
                fresh[key] = end
        if not fresh:
            return
        spaces = {key[0] for key in fresh}
        merged = {k: v[0] for k, v in busy.items() if k[0] in spaces}
        if not merged:
            return
        for key, end in fresh.items():
            merged[key] = max(end, merged.get(key, 0))
        if _first_overlap(merged) is None:
            return
        if not polled:
            for batch_id in list(self._busy_groups):
                self._poll(self._batches[batch_id])
            self._check_new_geometry(shape, polled=True)
            return
        raise PeerReadBusy("destination overlaps one of a batch in flight")

    def _admit(self, batch: _Batch) -> None:
        batch_id = batch.public.batch_id
        self._batches[batch_id] = batch
        for entry in batch.regions:
            entry.batches.add(batch_id)
        self._busy_groups[batch_id] = batch.destinations
        busy = self._busy
        for buffer_set, pages in batch.destinations:
            for key, end in buffer_set.dst_ends.items():
                entry = busy.get(key)
                if entry is None:
                    busy[key] = [end, {batch_id: [pages]}]
                    continue
                if end > entry[0]:
                    entry[0] = end
                entry[1].setdefault(batch_id, []).append(pages)

    def _retire(self, batch: _Batch) -> None:
        batch_id = batch.public.batch_id
        busy = self._busy
        for buffer_set, _ in self._busy_groups.pop(batch_id, None) or ():
            for key in buffer_set.dst_ends:
                entry = busy.get(key)
                if entry is not None and entry[1].pop(batch_id, None) is not None:
                    if not entry[1]:
                        del busy[key]

    def _enqueue(
        self,
        batch: _Batch,
        plans: list[_GroupPlan],
        producer_stream,
        stream: torch.cuda.Stream,
        load: bool,
    ) -> None:
        batch.streams.append(stream)
        use_copy_engine = self._copy_engine or (not load and self._copy_engine_writes)
        with torch.cuda.stream(stream):
            if producer_stream is not None:
                _wait_producer(stream, producer_stream)
            if use_copy_engine:
                for index, plan in enumerate(plans):
                    srcs, dsts, sizes = _copy_segments(plan)
                    _copy_batch(srcs, dsts, sizes, self._copy_attrs, stream)
                    batch.events.append(_record_event(stream))
                    batch.last_on_stream[id(stream)] = index
            else:
                self._enqueue_kernels(batch, plans, stream, load=load)

    def _enqueue_kernels(
        self,
        batch: _Batch,
        plans: list[_GroupPlan],
        stream: torch.cuda.Stream,
        load: bool,
    ) -> None:
        arrays: list[np.ndarray] = []
        placed: dict[int, int] = {}

        def put(array: np.ndarray) -> int:
            hit = placed.get(id(array))
            if hit is not None:
                return hit
            idx = len(arrays)
            arrays.append(array)
            placed[id(array)] = idx
            return idx

        page_indices = []
        new_sets: dict[int, _BufferSet] = {}
        for plan in plans:
            page_indices.append((put(plan.peer_pages), put(plan.local_pages)))
            bs = plan.buffer_set
            if bs.tables is None and id(bs) not in new_sets:
                new_sets[id(bs)] = bs
        uploaded_sets: list[_BufferSet] = []
        try:
            # Upload cached base address tables separately from transient page-id
            # arrays so long-lived BufferSet caches never pin batch page-id storage.
            for bs in new_sets.values():
                bs_arrays = [
                    arr
                    for _, _, peer_bases, local_bases in bs.launches
                    for arr in (peer_bases, local_bases)
                ]
                bs_views = _upload_tables(bs_arrays, self._torch_device)
                it = iter(bs_views)
                bs.tables = [
                    (next(it).view(torch.uint64), next(it).view(torch.uint64))
                    for _ in bs.launches
                ]
                uploaded_sets.append(bs)

            views = _upload_tables(arrays, self._torch_device)
            batch.tables.append(views)
            # Pin every base-address table on batch before launching any kernel
            # so a partial enqueue failure + fail-stop never frees in-use GPU tables.
            seen_tables: set[int] = set()
            for plan in plans:
                if id(plan.buffer_set) not in seen_tables:
                    seen_tables.add(id(plan.buffer_set))
                    batch.tables.append(plan.buffer_set.tables)

            group_streams = self._select_group_streams(batch, plans, stream, load)
            waited = {id(stream)}
            for g_stream in group_streams:
                if id(g_stream) not in waited:
                    g_stream.wait_stream(stream)
                    waited.add(id(g_stream))
                    batch.streams.append(g_stream)

            for index, (plan, (peer_idx, local_idx), g_stream) in enumerate(
                zip(plans, page_indices, group_streams)
            ):
                peer_pages, local_pages = views[peer_idx], views[local_idx]
                with torch.cuda.stream(g_stream):
                    for (page_bytes, stride, _, _), (peer_ptrs, local_ptrs) in zip(
                        plan.buffer_set.launches, plan.buffer_set.tables
                    ):
                        if load:
                            gather_pages(
                                src_ptrs=peer_ptrs,
                                dst_ptrs=local_ptrs,
                                src_pages=peer_pages,
                                dst_pages=local_pages,
                                page_bytes=page_bytes,
                                num_blocks=self._num_blocks,
                                src_stride=stride,
                            )
                        else:
                            scatter_pages(
                                src_ptrs=local_ptrs,
                                dst_ptrs=peer_ptrs,
                                src_pages=local_pages,
                                dst_pages=peer_pages,
                                page_bytes=page_bytes,
                                num_blocks=self._num_blocks,
                                dst_stride=stride,
                            )
                    batch.events.append(_record_event(g_stream))
                    batch.last_on_stream[id(g_stream)] = index
        except BaseException:
            for bs in uploaded_sets:
                bs.tables = None
            raise

    def _select_group_streams(
        self,
        batch: _Batch,
        plans: list[_GroupPlan],
        stream: torch.cuda.Stream,
        load: bool,
    ) -> list[torch.cuda.Stream]:
        if not load or len(self._read_streams) == 1:
            return [stream] * len(plans)
        if len(batch.regions) == 1:
            rkey = batch.regions[0].region.region_id
            chosen = self._read_streams[
                zlib.crc32(rkey.encode()) % len(self._read_streams)
            ]
            return [chosen] * len(plans)
        parent: dict[str, str] = {}

        def find(rkey: str) -> str:
            root = parent.setdefault(rkey, rkey)
            while parent[root] != root:
                root = parent[root]
            cur = rkey
            while parent[cur] != root:
                nxt = parent[cur]
                parent[cur] = root
                cur = nxt
            return root

        for plan in plans:
            regs = plan.buffer_set.regions
            root = find(regs[0])
            for rkey in regs[1:]:
                parent[find(rkey)] = root

        comp_stream: dict[str, torch.cuda.Stream] = {}
        result = []
        for plan in plans:
            root = find(plan.buffer_set.regions[0])
            g_stream = comp_stream.get(root)
            if g_stream is None:
                g_stream = self._read_streams[
                    len(comp_stream) % len(self._read_streams)
                ]
                comp_stream[root] = g_stream
            result.append(g_stream)
        return result

    def _drained(self, batch: _Batch) -> bool:
        try:
            for stream in batch.streams:
                stream.synchronize()
        except RuntimeError:
            return False
        return True

    def _fail_batch(self, batch: _Batch, reason: str) -> None:
        for buffer_set, _ in batch.destinations:
            buffer_set.tables = None
        batch.error = reason
        try:
            drained = self._drained(batch)
        except BaseException as drain_error:
            self._enter_fail_stop(
                f"{reason}; stream drain interrupted ({drain_error!r})"
            )
            raise
        if drained:
            batch.state = ReadState.FAILED_DRAINED
            self._retire(batch)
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
        batch.tables.clear()
        self._retire(batch)

    def _enter_fail_stop(self, reason: str) -> None:
        self._fail_stop = reason
        for batch in self._batches.values():
            if batch.state == ReadState.IN_FLIGHT:
                batch.state = ReadState.FAILED_UNCERTAIN
                batch.error = batch.error or f"reader fail-stopped: {reason}"
        self._cond.notify_all()

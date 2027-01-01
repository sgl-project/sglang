# SPDX-License-Identifier: Apache-2.0
"""Page hints, pinned staging and direct reads for memory-mapped layer weights."""

import bisect
import ctypes
import ctypes.util
import math
import mmap
import os
import queue
import sys
import threading
import time
import weakref
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Set,
)

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_MADV_WILLNEED = 3
_libc = None
if sys.platform == "linux":
    try:
        _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    except OSError:
        _libc = None
_PAGE = os.sysconf("SC_PAGESIZE") if hasattr(os, "sysconf") else 4096


_WILLNEED_MIN_AVAILABLE = 4 << 30  # bytes of MemAvailable required to advise


def _willneed_headroom_ok(need_bytes: int) -> bool:
    """Advised pages need somewhere to land, or the advice backfires.

    Field-measured on a 32 GB host with MemAvailable at 0.29 GiB: pages read
    ahead were evicted before the courier reached them, so every byte was
    read twice and effective throughput fell to 0.67x of the unadvised run
    (0.85 vs 1.27 GB/s). Only advise when the kernel has real headroom to
    keep the window resident until it is consumed.
    """
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
                    return available >= max(_WILLNEED_MIN_AVAILABLE, 2 * need_bytes)
    except (OSError, ValueError):
        pass
    return False


def advise_willneed(tensors) -> int:
    """Ask the kernel to read these mapped tensors' pages ahead, in bulk.

    The default readahead pipeline feeds the drive in read_ahead_kb-sized
    beats (128 KB), which holds a fast NVMe to a quarter of its sequential
    throughput on a host too small to cache the checkpoint. MADV_WILLNEED
    schedules the whole range at once, so the disk read for the next layer
    runs at drive speed while the current layer computes. Best-effort and
    Linux-only: on any failure the normal fault path still works — and on a
    host with no free headroom the advice is withheld entirely, because a
    window that cannot stay resident until consumed is read twice.
    """
    if _libc is None:
        return 0
    tensors = list(tensors)
    need = 0
    for tensor in tensors:
        try:
            need += tensor.untyped_storage().nbytes()
        except Exception:
            continue
    if need == 0 or not _willneed_headroom_ok(need):
        return 0
    advised = 0
    for tensor in tensors:
        try:
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            nbytes = storage.nbytes()
        except Exception:
            continue
        if ptr == 0 or nbytes == 0:
            continue
        start = ptr & ~(_PAGE - 1)
        length = (ptr + nbytes) - start
        length = (length + _PAGE - 1) & ~(_PAGE - 1)
        if (
            _libc.madvise(
                ctypes.c_void_p(start), ctypes.c_size_t(length), _MADV_WILLNEED
            )
            == 0
        ):
            advised += 1
    return advised


_MADV_COLD = 20  # Linux 5.4+: deactivate the pages; reclaimed first under pressure
_MADV_PAGEOUT = 21  # Linux 5.4+: reclaim the pages now


_MADV_POPULATE_READ = 22  # Linux 5.14+: fault the range in, in one sequential pass
# Streamed layers faulted in concurrently on a cold pass. One sequential
# stream gets ~1 GiB/s from a GB10's NVMe. Within one checkpoint shard six
# streams measured 1.7 GiB/s and twelve 3.0 GiB/s, so the pool runs twelve.
MAPPED_POPULATE_AHEAD = 12


def populate_mapped_source(tensors) -> int:
    """Fault a layer's mapped pages in before a parallel copy reads them.

    A multi-threaded memcpy over an uncached mapping faults from many offsets
    at once, which the kernel's readahead heuristics read as random access:
    the drive is then fed 4 KiB at a time and a 1.1 GiB/s NVMe delivers a
    fifth of that (a 125 s first denoise step on a GB10). One synchronous
    MADV_POPULATE_READ per tensor keeps the read sequential and full-speed;
    on an older kernel it fails with EINVAL and the WILLNEED path remains.
    """
    if _libc is None:
        return 0
    populated = 0
    for tensor in tensors:
        try:
            ptr = tensor.data_ptr()
            nbytes = tensor.numel() * tensor.element_size()
        except Exception:
            continue
        if ptr == 0 or nbytes == 0:
            continue
        start = ptr & ~(_PAGE - 1)
        length = (ptr + nbytes) - start
        length = (length + _PAGE - 1) & ~(_PAGE - 1)
        if (
            _libc.madvise(
                ctypes.c_void_p(start), ctypes.c_size_t(length), _MADV_POPULATE_READ
            )
            == 0
        ):
            populated += 1
        else:
            advise_willneed([tensor])
    return populated


def _advise_mapped_source_cold(tensor: torch.Tensor, *, reclaim: bool = False) -> None:
    """Tell the kernel a mapped tensor's file pages are cold once a copy holds them.

    MADV_COLD deactivates the pages without dropping them: under pressure the
    kernel reclaims them ahead of anything hot, and otherwise keeps them. A
    just-copied 45 GiB encoder otherwise looks like the hottest data on the
    box and the kernel swaps idle anonymous memory instead -- measured on a
    GB10 as 15 GiB of swap traffic and a wedged host.

    ``reclaim`` asks for MADV_PAGEOUT instead: the pages go now. That is for
    a permanent materialization on a shared pool, where the device grows by
    the same bytes the source pages hold and the driver satisfies device
    allocations from free memory without waiting for cache reclaim -- a 57 GiB
    DiT copied with MemFree near zero ended in NVRM out-of-memory twice.
    """
    if not sys.platform.startswith("linux") or tensor.device.type != "cpu":
        return
    if _libc is None:
        return
    page = mmap.PAGESIZE
    start = tensor.data_ptr()
    end = start + tensor.numel() * tensor.element_size()
    start -= start % page
    if end <= start:
        return
    _libc.madvise(
        ctypes.c_void_p(start),
        ctypes.c_size_t(end - start),
        _MADV_PAGEOUT if reclaim else _MADV_COLD,
    )


def _shared_pool_hosting(
    totals: Dict[int, int], mapped: Dict[int, int]
) -> Dict[int, str]:
    """Hosting when host and device draw from one pool.

    A mapped layer stays mapped: the device reads page-cache pages directly, so
    a pinned or pageable copy would hold the same bytes twice. Only a layer with
    no mapping at all -- an anonymous fused weight -- keeps a pageable copy.
    """
    return {
        layer_idx: "mapped" if mapped.get(layer_idx, 0) > 0 else "pageable"
        for layer_idx in totals
    }


_DIRECT_ALIGN = 4096
_DIRECT_CHUNK = 64 << 20
# Components smaller than this keep the page-cache path: their pages fit the
# cache next to a resident DiT, and a component re-streamed many times per
# request (the H3 video VAE: 36 layers, 4.5 GiB, ~200 passes per decode)
# must not go to the drive on every pass.
MAPPED_DIRECT_READ_MIN_BYTES = 8 * 1024**3


def _pin_in_place(tensor: torch.Tensor) -> bool:
    """Page-lock an allocated CPU tensor in place, at exactly its size.

    torch's pinned pool rounds each block up to a power of two (a 1.20 GiB
    layer store costs 2 GiB), which the pin budget never charged for.
    """
    if not torch.cuda.is_available():
        return False
    storage = tensor.untyped_storage()
    nbytes = storage.nbytes()
    if nbytes == 0:
        return False
    try:
        cudart = torch.cuda.cudart()
        if int(cudart.cudaHostRegister(storage.data_ptr(), nbytes, 0)) != 0:
            return False
    except Exception:
        return False
    weakref.finalize(storage, _unpin_in_place, storage.data_ptr())
    return True


def _unpin_in_place(data_ptr: int) -> None:
    try:
        torch.cuda.cudart().cudaHostUnregister(data_ptr)
    except Exception:
        pass


def _shared_storage(nbytes: int) -> Optional[torch.UntypedStorage]:
    """Anonymous shared memory (memfd) of exactly `nbytes`, or None off Linux.

    Shared rather than private anonymous memory so the locked pages stay on
    the shmem side of the process's accounting, where cudaHostAlloc kept
    them: the host-anon figures (and the forced-host-view budget that
    subtracts them) keep meaning "pageable copies".
    """
    if not hasattr(os, "memfd_create"):
        return None
    try:
        fd = os.memfd_create("sglang-pinned-store", 0)
    except OSError:
        return None
    try:
        os.ftruncate(fd, nbytes)
        return torch.UntypedStorage.from_file(
            f"/proc/self/fd/{fd}", shared=True, nbytes=nbytes
        )
    except Exception:
        return None
    finally:
        os.close(fd)


# Below this, torch's own pinned pool: its power-of-two rounding costs little on
# small blocks, and two small blocks can share a page, which cudaHostRegister
# refuses to lock twice.
_REGISTER_MIN_BYTES = 64 << 20


def _pinned_empty(*size: int, dtype: torch.dtype, stride=None) -> torch.Tensor:
    """A pinned CPU tensor of exactly this size; torch's pinned pool as fallback."""
    shape = size[0] if stride is not None else size
    if stride is None:
        storage_numel = math.prod(shape)
    else:
        storage_numel = 1 + sum((d - 1) * st for d, st in zip(shape, stride) if d > 0)
        storage_numel = storage_numel if math.prod(shape) else 0
    nbytes = storage_numel * dtype.itemsize
    if nbytes >= _REGISTER_MIN_BYTES:
        storage = _shared_storage(nbytes)
        tensor = torch.empty(0, dtype=dtype)
        if storage is not None:
            tensor.set_(storage, 0, shape, stride or tensor.stride())
        elif stride is None:
            tensor = torch.empty(*size, dtype=dtype)
        else:
            tensor = torch.empty_strided(size=shape, stride=stride, dtype=dtype)
        if _pin_in_place(tensor):
            return tensor
        del tensor, storage
    if stride is None:
        return torch.empty(*size, dtype=dtype, pin_memory=True)
    return torch.empty_strided(size=shape, stride=stride, dtype=dtype, pin_memory=True)


class _DirectReader:
    """Read a mapped tensor's bytes from its checkpoint file with O_DIRECT.

    Measured on a GB10: the NVMe delivers 9.9 GiB/s to an O_DIRECT reader,
    but 1.1 GiB/s (one stream) to 3.7 GiB/s (twelve) through the page cache,
    whose page allocation and reclaim are the wall on a shared pool. Reading
    straight into the courier's pinned slot skips the cache entirely: no
    pages to populate, evict or reclaim, and no cache footprint at all.
    """

    def __init__(self) -> None:
        self._ranges: List[tuple[int, int, int, str]] = []
        self._starts: List[int] = []
        self._fds: Dict[str, int] = {}
        self._located: Dict[int, Optional[tuple[str, int, int]]] = {}
        self.refresh()

    def refresh(self) -> None:
        ranges = []
        try:
            with open("/proc/self/maps") as handle:
                for line in handle:
                    fields = line.split()
                    if len(fields) < 6 or fields[5].startswith("["):
                        continue
                    start, end = (int(x, 16) for x in fields[0].split("-"))
                    ranges.append((start, end, int(fields[2], 16), fields[5]))
        except OSError:
            ranges = []
        ranges.sort()
        self._ranges = ranges
        self._starts = [r[0] for r in ranges]
        self._located.clear()

    def locate(self, tensor: torch.Tensor) -> Optional[tuple[str, int, int]]:
        """(path, file offset, nbytes) of the tensor's bytes, or None if unmapped."""
        ptr = tensor.data_ptr()
        nbytes = tensor.numel() * tensor.element_size()
        cached = self._located.get(ptr)
        if cached is not None or ptr in self._located:
            return cached
        found = None
        for attempt in range(2):
            index = bisect.bisect_right(self._starts, ptr) - 1
            if index >= 0:
                start, end, file_offset, path = self._ranges[index]
                if start <= ptr and ptr + nbytes <= end:
                    found = (path, file_offset + (ptr - start), nbytes)
                    break
            if attempt == 0:
                self.refresh()
        self._located[ptr] = found
        return found

    def fd(self, path: str) -> int:
        fd = self._fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT"))
            self._fds[path] = fd
        return fd

    def read_into(
        self, buffer: memoryview, path: str, aligned_offset: int, span: int
    ) -> None:
        """Fill buffer[:span] with the file bytes at aligned_offset (both 4 KiB aligned)."""
        fd = self.fd(path)
        pos = 0
        while pos < span:
            want = min(_DIRECT_CHUNK, span - pos)
            got = os.preadv(fd, [buffer[pos : pos + want]], aligned_offset + pos)
            if got <= 0:
                # past the end of the file: the tail of the last aligned span
                break
            pos += got

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


_LSB = bytes(b & 1 for b in range(256))


def _resident_fraction(data_ptr: int, nbytes: int, *, samples: int = 8) -> float:
    """Share of a mapping's pages the page cache holds, sampled in 4 MiB windows.

    -1.0 when it cannot be asked (no libc, mincore failed).
    """
    if _libc is None or nbytes <= 0:
        return -1.0
    page = mmap.PAGESIZE
    window = 4 << 20
    start = data_ptr & ~(page - 1)
    total = data_ptr + nbytes - start
    # mincore wants a page-aligned address: step in whole pages
    step = max(total // samples, window) & ~(page - 1)
    resident = checked = 0
    offset = 0
    while offset < total:
        length = min(window, total - offset)
        pages = (length + page - 1) // page
        vec = (ctypes.c_ubyte * pages)()
        if _libc.mincore(ctypes.c_void_p(start + offset), ctypes.c_size_t(length), vec):
            return -1.0
        resident += bytes(vec).translate(_LSB).count(1)
        checked += pages
        offset += step
    return resident / checked if checked else -1.0


def _aligned_span(file_offset: int, nbytes: int) -> tuple[int, int]:
    """(aligned start, span) covering [file_offset, file_offset + nbytes) at 4 KiB granularity."""
    start = file_offset & ~(_DIRECT_ALIGN - 1)
    end = (file_offset + nbytes + _DIRECT_ALIGN - 1) & ~(_DIRECT_ALIGN - 1)
    return start, end - start


class _MappedPopulator:
    """Fault upcoming mapped layers in from several threads at once.

    On the pass that may find pages cold, the manager hands the next few
    streamed layers to this pool so the drive stays saturated while the
    courier stages and the model computes the current one. A layer is
    populated once per request; ``reset`` starts the next request over.
    """

    def __init__(self, workers: int = MAPPED_POPULATE_AHEAD) -> None:
        self._tasks: queue.Queue[Optional[tuple[int, list]]] = queue.Queue()
        self._lock = threading.Condition()
        self._pending: Set[int] = set()
        self._done: Set[int] = set()
        self.stats = {"populate_s": 0.0, "bytes": 0, "layers": 0}
        self._threads = [
            threading.Thread(target=self._run, name=f"mapped-populate-{i}", daemon=True)
            for i in range(max(1, workers))
        ]
        for thread in self._threads:
            thread.start()

    def submit(self, layer_idx: int, tensors) -> bool:
        tensors = list(tensors)
        if not tensors:
            return False
        with self._lock:
            if layer_idx in self._pending or layer_idx in self._done:
                return False
            self._pending.add(layer_idx)
        self._tasks.put((layer_idx, tensors))
        return True

    def wait(self, layer_idx: int) -> bool:
        """Block until a submitted layer is populated; False if it never was."""
        with self._lock:
            if layer_idx not in self._pending and layer_idx not in self._done:
                return False
            while layer_idx in self._pending:
                self._lock.wait()
            return layer_idx in self._done

    def reset(self) -> None:
        with self._lock:
            self._done.clear()

    def close(self) -> None:
        for _ in self._threads:
            self._tasks.put(None)
        for thread in self._threads:
            thread.join(timeout=5.0)

    def _run(self) -> None:
        while True:
            task = self._tasks.get()
            if task is None:
                return
            layer_idx, tensors = task
            started = time.perf_counter()
            try:
                populate_mapped_source(tensors)
            except Exception:  # advisory only; the courier reads the pages anyway
                pass
            with self._lock:
                self.stats["populate_s"] += time.perf_counter() - started
                self.stats["bytes"] += sum(
                    t.numel() * t.element_size() for t in tensors
                )
                self.stats["layers"] += 1
            with self._lock:
                self._pending.discard(layer_idx)
                self._done.add(layer_idx)
                self._lock.notify_all()


class MappedLayerCourier:
    """Ships a mapped layer's weights to the device off the compute thread.

    A copy whose source is a checkpoint mapping is synchronous however it is
    requested -- the driver stages unpinned memory through its own buffer -- and
    the prefetch hooks run on the compute thread, so every such copy stalls the
    step. This worker thread reads the mapped bytes into a pinned slot (a plain
    memcpy when the page cache holds them) and issues the device copy from
    there on its own stream, where it is genuinely asynchronous. The compute
    thread's large tensor copies release the GIL, so reading layer i+1 really
    does overlap computing layer i.

    The thread only prepares device tensors and records an event; parameters
    are rebound on the compute thread at collect time, so module state is never
    touched concurrently.
    """

    _NUM_SLOTS = 2

    def __init__(
        self,
        *,
        mapped_cpu_weights: Dict[int, Dict[str, torch.Tensor]],
        weight_metadata: Dict[int, Dict[str, Dict[str, Any]]],
        device: torch.device,
        pin_slots: bool,
        cold_source: Optional[Callable[[int], bool]] = None,
        populate_source: Optional[Callable[[int], bool]] = None,
        await_populated: Optional[Callable[[int], bool]] = None,
        direct_copy: bool = False,
        direct_read: bool = False,
        direct_read_always: bool = False,
    ) -> None:
        self._mapped_cpu_weights = mapped_cpu_weights
        # Read each layer's bytes from the checkpoint file with O_DIRECT into the
        # pinned slot instead of copying them out of the page cache.
        self.direct_read = bool(direct_read) and hasattr(os, "O_DIRECT")
        # On a shared pool every read goes to the drive anyway; elsewhere a
        # layer the page cache already holds is a memcpy, not a re-read.
        self._direct_read_always = bool(direct_read_always)
        self._reader: Optional[_DirectReader] = (
            _DirectReader() if self.direct_read else None
        )
        self._slot_views: Dict[int, Any] = {}
        # On a shared host/device pool the device reads host pages directly, so
        # a layer goes mapping -> device in one copy and the pinned staging
        # slots (2.7 GiB on the H3 encoder + VAE) are not allocated at all.
        self._direct_copy = direct_copy
        self.stats = {
            "layers": 0,
            "bytes": 0,
            "slot_sync_s": 0.0,
            "populate_wait_s": 0.0,
            "populate_s": 0.0,
            "memcpy_s": 0.0,
            "h2d_issue_s": 0.0,
            "direct_read_s": 0.0,
            "direct_read_bytes": 0,
            "cached_layers": 0,
            "probes": 0,
            "probe_fraction_sum": 0.0,
        }
        # Blocks until a populator thread has faulted the layer in; True if one
        # did, so the courier does not fault the same range a second time.
        self._await_populated = await_populated
        self._weight_metadata = weight_metadata
        self._device = device
        # Whether a layer's file pages may go cold once its copy is staged:
        # true for resident layers, never for layers re-read every step.
        self._cold_source = cold_source
        # Whether to fault the layer in sequentially before the staging copy:
        # true on a request's first pass over the layers, when pages may be cold.
        self._populate_source = populate_source
        slot_bytes = max(
            (
                sum(
                    t.numel() * t.element_size()
                    + (2 * _DIRECT_ALIGN if self.direct_read else 0)
                    for t in weights.values()
                )
                for weights in mapped_cpu_weights.values()
                if weights
            ),
            default=0,
        )
        slot_bytes = (slot_bytes + _DIRECT_ALIGN - 1) & ~(_DIRECT_ALIGN - 1)
        if slot_bytes <= 0:
            raise ValueError("no mapped weights to ship")
        self._slots = (
            []
            if direct_copy
            else [
                (
                    _pinned_empty(slot_bytes, dtype=torch.uint8)
                    if pin_slots
                    else torch.empty(slot_bytes, dtype=torch.uint8)
                )
                for _ in range(self._NUM_SLOTS)
            ]
        )
        self._slot_events: List[Optional[Any]] = [None] * self._NUM_SLOTS
        self._stream = torch.get_device_module().Stream()
        self._tasks: queue.Queue[tuple[int, torch.Event | None] | None] = queue.Queue()
        self._results: Dict[int, Any] = {}
        self._ready = threading.Condition()
        self._pending: Set[int] = set()
        self._broken = False
        self._thread = threading.Thread(
            target=self._run, name="mapped-layer-courier", daemon=True
        )
        self._thread.start()

    def submit(self, layer_idx: int, *, ready: torch.Event | None = None) -> bool:
        """Queue a layer. False when the courier is out of service."""
        if self._broken:
            return False
        with self._ready:
            if layer_idx in self._pending or layer_idx in self._results:
                return True
            self._pending.add(layer_idx)
        self._tasks.put((layer_idx, ready))
        return True

    def pending(self, layer_idx: int) -> bool:
        with self._ready:
            return layer_idx in self._pending or layer_idx in self._results

    def collect(self, layer_idx: int):
        """Block until the layer is shipped; (event, {name: gpu_tensor})."""
        with self._ready:
            while layer_idx not in self._results:
                if self._broken and layer_idx not in self._results:
                    raise RuntimeError("mapped-layer courier stopped")
                self._ready.wait(timeout=1.0)
            outcome = self._results.pop(layer_idx)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        self._tasks.put(None)
        self._thread.join(timeout=5.0)
        if self._reader is not None:
            self._reader.close()

    def _run(self) -> None:
        slot_turn = 0
        while True:
            task = self._tasks.get()
            if task is None:
                return
            layer_idx, ready = task
            try:
                outcome = self._ship(layer_idx, slot_turn, ready)
                slot_turn = (slot_turn + 1) % self._NUM_SLOTS
            except BaseException as exc:  # published, never swallowed
                outcome = exc
                self._broken = True
            with self._ready:
                self._pending.discard(layer_idx)
                self._results[layer_idx] = outcome
                self._ready.notify_all()
            if self._broken:
                return

    def _ship(self, layer_idx: int, slot_turn: int, ready: torch.Event | None = None):
        stats = self.stats
        tensors: Dict[str, torch.Tensor] = {}
        if not self._direct_copy:
            slot = self._slots[slot_turn]
            previous = self._slot_events[slot_turn]
            if previous is not None:
                # the previous transfer through this slot must land before reuse
                started = time.perf_counter()
                previous.synchronize()
                stats["slot_sync_s"] += time.perf_counter() - started
        if (
            not self.direct_read
            and self._populate_source is not None
            and self._populate_source(layer_idx)
        ):
            started = time.perf_counter()
            if self._await_populated is not None and self._await_populated(layer_idx):
                stats["populate_wait_s"] += time.perf_counter() - started
            else:
                populate_mapped_source(self._mapped_cpu_weights[layer_idx].values())
                stats["populate_s"] += time.perf_counter() - started
        layer_bytes = 0
        with torch.inference_mode(False), torch.no_grad():
            event = torch.get_device_module().Event()
            if ready is not None:
                self._stream.wait_event(ready)
            if self._direct_copy:
                started = time.perf_counter()
                with torch.get_device_module().stream(self._stream):
                    for name, cpu_tensor in self._mapped_cpu_weights[layer_idx].items():
                        meta = self._weight_metadata[layer_idx][name]
                        gpu_tensor = torch.empty(
                            meta["shape"], dtype=meta["dtype"], device=self._device
                        )
                        gpu_tensor.copy_(cpu_tensor, non_blocking=True)
                        layer_bytes += cpu_tensor.numel() * cpu_tensor.element_size()
                        if self._cold_source is not None and self._cold_source(
                            layer_idx
                        ):
                            _advise_mapped_source_cold(cpu_tensor, reclaim=True)
                        tensors[name] = gpu_tensor
                    event.record(self._stream)
                stats["h2d_issue_s"] += time.perf_counter() - started
            else:
                offset = 0
                staged = []
                started = time.perf_counter()
                slot_bytes_view = None
                if self.direct_read:
                    slot_bytes_view = self._slot_views.get(slot_turn)
                    if slot_bytes_view is None:
                        slot_bytes_view = memoryview(slot.numpy())
                        self._slot_views[slot_turn] = slot_bytes_view
                for name, cpu_tensor in self._mapped_cpu_weights[layer_idx].items():
                    width = cpu_tensor.element_size()
                    nbytes = cpu_tensor.numel() * width
                    located = (
                        self._reader.locate(cpu_tensor) if self.direct_read else None
                    )
                    if located is not None and not self._direct_read_always:
                        # a layer the cache holds -- or one we cannot ask about --
                        # keeps the memcpy path; only pages known to be cold go
                        # to the drive
                        fraction = _resident_fraction(cpu_tensor.data_ptr(), nbytes)
                        stats["probes"] += 1
                        stats["probe_fraction_sum"] += max(fraction, 0.0)
                        if fraction < 0 or fraction >= 0.5:
                            located = None
                            stats["cached_layers"] += 1
                    if located is not None:
                        path, file_offset, _ = located
                        aligned_start, span = _aligned_span(file_offset, nbytes)
                        skew = file_offset - aligned_start
                        if offset % _DIRECT_ALIGN:
                            offset += _DIRECT_ALIGN - (offset % _DIRECT_ALIGN)
                        if skew % width == 0 and offset + span <= slot.numel():
                            read_started = time.perf_counter()
                            try:
                                self._reader.read_into(
                                    slot_bytes_view[offset : offset + span],
                                    path,
                                    aligned_start,
                                    span,
                                )
                            except OSError as exc:
                                logger.warning(
                                    "Layerwise offload: O_DIRECT read failed (%s); "
                                    "mapped layers return to the page-cache copy.",
                                    exc,
                                )
                                self.direct_read = False
                                located = None
                            else:
                                stats["direct_read_s"] += (
                                    time.perf_counter() - read_started
                                )
                                stats["direct_read_bytes"] += span
                                window = (
                                    slot[offset + skew : offset + skew + nbytes]
                                    .view(cpu_tensor.dtype)
                                    .view(cpu_tensor.shape)
                                )
                                offset += span
                        else:
                            located = None
                    if located is None:
                        if offset % width:
                            offset += width - (offset % width)
                        start = offset // width
                        window = slot.view(cpu_tensor.dtype)[
                            start : start + cpu_tensor.numel()
                        ].view(cpu_tensor.shape)
                        window.copy_(cpu_tensor)
                        if self._cold_source is not None and self._cold_source(
                            layer_idx
                        ):
                            _advise_mapped_source_cold(cpu_tensor, reclaim=True)
                        offset += nbytes
                    layer_bytes += nbytes
                    staged.append((name, window))
                stats["memcpy_s"] += time.perf_counter() - started
                started = time.perf_counter()
                with torch.get_device_module().stream(self._stream):
                    for name, window in staged:
                        meta = self._weight_metadata[layer_idx][name]
                        gpu_tensor = torch.empty(
                            meta["shape"], dtype=meta["dtype"], device=self._device
                        )
                        gpu_tensor.copy_(window, non_blocking=True)
                        tensors[name] = gpu_tensor
                    event.record(self._stream)
                stats["h2d_issue_s"] += time.perf_counter() - started
                self._slot_events[slot_turn] = event
        stats["layers"] += 1
        stats["bytes"] += layer_bytes
        return event, tensors

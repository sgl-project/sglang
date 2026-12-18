import bisect
import ctypes
import ctypes.util
import gc
import math
import mmap
import os
import queue
import re
import sys
import threading
import time
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, nullcontext
from time import perf_counter
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.loader.utils import MappedRegions
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    COMPONENT_RESIDENCY_GROUPS,
    LAYERWISE_OFFLOAD,
    ComponentResidencyError,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.host_memory_budget import (
    HostPinBudget,
    describe_host_memory,
    host_copies_are_redundant,
    host_copies_would_not_fit,
    host_memory_available_bytes,
    module_weight_bytes,
    page_cache_cannot_hold,
    pin_benefit_bytes,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload_components import (
    LAYERWISE_OFFLOAD_ALL_COMPONENTS,
    LAYERWISE_OFFLOAD_DIT_GROUP,
    RESIDENCY_LIFETIME_PERMANENT,
    RESIDENCY_LIFETIME_STAGE,
    RESIDENCY_LIFETIMES,
    RESIDENCY_POLICIES,
    RESIDENCY_POLICY_LEADING,
    RESIDENCY_POLICY_STRIDED,
    is_dit_component_name,
    layerwise_component_matches_any_selection,
    normalize_layerwise_offload_components,
    normalize_residency_lifetime,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _align_numel_offset(
    offset: int, dtype: torch.dtype, alignment_bytes: int = 32
) -> int:
    element_size = torch.empty((), dtype=dtype).element_size()
    alignment_numel = max(1, alignment_bytes // element_size)
    remainder = offset % alignment_numel
    return offset if remainder == 0 else offset + alignment_numel - remainder


def estimate_layer_weight_bytes(
    layers: torch.nn.ModuleList | torch.nn.Sequential,
) -> dict[int, int]:
    """Physical per-layer store sizes using the real manager's packing rules."""
    grouped: dict[int, dict[torch.dtype, list[torch.Tensor]]] = {}
    for name, tensor in layers.named_parameters():
        layer_index_text, separator, _ = name.partition(".")
        if not separator or not layer_index_text.isdigit():
            continue
        layer_index = int(layer_index_text)
        local_tensor = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        grouped.setdefault(layer_index, {}).setdefault(local_tensor.dtype, []).append(
            local_tensor
        )

    totals = {layer_index: 0 for layer_index in range(len(layers))}
    for layer_index, dtype_to_tensors in grouped.items():
        for dtype, tensors in dtype_to_tensors.items():
            contiguous_numel = 0
            for tensor in tensors:
                if tensor.is_contiguous():
                    contiguous_numel = _align_numel_offset(contiguous_numel, dtype)
                    contiguous_numel += tensor.numel()
                    continue
                storage_numel = (
                    0
                    if tensor.numel() == 0
                    else 1
                    + sum(
                        (size - 1) * abs(stride)
                        for size, stride in zip(tensor.shape, tensor.stride())
                    )
                )
                totals[layer_index] += storage_numel * tensor.element_size()
            totals[layer_index] += (
                contiguous_numel * torch.empty((), dtype=dtype).element_size()
            )
    return totals


HOST_PIN_RELEASE_MIN_BYTES = 1 << 30


def release_unused_pinned_memory() -> None:
    """Return unreferenced cached HostPin blocks to the CUDA driver.

    ``torch.cuda.empty_cache()`` only covers device allocations. PyTorch's
    host caching allocator currently exposes its corresponding operation via
    this internal binding; keeping the call isolated makes the compatibility
    boundary explicit until a public API is available.
    """
    if not current_platform.is_cuda():
        return
    gc.collect()
    torch._C._host_emptyCache()


def compute_streamed_layers(
    *, num_layers: int, resident_layers: int, policy: str
) -> tuple[int, ...]:
    """Which layer indices are streamed rather than held on the GPU.

    Both policies stream the same *count* of layers. Their byte footprints are
    usually close, but can differ when layer sizes are nonuniform. Their main
    difference is when those bytes move:

    ``leading``  keeps layers ``0..r-1`` and streams the tail. Every streamed
                 layer sits next to another streamed layer, so the transfers
                 arrive as one burst confined to the last ``(n-r)/n`` of the
                 step, and each has exactly one layer of compute to hide behind.

    ``strided``  spreads the streamed layers evenly across the whole step, so
                 traffic moves over ``n`` layers instead of ``n-r`` and the
                 peak concurrent traffic drops by ``n/(n-r)``.

    What that buys is contention, not bandwidth and not stalls. Profiling the
    two policies on an 8-GPU run shows the same HtoD volume to within 0.1%, the
    copy engines about half idle in both, and only a handful of long gaps in
    either. What differs is how much traffic is in flight beside the compute:
    under ``strided`` the GEMM, the attention and the sequence-parallel
    all-to-all each run measurably faster (-1.5%, -0.7%, -0.5%) without any
    kernel changing, which is the whole of the -0.5% end to end.

    Returned sorted, and always exactly ``num_layers - resident_layers`` long.
    """
    if policy not in RESIDENCY_POLICIES:
        raise ValueError(
            f"unknown residency policy {policy!r}, expected one of {RESIDENCY_POLICIES}"
        )
    resident = min(max(0, resident_layers), num_layers)
    streamed_count = num_layers - resident
    if streamed_count <= 0:
        return ()
    if resident <= 0:
        return tuple(range(num_layers))

    if policy == RESIDENCY_POLICY_LEADING:
        return tuple(range(resident, num_layers))

    # The step num_layers / streamed_count is >= 1 here (resident > 0 was
    # handled above), so round() of the ramp is strictly increasing and the
    # indices cannot collide -- the partition is total by construction, which
    # test_both_policies_partition_the_stack pins.
    return tuple(
        round(index * num_layers / streamed_count) for index in range(streamed_count)
    )


# Adapted from skywork AI Infra diffusion optimize
# Below this a table is not worth a per-request round trip; above it the ratio
# of table size to rows actually read makes residency clearly wasteful.
HOST_RESIDENT_TABLE_MIN_BYTES = 256 * 1024**2

# Parking a component's non-layer weights frees device memory at the cost of two
# transfers per use and a host copy that competes with the page cache. It is
# worth that only when what it frees is a meaningful share of the headroom
# actually available; on a card with room it is pure loss. Below this share of
# free device memory, the component stays where it is.
PARK_SIGNIFICANCE = 0.1


def _resolve_submodule(root: torch.nn.Module, path: str) -> torch.nn.Module | None:
    current: Any = root
    for part in path.split("."):
        current = getattr(current, part, None)
        if current is None:
            return None
    return current if isinstance(current, torch.nn.Module) else None


def _host_resident_tables(model: torch.nn.Module) -> List[torch.nn.Module]:
    """Declared vocab tables large enough that device residency is waste.

    A table is read by gather, not by GEMM: one row per token, so a 512-token
    prompt touches 8 MiB of umT5-XXL's 3.91 GiB table. Streaming it layer by
    layer would be worse than resident -- 3.91 GiB moved to read 8 MiB -- so it
    belongs in host memory with the lookup running there.

    Opt-in per model rather than discovered by shape. The bridge is a forward
    hook, so it only covers the table's own ``__call__``; a model that also
    reads the weight directly -- a tied ``lm_head``, a functional gather inside
    a third-party backbone -- would see a host tensor mid-graph. Only a model
    whose table is reached solely through its forward may list it.
    """
    tables = []
    for module in model.modules():
        for path in getattr(module, "host_resident_table_names", ()) or ():
            table = _resolve_submodule(module, path)
            weight = getattr(table, "weight", None)
            if weight is None or not hasattr(weight, "dim") or weight.dim() != 2:
                continue
            # A sharded table is already divided by the world size, and its
            # output feeds an all-reduce that expects a device tensor.
            if getattr(table, "tp_size", 1) != 1:
                continue
            # A tied output head shares this weight and needs it on the device.
            if any(
                param is weight
                for other in model.modules()
                if other is not table
                for param in other.parameters(recurse=False)
            ):
                continue
            if weight.numel() * weight.element_size() < HOST_RESIDENT_TABLE_MIN_BYTES:
                continue
            if table not in tables:
                tables.append(table)
    return tables


def detach_host_resident_tables(
    model: torch.nn.Module,
) -> List[Tuple[torch.nn.Module, torch.Tensor]]:
    """Park large vocab tables on the host so a `.to(device)` skips them."""
    detached = []
    for module in _host_resident_tables(model):
        weight = module.weight
        # Most loaders leave the table on the host, but model-owned loading
        # paths may already have placed it on the accelerator.  The input hook
        # below always sends indices to the host, so retaining accelerator data
        # here would restore a CUDA weight and create a CPU-index/CUDA-weight
        # mismatch in the embedding gather.
        detached.append((module, weight.data.to("cpu")))
        weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
    return detached


def restore_host_resident_tables(
    detached: List[Tuple[torch.nn.Module, torch.Tensor]],
    device: torch.device | str,
) -> None:
    for module, data in detached:
        module.weight.data = data
        _install_host_gather_hooks(module, device)
        logger.info(
            "Keeping %s (%.2f GiB) in host memory: a gather reads one row per "
            "token, so residency buys almost nothing.",
            type(module).__name__,
            data.numel() * data.element_size() / (1024**3),
        )


def _install_host_gather_hooks(
    module: torch.nn.Module, device: torch.device | str
) -> None:
    """Run this module's gather beside its current weight, move only the result."""

    def _inputs_to_table(_module, args, kwargs):
        if not args or not torch.is_tensor(args[0]):
            return None
        # A runtime residency promotion can later materialize this table on
        # the device.  Keep the gather input colocated with its current
        # weight instead of unconditionally moving it back to the host.
        return (args[0].to(_module.weight.device),) + args[1:], kwargs

    def _output_to_device(_module, _args, output):
        if not torch.is_tensor(output):
            return output
        return output.to(device, non_blocking=True)

    module.register_forward_pre_hook(_inputs_to_table, with_kwargs=True)
    module.register_forward_hook(_output_to_device)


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
        self._tasks: queue.Queue[Optional[int]] = queue.Queue()
        self._results: Dict[int, Any] = {}
        self._ready = threading.Condition()
        self._pending: Set[int] = set()
        self._broken = False
        self._thread = threading.Thread(
            target=self._run, name="mapped-layer-courier", daemon=True
        )
        self._thread.start()

    def submit(self, layer_idx: int) -> bool:
        """Queue a layer. False when the courier is out of service."""
        if self._broken:
            return False
        with self._ready:
            if layer_idx in self._pending or layer_idx in self._results:
                return True
            self._pending.add(layer_idx)
        self._tasks.put(layer_idx)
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
            layer_idx = self._tasks.get()
            if layer_idx is None:
                return
            try:
                outcome = self._ship(layer_idx, slot_turn)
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

    def _ship(self, layer_idx: int, slot_turn: int):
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


class LayerwiseOffloadManager:
    """A lightweight layerwise CPU offload manager.

    This utility offloads per-layer parameters/buffers from GPU to CPU, and
    supports async H2D prefetch using a dedicated CUDA stream. MPS uses
    synchronous per-layer transfers from the checkpoint-backed CPU tensors.

    Typical usage:
    - Construct the manager with the target model and the list-like module
      attribute that represents transformer blocks (e.g. ``blocks``).
    - Call :meth:`initialize` once to offload weights and prefetch layer 0.
    - During forward, call :meth:`prefetch_layer` for the next layer and
      :meth:`release_layer` for the finished layer.
    """

    # dtype streamed layers are cast to on load; None runs the host-store dtype
    _use_dtype: torch.dtype | None = None

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        layers_attr_str: str,
        num_layers: int,
        enabled: bool,
        pin_cpu_memory: bool = True,
        prefetch_size: int = 1,
        resident_layers: int = 0,
        initialize: bool = True,
        residency_policy: str = RESIDENCY_POLICY_LEADING,
        residency_lifetime: str = RESIDENCY_LIFETIME_STAGE,
        pin_budget: HostPinBudget | None = None,
        pin_component_name: str = "layerwise offload",
        pin_during_initialization: bool = True,
    ) -> None:
        self.model = model
        self.layers_attr_str = layers_attr_str
        self.num_layers = num_layers
        self._synchronous_mps = current_platform.is_mps()
        # mps shares physical memory with the CPU and has no pinned host memory
        # or CUDA-style copy streams
        self.pin_cpu_memory = bool(pin_cpu_memory and not self._synchronous_mps)
        # asked per layer rather than for the whole component; see
        # _plan_pinned_layers
        # A missing budget is not a licence to ignore host memory: without one
        # every layer looked affordable and the copies-do-not-fit check below
        # was never reached. A private budget reads the same host limit.
        self._pin_budget = pin_budget if pin_budget is not None else HostPinBudget()
        self._pin_component_name = pin_component_name
        self._pin_during_initialization = pin_during_initialization
        self._layer_hosting: Dict[int, str] = {}
        # an explicit MPS zero avoids staging the next layer alongside the
        # active one; MPS has no transfer overlap to recover from that cost
        self.prefetch_size = (
            0
            if current_platform.is_mps() and prefetch_size == 0
            else min(max(1, prefetch_size), self.num_layers)
        )
        # Layers held on GPU across denoise steps, instead of being re-streamed
        # every step. `residency_policy` picks *which* layers those are; see
        # compute_streamed_layers for why the choice is not cosmetic.
        self.resident_layers = min(max(0, int(resident_layers)), self.num_layers)
        self.residency_policy = residency_policy
        self._streamed_order = compute_streamed_layers(
            num_layers=self.num_layers,
            resident_layers=self.resident_layers,
            policy=residency_policy,
        )
        self._resident_set = frozenset(range(self.num_layers)) - set(
            self._streamed_order
        )
        residency_lifetime = normalize_residency_lifetime(residency_lifetime)
        if residency_lifetime not in RESIDENCY_LIFETIMES:
            raise ValueError(
                f"unknown residency lifetime {residency_lifetime!r}, expected one "
                f"of {RESIDENCY_LIFETIMES}"
            )
        self.residency_lifetime = residency_lifetime
        # Placed on the device at load and never released: no host copy, no
        # per-request transfer. Empty under `stage`, where the resident set is
        # placed on the device when the component's stage starts running and
        # released when it finishes.
        self._permanent_set = (
            self._resident_set
            if residency_lifetime == RESIDENCY_LIFETIME_PERMANENT
            else frozenset()
        )
        if (
            residency_lifetime == RESIDENCY_LIFETIME_PERMANENT
            and not self._resident_set
        ):
            logger.warning(
                "Layerwise offload: %s asks for permanent residency with no resident "
                "layers, so nothing is kept and every layer streams.",
                pin_component_name,
            )
        # Under `stage`, armed on the first denoise forward so that the
        # load-time prefetch below does not place the whole resident set before
        # the DiT is the active component. Permanent layers are on the device from
        # load, so that set is armed from the start.
        self._residency_active = bool(self._permanent_set)
        # True while load_all_layers materializes every layer for a resident
        # placement; every mapped source is then read exactly once.
        self._materializing_all = False
        # True from a request's start until its last layer has run once: the
        # pass in which a mapped layer's pages may not be in the page cache.
        self._first_pass = True
        self._mapped_populator: Optional[_MappedPopulator] = None
        self._debug_collect_wait_s = 0.0
        # True once _initialize builds the CPU buffers; unlike `enabled` it
        # never flips back, so disable_offload/enable_offload can toggle
        # `enabled` without losing track of which managers can be re-armed.
        self._configured = False
        self.enabled = bool(enabled and torch.get_device_module().is_available())
        if not self.enabled:
            return
        self.device = (
            current_platform.get_local_torch_device()
            if current_platform.is_mps()
            else torch.device(
                current_platform.device_type,
                torch.get_device_module().current_device(),
            )
        )
        self.copy_stream = (
            None if self._synchronous_mps else torch.get_device_module().Stream()
        )

        # ``named_parameters()`` is relative to ``model``, just like the path in
        # ``layers_attr_str``. Anchor the match so a manager for top-level
        # ``blocks`` cannot also capture an unrelated nested list such as
        # ``token_refiner.blocks`` whose forward hooks run at a different time.
        self._layer_name_re = re.compile(
            rf"^{re.escape(layers_attr_str)}\.(?P<layer_idx>\d+)(\.|$)"
        )

        # layer_idx -> {dtype: consolidated_pinned_cpu_tensor}
        # stores the consolidated weight from a same layer, of same dtype
        self._consolidated_cpu_weights: Dict[int, Dict[torch.dtype, torch.Tensor]] = {}
        # layer_idx -> {name: pinned_cpu_tensor_with_original_stride}
        # stores tensors whose original non-contiguous stride/layout must be preserved
        self._strided_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        # layer_idx -> {name: tensor still viewing the checkpoint file}
        # Weights left on their mapping rather than copied into host memory, so
        # the page cache decides what stays resident. Used when the copies would
        # not fit; see _plan_layer_hosting.
        self._mapped_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        self._mapped_bytes = 0
        # mps keeps the original CPU tensor for each layer instead of building a
        # second flattened host copy
        self._mps_cpu_weights: Dict[int, Dict[str, torch.Tensor]] = {}
        # layer_idx -> {name: {dtype, offset, numel, shape}}
        # stores the offset and numel of each weight from a same layer, of same dtype
        self._weight_metadata: Dict[int, Dict[str, Dict[str, Any]]] = {}
        self._permanent_parameter_names: set[str] = set()
        # layer indices that are already in gpu
        self._gpu_layers: Set[int] = set()
        # mapped layers handed to the courier and not yet collected
        self._mapped_courier: Optional[MappedLayerCourier] = None
        self._mapped_store_dirty = False
        self._courier_inflight: Set[int] = set()
        # layer_idx -> torch.get_device_module().Event for fine-grained sync, to make sure the weight is resident in pre-hook
        self._prefetch_events: Dict[int, torch.get_device_module().Event] = {}
        self._graph_capture_keepalive: list[Any] | None = None

        self._named_parameters: Dict[str, torch.nn.Parameter] = {}
        self._named_buffers: Dict[str, torch.Tensor] = {}
        self._offload_placeholders: Dict[torch.dtype, torch.Tensor] = {}
        self._has_dtensor_weights = False
        # A snapshot of this process's mappings, taken now because the weights
        # have just been loaded and their mappings exist.
        self._mapped_regions = MappedRegions()
        # Store forward hooks for removal
        self._forward_hooks: List[Any] = []
        self._last_forwarded_layer: int | None = None  # skip-compute can jump

        if initialize:
            self._initialize()

    def initialize(self) -> None:
        self._initialize()

    def _match_layer_idx(self, name: str) -> int | None:
        m = self._layer_name_re.search(name)
        if not m:
            return None
        try:
            return int(m.group("layer_idx"))
        except Exception:
            return None

    def _managed_parameter_bytes(self) -> int:
        total_bytes = 0
        for name, tensor in self.model.named_parameters():
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            local_tensor = self._to_local_tensor(tensor)
            total_bytes += local_tensor.numel() * local_tensor.element_size()
        return total_bytes

    def _get_shared_empty_tensor(self, dtype: torch.dtype) -> torch.Tensor:
        placeholder = self._offload_placeholders.get(dtype)
        if placeholder is None:
            placeholder = torch.empty((1,), device=self.device, dtype=dtype)
            self._offload_placeholders[dtype] = placeholder
        return placeholder

    @staticmethod
    def _to_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
        if isinstance(tensor, DTensor):
            return tensor.to_local()
        return tensor

    def _wrap_for_target(
        self, target: torch.Tensor, local_tensor: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(target, DTensor):
            return DTensor.from_local(
                local_tensor,
                target.device_mesh,
                target.placements,
                run_check=False,
                # Uneven local shards cannot reconstruct the global layout.
                shape=target.shape,
                stride=target.stride(),
            )
        return local_tensor

    def _get_shared_empty_tensor_for_target(
        self, target: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        return self._wrap_for_target(target, self._get_shared_empty_tensor(dtype))

    @torch.compiler.disable
    def _initialize(self) -> None:
        if not self.enabled:
            return

        if self._synchronous_mps:
            self._named_parameters = dict(self.model.named_parameters())
            self._named_buffers = dict(self.model.named_buffers())
            self._initialize_mps_cpu_weights()
            return

        self._initialize_layer_weights()

        # Keep non-layer parameters resident on GPU. Layer tensors have already
        # been replaced by tiny device placeholders, so this does not reload the
        # offloaded layer weights.
        host_resident = detach_host_resident_tables(self.model)
        if not self._has_dtensor_weights:
            self.model.to(self.device)
        restore_host_resident_tables(host_resident, self.device)

        self._finalize_initialization()

    def _layer_byte_totals(
        self, layer_groups: Dict
    ) -> Tuple[Dict[int, int], Dict[int, int]]:
        """Per layer: (planned host-store bytes, checkpoint-view bytes)."""
        totals: Dict[int, int] = {}
        mapped: Dict[int, int] = {}
        for layer_idx, dtype_to_params in layer_groups.items():
            total = 0
            from_mapping = 0
            for dtype, weights in dtype_to_params.items():
                contiguous_numel = 0
                anonymous_numel = 0
                for _, weight in weights:
                    tensor = self._to_local_tensor(weight)
                    if tensor.is_contiguous():
                        contiguous_numel = _align_numel_offset(contiguous_numel, dtype)
                        contiguous_numel += tensor.numel()
                        if not self._mapped_regions.holds(tensor):
                            anonymous_numel = _align_numel_offset(
                                anonymous_numel, dtype
                            )
                            anonymous_numel += tensor.numel()
                        continue
                    # match empty_strided's allocation, including view holes
                    storage_bytes = (
                        torch.empty_strided(
                            tensor.shape,
                            tensor.stride(),
                            dtype=dtype,
                            device="meta",
                        )
                        .untyped_storage()
                        .nbytes()
                    )
                    total += storage_bytes
                    if self._mapped_regions.holds(tensor):
                        from_mapping += storage_bytes
                total += contiguous_numel * dtype.itemsize
                from_mapping += (contiguous_numel - anonymous_numel) * dtype.itemsize
            totals[layer_idx] = total
            mapped[layer_idx] = from_mapping
        return totals, mapped

    def _plan_layer_hosting(self, layer_groups: Dict) -> Tuple[Dict[int, str], int]:
        """Where each layer's weights live on the host: pinned, pageable or mapped.

        Pinning is what lets the copy stream run ahead of compute; a pageable
        or mapped source transfers synchronously however it is requested.

        The budget used to be asked for the whole component at once, so a DiT
        larger than the whole spendable budget pinned nothing at all. Asking
        per layer spends what there is.

        A layer that misses the budget falls back the way it always did, to a
        pageable copy, and only stays on its mapping when those copies do not
        fit either. The order matters: a pageable copy transfers synchronously,
        since the driver stages it through its own pinned buffer, so it buys
        none of the overlap -- but it is guaranteed resident, where a mapping can
        be dropped and re-read from disk.

        Which layers get pinned matters only through how often each is read.
        A streamed layer is transferred once per denoise step; a resident one is
        transferred once per stage, so a pin on it is worth about 1/steps of the
        same pin on a streamed layer. Streamed layers therefore get the budget
        first, in streamed order, which is also deterministic. Unpinning a
        resident layer costs one possibly-faulting arming copy per request and
        buys a whole layer's worth of per-step overlap.

        Permanent resident layers are not in ``layer_groups``: they live on the
        device with no host copy, so there is nothing here to host.
        """
        totals, mapped = self._layer_byte_totals(layer_groups)
        if host_copies_are_redundant():
            hosting = _shared_pool_hosting(totals, mapped)
            logger.info(
                "Layerwise offload: %s keeps %d of %d layers on the checkpoint "
                "mapping (host and device share one memory pool, so a pinned or "
                "pageable copy would hold the same bytes twice); %d layers "
                "without a mapping stay pageable.",
                self._pin_component_name,
                sum(1 for where in hosting.values() if where == "mapped"),
                len(totals),
                sum(1 for where in hosting.values() if where == "pageable"),
            )
            return hosting, 0
        pinned_bytes = 0
        hosting: Dict[int, str] = {}
        pin_order: List[int] = []
        spendable = self._pin_budget.spendable_bytes
        streamed = [idx for idx in self._streamed_order if idx in totals]
        resident = [idx for idx in sorted(totals) if idx not in set(streamed)]
        for layer_idx in streamed + resident:
            layer_bytes = totals[layer_idx]
            if (
                self.pin_cpu_memory
                and self._pin_during_initialization
                and pinned_bytes + layer_bytes <= spendable
            ):
                hosting[layer_idx] = "pinned"
                pinned_bytes += layer_bytes
                pin_order.append(layer_idx)
            else:
                hosting[layer_idx] = "pageable"

        def anonymous_new_bytes() -> int:
            # What this plan adds, net, to anonymous memory. A store buffer
            # that replaces an anonymous original -- the non-view share, such
            # as a fused qkv -- is a wash: the original is freed when its
            # parameter is rebound. The net cost of hosting a layer off its
            # mapping is therefore only the checkpoint-view share it copies in,
            # and a layer left on the mapping adds nothing.
            return sum(
                mapped[idx] for idx, where in hosting.items() if where != "mapped"
            )

        unpinned = [idx for idx, where in hosting.items() if where != "pinned"]
        # The pins are booked but not yet allocated, so what the plan adds has
        # to be weighed as one sum against the live reading. Asking about any
        # one tier alone counts the same free bytes twice, and the error only
        # ever says "fits".
        if unpinned and host_copies_would_not_fit(anonymous_new_bytes()):
            for layer_idx in unpinned:
                if mapped[layer_idx]:
                    hosting[layer_idx] = "mapped"
            # If the pins alone still do not fit, pins are what there is to
            # give back. The tail of the pin order holds the least valuable
            # ones, so they go first.
            while pin_order and host_copies_would_not_fit(anonymous_new_bytes()):
                layer_idx = pin_order.pop()
                hosting[layer_idx] = "mapped" if mapped[layer_idx] else "pageable"
                pinned_bytes -= totals[layer_idx]
            if host_copies_would_not_fit(anonymous_new_bytes()):
                logger.warning(
                    "Layerwise offload: %s adds %.2f GiB of anonymous host "
                    "memory that no mapping can absorb, and %.2f GiB is "
                    "available. Expect the host to be the limit.",
                    self._pin_component_name,
                    anonymous_new_bytes() / 1024**3,
                    host_memory_available_bytes() / 1024**3,
                )
        if pinned_bytes:
            self._pin_budget.request(
                component_name=self._pin_component_name, weight_bytes=pinned_bytes
            )

        if unpinned:
            counts = {where: 0 for where in ("pinned", "pageable", "mapped")}
            for where in hosting.values():
                counts[where] += 1
            logger.info(
                "Layerwise offload: %s pins %d of %d layers (%.2f GiB of %.2f GiB "
                "spendable). Of the rest, %d are copied into pageable host memory "
                "and %d stay on the checkpoint mapping. Pinning every layer would "
                "need %.2f GiB.",
                self._pin_component_name,
                counts["pinned"],
                len(totals),
                pinned_bytes / 1024**3,
                spendable / 1024**3,
                counts["pageable"],
                counts["mapped"],
                sum(totals.values()) / 1024**3,
            )
        return hosting, pinned_bytes

    def _initialize_layer_weights(self) -> None:
        self._named_parameters = dict(self.model.named_parameters())
        self._named_buffers = dict(self.model.named_buffers())

        # 1. collect and group layer parameters by dtype. Keep buffers resident:
        # shared buffers such as RoPE caches may be referenced by many layers.
        layer_groups: Dict[int, Dict[torch.dtype, List[Tuple[str, torch.Tensor]]]] = {}
        for name, tensor in self._named_parameters.items():
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            # Prepared-kernel caches retain their weight tensors. A streamed
            # parameter must opt out or every prefetched layer remains alive
            # after its post-hook releases it.
            setattr(tensor, "_sglang_layerwise_offloaded", True)
            self._has_dtensor_weights = self._has_dtensor_weights or isinstance(
                tensor, DTensor
            )
            local_tensor = self._to_local_tensor(tensor)
            layer_groups.setdefault(layer_idx, {}).setdefault(
                local_tensor.dtype, []
            ).append((name, tensor))

        permanent_groups = {
            layer_idx: groups
            for layer_idx, groups in layer_groups.items()
            if layer_idx in self._permanent_set
        }
        if permanent_groups:
            self._place_permanent_layers(permanent_groups)
            layer_groups = {
                layer_idx: groups
                for layer_idx, groups in layer_groups.items()
                if layer_idx not in self._permanent_set
            }

        layer_hosting, untracked_bytes = self._plan_layer_hosting(layer_groups)
        self._layer_hosting = dict(layer_hosting)
        try:
            for storage in self._initialize_host_stores(layer_groups, layer_hosting):
                self._pin_budget.track_storage(storage)
                untracked_bytes -= storage.nbytes()
        finally:
            # failed allocations have no storage finalizer to return their allowance
            self._pin_budget.release(untracked_bytes)

    def _copy_to_device_keeping_layout(
        self, local_weight: torch.Tensor
    ) -> torch.Tensor:
        """One device copy of a weight, with a strided view's layout kept.

        Same reason as the strided host store: a transposed FP8 view has to
        keep its layout, and `.to()` does not promise that.
        """
        if local_weight.is_contiguous():
            return local_weight.to(self.device, non_blocking=False)
        device_tensor = torch.empty_strided(
            size=local_weight.shape,
            stride=local_weight.stride(),
            dtype=local_weight.dtype,
            device=self.device,
        )
        device_tensor.copy_(local_weight, non_blocking=False)
        return device_tensor

    def _place_permanent_layers(self, layer_groups: Dict) -> None:
        """Move the permanent resident layers to the device, once, with no host store.

        They are never released, so a host copy would be a reload source for a
        reload that never comes; dropping it is the point. Doing this before
        the hosting plan also keeps these bytes out of the pin budget, which is
        for layers that stream.
        """
        placed_bytes = 0
        with torch.inference_mode(False), torch.no_grad():
            for layer_idx, dtype_to_params in layer_groups.items():
                for weights in dtype_to_params.values():
                    for name, weight in weights:
                        device_tensor = self._copy_to_device_keeping_layout(
                            self._to_local_tensor(weight)
                        )
                        placed_bytes += (
                            device_tensor.numel() * device_tensor.element_size()
                        )
                        weight.data = self._wrap_for_target(weight, device_tensor)
                        self._permanent_parameter_names.add(name)
                self._gpu_layers.add(layer_idx)
        logger.info(
            "Layerwise offload: %s placed %d permanent resident layers (%.2f GiB) "
            "on the device at load; no host copy is kept.",
            self._pin_component_name,
            len(layer_groups),
            placed_bytes / (1 << 30),
        )

    def _initialize_host_stores(
        self, layer_groups: Dict, layer_hosting: Dict[int, str]
    ) -> Iterator[torch.UntypedStorage]:
        """Yield each pinned allocation to transfer its lease."""
        # 2. concat and offload (in pinned memory)
        for layer_idx, dtype_to_params in layer_groups.items():
            self._consolidated_cpu_weights[layer_idx] = {}
            self._strided_cpu_weights[layer_idx] = {}
            self._mapped_cpu_weights[layer_idx] = {}
            self._weight_metadata[layer_idx] = {}

            hosting = layer_hosting.get(layer_idx, "pinned")
            pin_this_layer = hosting == "pinned"

            for dtype, weights in dtype_to_params.items():
                contiguous_weights: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
                for name, weight in weights:
                    local_weight = self._to_local_tensor(weight)
                    if (
                        hosting == "mapped"
                        and local_weight.is_contiguous()
                        and self._mapped_regions.holds(local_weight)
                    ):
                        # Only a contiguous view can stay mapped: the reload
                        # path allocates contiguous and would drop any other
                        # layout without saying so.
                        # Already a view into the checkpoint. Copying it would
                        # add a second copy of bytes the page cache holds
                        # anyway, and that copy is what does not fit.
                        # `_to_local_tensor` hands back the parameter itself
                        # for anything that is not a DTensor, so storing it
                        # directly stores the parameter -- and `weight.data`
                        # below swaps that same object's storage for a (1,)
                        # placeholder, leaving the placeholder in the store.
                        # Keep an independent tensor over the mapped storage.
                        self._mapped_cpu_weights[layer_idx][name] = (
                            local_weight.detach().view_as(local_weight)
                        )
                        self._weight_metadata[layer_idx][name] = {
                            "dtype": local_weight.dtype,
                            "shape": tuple(local_weight.shape),
                            "preserve_strides": False,
                            "mapped": True,
                        }
                        self._mapped_bytes += local_weight.untyped_storage().nbytes()
                        weight.data = self._get_shared_empty_tensor_for_target(
                            weight, local_weight.dtype
                        )
                        continue
                    if local_weight.is_contiguous():
                        contiguous_weights.append((name, weight, local_weight))
                        continue

                    # Preserve non-contiguous layouts such as the transposed FP8
                    # weight views expected by CUTLASS kernels.
                    if pin_this_layer:
                        cpu_tensor = _pinned_empty(
                            local_weight.shape,
                            dtype=dtype,
                            stride=local_weight.stride(),
                        )
                    else:
                        cpu_tensor = torch.empty_strided(
                            size=local_weight.shape,
                            stride=local_weight.stride(),
                            dtype=dtype,
                        )
                    if pin_this_layer:
                        yield cpu_tensor.untyped_storage()
                    cpu_tensor.copy_(local_weight)
                    self._strided_cpu_weights[layer_idx][name] = cpu_tensor
                    self._weight_metadata[layer_idx][name] = {
                        "dtype": dtype,
                        "shape": local_weight.shape,
                        "stride": local_weight.stride(),
                        "preserve_strides": True,
                    }
                    weight.data = self._get_shared_empty_tensor_for_target(
                        weight, dtype
                    )

                if not contiguous_weights:
                    continue

                current_offset = 0
                aligned_offsets: Dict[str, int] = {}
                for name, weight, local_weight in contiguous_weights:
                    # Some fused diffusion kernels require tensor base pointers to
                    # satisfy a 32-byte alignment contract. Reusing one flat buffer
                    # is still fine, but each logical tensor slice must start on an
                    # aligned offset inside that buffer.
                    current_offset = _align_numel_offset(current_offset, dtype)
                    aligned_offsets[name] = current_offset
                    current_offset += local_weight.numel()

                total_numel = current_offset

                cpu_buffer, populated = self._prepare_host_buffer(
                    contiguous_weights,
                    aligned_offsets,
                    total_numel,
                    dtype,
                    pin_this_layer,
                )
                if pin_this_layer:
                    yield cpu_buffer.untyped_storage()

                for name, weight, local_weight in contiguous_weights:
                    current_offset = aligned_offsets[name]
                    numel = local_weight.numel()
                    if not populated:
                        cpu_buffer[current_offset : current_offset + numel].copy_(
                            local_weight.flatten()
                        )
                    self._weight_metadata[layer_idx][name] = {
                        "dtype": dtype,
                        "offset": current_offset,
                        "numel": numel,
                        "shape": local_weight.shape,
                        "stride": local_weight.stride(),
                        "preserve_strides": False,
                    }

                    weight.data = self._get_shared_empty_tensor_for_target(
                        weight, dtype
                    )

                    current_offset += numel

                self._consolidated_cpu_weights[layer_idx][dtype] = cpu_buffer

    @staticmethod
    def _prepare_host_buffer(
        weights: List[Tuple[str, torch.Tensor, torch.Tensor]],
        offsets: Dict[str, int],
        total_numel: int,
        dtype: torch.dtype,
        pin: bool,
    ) -> Tuple[torch.Tensor, bool]:
        """Return a host buffer and whether CPU weights already populate it."""
        nbytes = total_numel * dtype.itemsize
        if (
            pin
            and nbytes >= _REGISTER_MIN_BYTES
            and all(local.device.type == "cpu" for _, _, local in weights)
        ):
            storage = _shared_storage(nbytes)
            if storage is not None:
                buffer = torch.empty(0, dtype=dtype).set_(
                    storage, 0, (total_numel,), (1,)
                )
                # CPU copies populate pages in parallel before registration;
                # GPU copies must keep their pinned destination to avoid staging
                for name, _, local in weights:
                    offset = offsets[name]
                    buffer[offset : offset + local.numel()].copy_(local.flatten())
                if _pin_in_place(buffer):
                    return buffer, True
                # retain the originals until registration succeeds so fallback
                # does not hold an extra full-size populated allocation
                del buffer, storage

        buffer = (
            _pinned_empty(total_numel, dtype=dtype)
            if pin
            else torch.empty(total_numel, dtype=dtype)
        )
        # the caller must attach the pin lease before a fallible pinned copy
        return buffer, False

    def _finalize_initialization(self) -> None:
        # prefetch the head of the stream for warm-up. Under `stage` residency
        # is not armed yet, so this is layer 0 regardless of policy; permanent
        # layers are already on the device, so the head is the first streamed one.
        self.prepare_for_next_req(non_blocking=False)

        self.register_forward_hooks()
        self._configured = True
        if self.residency_policy == RESIDENCY_POLICY_STRIDED and self._streamed_order:
            # Printed because the layout is the whole point of the policy, and
            # "did it actually stride?" is otherwise only answerable from a
            # profile.
            logger.debug(
                "Strided residency streams layers %s (%d of %d)",
                list(self._streamed_order),
                len(self._streamed_order),
                self.num_layers,
            )

    def _head_of_stream(self) -> list[int]:
        """The first layers the coming forward will have to stream in.

        Before residency is armed nothing is pinned, so the forward starts at
        layer 0 like any other; afterwards the first streamed layer is whichever
        the policy put first, which under `strided` is not necessarily layer 0.
        """
        count = min(self.prefetch_size, self.num_layers)
        if not self._residency_active:
            return list(range(count))
        return self._next_streamed(after=-1, count=count)

    @torch.compiler.disable
    def _initialize_mps_cpu_weights(self) -> None:
        for name, tensor in self._named_parameters.items():
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None or layer_idx >= self.num_layers:
                continue
            if layer_idx in self._permanent_set:
                # Placed once, no CPU copy kept.
                tensor.data = self._wrap_for_target(
                    tensor,
                    self._copy_to_device_keeping_layout(self._to_local_tensor(tensor)),
                )
                self._permanent_parameter_names.add(name)
                self._gpu_layers.add(layer_idx)
                continue
            local_tensor = self._to_local_tensor(tensor).detach()
            cpu_tensor = (
                local_tensor
                if local_tensor.device.type == "cpu"
                else local_tensor.to("cpu")
            )
            self._mps_cpu_weights.setdefault(layer_idx, {})[name] = cpu_tensor
            self._weight_metadata.setdefault(layer_idx, {})[name] = {
                "dtype": cpu_tensor.dtype,
            }
            tensor.data = self._get_shared_empty_tensor_for_target(
                tensor, cpu_tensor.dtype
            )

        torch.mps.empty_cache()
        self.register_forward_hooks()
        self._configured = True
        logger.info(
            f"Initialized synchronous MPS layerwise offload with {self.num_layers} layers"
        )

    def prepare_for_next_req(self, non_blocking=True):
        """
        Prepare for the next round of denoising loop with prefetching the necessary layers
        """
        if getattr(self, "_graph_capture_keepalive", None) is not None:
            non_blocking = True
        self._last_forwarded_layer = None
        self._release_unneeded_streamed_layers(keep=set(self._head_of_stream()))

        # The resident set first: it has to be there for the whole step, and the
        # caller decides whether to block on it. Permanent layers never left.
        for layer_idx in sorted(self._retained_set - self._permanent_set):
            self.prefetch_layer(layer_idx, non_blocking=non_blocking)
        if not non_blocking and self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # The head of the stream is issued after that wait, and always
        # asynchronously. wait_stream drains the whole copy stream, so issuing
        # it first would make the caller block on a layer it does not need yet:
        # this runs from the layer-0 pre-hook on every denoise step, and under
        # `leading` the first streamed layer is `resident_layers` away, one full
        # transfer (~48 ms on the 50-layer H3 DiT) ahead of a layer 0 that is
        # already pinned. The per-layer wait_event in the pre-hook blocks
        # exactly when the weights are needed and no earlier.
        for layer_idx in self._head_of_stream():
            self.prefetch_layer(layer_idx, non_blocking=True)

    @property
    def holds_residents(self) -> bool:
        """True if this manager keeps a resident layer set beyond the streaming
        prefetch window. Under `stage` that set is released when the component's
        stage finishes; under `permanent` it never is."""
        return self.enabled and self.resident_layers > 0

    @property
    def _retained_layers(self) -> int:
        """How many layers are currently held across denoise steps; 0 until armed."""
        return self.resident_layers if self._residency_active else 0

    @property
    def _retained_set(self) -> frozenset[int]:
        """Which layers are currently held across denoise steps; empty until armed."""
        return self._resident_set if self._residency_active else frozenset()

    def _next_streamed(self, *, after: int, count: int) -> List[int]:
        """The next ``count`` streamed layers after ``after``, wrapping around.

        Under ``leading`` this is just the following indices, but under
        ``strided`` the immediate successor is usually resident, so prefetching
        ``after + 1`` would be a no-op and the real next transfer would not
        start until its own layer was already running.
        """
        total = len(self._streamed_order)
        if total == 0:
            return []
        start = bisect.bisect_right(self._streamed_order, after)
        return [
            self._streamed_order[(start + offset) % total]
            for offset in range(min(count, total))
        ]

    def _release_unneeded_streamed_layers(self, *, keep: Set[int]) -> None:
        """Free streamed layers that are on GPU but not in ``keep`` or resident."""
        retain = set(self._retained_set) | keep
        for layer_idx in list(self._gpu_layers):
            if layer_idx not in retain:
                self.release_layer(layer_idx)

    def _release_skip_gap(self, *, last_ran: int, next_ran: int) -> None:
        """Free speculative prefetches in ``(last_ran, next_ran)`` after a jump."""
        if next_ran <= last_ran + 1:
            return
        retain = set(self._retained_set)
        for layer_idx in range(last_ran + 1, next_ran):
            if layer_idx not in retain:
                self.release_layer(layer_idx)

    def advise_mapped_pages_cold(self, *, room_bytes: Optional[int] = None) -> int:
        """Hand this stage's mapped pages back in the order that keeps the next
        request fast. Returns the bytes paged out.

        With host and device in one pool the page cache cannot always hold the
        whole request cycle. Plain LRU then evicts, at each phase boundary,
        exactly the pages the next phase needs: a cyclic scan just larger
        than the cache misses everywhere (measured on a GB10: ~100 GiB re-read
        per request). Deactivating a component's pages (MADV_COLD) once its
        stage is over fixes the cross-component case.

        When the component's own stream is larger than the room the cache will
        have for it (``room_bytes``), the same pathology happens inside the
        stage: faulting layer 40 in evicts layer 0, which the next request
        reads first. Measured on a GB10 with a 45 GiB encoder and ~30 GiB of
        room, every page fault reclaimed synchronously and the stage took
        38 s at 1.2 GiB/s. So the head of the stream -- as many layers as do
        not fit -- is paged out now, deterministically, and the tail is left
        cold: the next request reads the head from disk at full parallel
        speed into free pages and hits the cache for everything else.
        """
        order = [
            idx for idx in self._streamed_order if self._mapped_cpu_weights.get(idx)
        ]
        order += [
            idx
            for idx in self._mapped_cpu_weights
            if idx not in set(order) and self._mapped_cpu_weights.get(idx)
        ]
        layer_bytes = {
            idx: sum(
                t.numel() * t.element_size()
                for t in self._mapped_cpu_weights[idx].values()
            )
            for idx in order
        }
        total = sum(layer_bytes.values())
        excess = 0
        if room_bytes is not None and total > room_bytes:
            excess = total - room_bytes
        paged_out = 0
        for idx in order:
            reclaim = paged_out < excess
            for tensor in self._mapped_cpu_weights[idx].values():
                _advise_mapped_source_cold(tensor, reclaim=reclaim)
            if reclaim:
                paged_out += layer_bytes[idx]
        return paged_out

    def _ensure_mapped_populator(self) -> Optional[_MappedPopulator]:
        if self._mapped_populator is None and _libc is not None:
            self._mapped_populator = _MappedPopulator()
        return self._mapped_populator

    def _await_mapped_populated(self, layer_idx: int) -> bool:
        populator = self._mapped_populator
        return populator is not None and populator.wait(layer_idx)

    def _populate_ahead(self, layer_idx: int) -> None:
        """On a cold pass, fault the next streamed layers in from parallel threads."""
        populator = self._ensure_mapped_populator()
        if populator is None:
            return
        for ahead in self._next_streamed(after=layer_idx, count=MAPPED_POPULATE_AHEAD):
            if ahead in self._gpu_layers or ahead in self._courier_inflight:
                continue
            populator.submit(ahead, self._mapped_cpu_weights.get(ahead, {}).values())

    def _log_direct_read_summary(self) -> None:
        """One line per pass that went to the drive: how much, and what the probe saw."""
        courier = self._mapped_courier
        if courier is None:
            return
        stats = courier.stats
        seen = getattr(
            self,
            "_direct_read_seen",
            {"bytes": 0, "cached": 0, "probes": 0, "fraction_sum": 0.0},
        )
        direct_bytes = stats["direct_read_bytes"] - seen["bytes"]
        cached = stats["cached_layers"] - seen["cached"]
        probes = stats["probes"] - seen["probes"]
        fraction_sum = stats["probe_fraction_sum"] - seen["fraction_sum"]
        self._direct_read_seen = {
            "bytes": stats["direct_read_bytes"],
            "cached": stats["cached_layers"],
            "probes": stats["probes"],
            "fraction_sum": stats["probe_fraction_sum"],
        }
        if direct_bytes <= 0:
            return
        logger.info(
            "Layerwise offload: %s read %.1f GiB straight from the drive this pass "
            "(%d tensors served from the page cache; mean sampled residency %.2f "
            "over %d probes).",
            self.layers_attr_str,
            direct_bytes / 1024**3,
            cached,
            fraction_sum / probes if probes else -1.0,
            probes,
        )

    def _log_debug_timing(self) -> None:
        """Debug: where this stage's layer traffic spent its time."""
        if not envs.SGLANG_DIFFUSION_DEBUG_LAYERWISE_TIMING:
            return
        courier = self._mapped_courier
        populator = self._mapped_populator
        if courier is None or not courier.stats["layers"]:
            self._debug_collect_wait_s = 0.0
            return
        cs = courier.stats
        ps = (
            populator.stats
            if populator is not None
            else {"populate_s": 0.0, "bytes": 0, "layers": 0}
        )
        logger.info(
            "Layerwise timing %s: layers=%d bytes=%.2fGiB direct=%s | courier: slot_sync=%.2fs "
            "populate_wait=%.2fs populate=%.2fs memcpy=%.2fs (direct_read=%.2fs %.2fGiB) "
            "h2d_issue=%.2fs | populator: "
            "layers=%d bytes=%.2fGiB busy=%.2fs | compute thread collect wait=%.2fs",
            self.layers_attr_str,
            cs["layers"],
            cs["bytes"] / (1024**3),
            courier._direct_copy,
            cs["slot_sync_s"],
            cs["populate_wait_s"],
            cs["populate_s"],
            cs["memcpy_s"],
            cs["direct_read_s"],
            cs["direct_read_bytes"] / (1024**3),
            cs["h2d_issue_s"],
            ps["layers"],
            ps["bytes"] / (1024**3),
            ps["populate_s"],
            self._debug_collect_wait_s,
        )
        for key in cs:
            cs[key] = 0.0 if isinstance(cs[key], float) else 0
        if populator is not None:
            with populator._lock:
                for key in ps:
                    ps[key] = 0.0 if isinstance(ps[key], float) else 0
        self._debug_collect_wait_s = 0.0

    def _mapped_source_may_be_cold(self, layer_idx: int) -> bool:
        """Whether this copy is the first read of the layer in this request."""
        return self._first_pass or self._materializing_all

    def _mapped_source_is_cold(self, layer_idx: int) -> bool:
        """Whether a mapped layer's file pages may go once its device copy lands.

        Only while every layer is being materialized for a permanent resident
        placement: those pages are not read again until a demotion. A
        stage-scoped resident set is re-armed from the same pages on the next
        request, and a streamed layer is re-read every step; marking either
        cold made the kernel evict exactly what the next request needed
        (measured on a GB10 as a 60 s first denoise step re-reading 23 GiB).
        """
        return self._materializing_all

    @torch.compiler.disable
    def _activate_residency(self) -> None:
        """Arm the resident set on the first denoise forward. The pinning itself is
        done by the ``prepare_for_next_req`` that follows in the same hook."""
        self._residency_active = True

    def get_target_with_name(self, name: str) -> torch.Tensor:
        """get the target model weight/buffer to be replaced"""
        if name in self._named_parameters:
            return self._named_parameters[name]
        if name in self._named_buffers:
            return self._named_buffers[name]
        for alias in offload_param_name_aliases(name):
            if alias in self._named_parameters:
                return self._named_parameters[alias]
            if alias in self._named_buffers:
                return self._named_buffers[alias]
        raise KeyError(name)

    def refresh_named_targets(self) -> None:
        """Repoint manager targets after LoRA wrap (``*.base_layer.weight``)."""
        live = dict(self.model.named_parameters())
        live_buffers = dict(self.model.named_buffers())
        for name in list(self._named_parameters):
            for alias in offload_param_name_aliases(name):
                if alias in live:
                    self._named_parameters[name] = live[alias]
                    break
        for name in list(self._named_buffers):
            if name in live_buffers:
                self._named_buffers[name] = live_buffers[name]

    def get_cpu_weight(self, name: str) -> torch.Tensor | None:
        """Current manager CPU tensor for ``name``, or None."""
        if not self.has_cpu_weight(name):
            return None
        layer_idx = self._match_layer_idx(name)
        if layer_idx is None:
            return None
        if self._synchronous_mps:
            return self._mps_cpu_weights.get(layer_idx, {}).get(name)
        meta = self._weight_metadata.get(layer_idx, {}).get(name)
        if meta is None:
            return None
        if meta.get("mapped", False):
            return self._mapped_cpu_weights[layer_idx][name]
        if meta.get("preserve_strides", False):
            return self._strided_cpu_weights[layer_idx][name]
        dtype = meta["dtype"]
        offset = meta["offset"]
        numel = meta["numel"]
        shape = meta["shape"]
        return self._consolidated_cpu_weights[layer_idx][dtype][
            offset : offset + numel
        ].reshape(shape)

    def set_use_dtype(self, dtype: torch.dtype | None) -> None:
        """Cast streamed layers to ``dtype`` as they load; the host stores keep theirs."""
        if dtype == self._use_dtype:
            return
        # layers on the device were loaded for the previous dtype
        self._release_layers(drop_resident=True)
        self._use_dtype = dtype

    def _in_use_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        if (
            self._use_dtype is None
            or not tensor.is_floating_point()
            or tensor.dtype == self._use_dtype
        ):
            return tensor
        return tensor.to(self._use_dtype)

    @torch.compiler.disable
    def prefetch_layer(self, layer_idx: int, non_blocking: bool = True) -> None:
        """
        idempotent
        """
        if not self.enabled or self.device is None:
            return
        capture_keepalive = getattr(self, "_graph_capture_keepalive", None)
        if capture_keepalive is not None:
            non_blocking = True
        if layer_idx < 0 or layer_idx >= self.num_layers:
            return
        finish_offload_writeback()
        if self._mapped_store_dirty:
            self._reset_mapped_courier()
        if layer_idx in self._gpu_layers:
            return
        if layer_idx in self._courier_inflight:
            if non_blocking:
                return
            self._collect_mapped_layer(layer_idx)
            return
        if self._synchronous_mps:
            cpu_weights = self._mps_cpu_weights.get(layer_idx)
            if not cpu_weights:
                return
            with torch.inference_mode(False), torch.no_grad():
                for name, cpu_tensor in cpu_weights.items():
                    target = self.get_target_with_name(name)
                    target.data = self._wrap_for_target(
                        target,
                        cpu_tensor.to(device=self.device, non_blocking=False),
                    )
            self._gpu_layers.add(layer_idx)
            return
        if layer_idx not in self._consolidated_cpu_weights and not (
            self._mapped_cpu_weights.get(layer_idx)
        ):
            return
        if self.copy_stream is not None:
            self.copy_stream.wait_stream(torch.get_device_module().current_stream())
            stream_context = torch.get_device_module().stream(self.copy_stream)
        else:
            # the device has no CUDA-like stream or pinned-memory support
            non_blocking = False
            stream_context = nullcontext()

        # A mapped source is synchronous on this thread however the copy is
        # requested, so hand those weights to the courier and let it overlap
        # this layer's transfer with the previous layer's compute. Blocking
        # callers keep the direct path: they need the weights now.
        ship_mapped = False
        if self._mapped_cpu_weights.get(layer_idx) and (
            non_blocking or self._blocking_load_via_courier()
        ):
            courier = self._ensure_mapped_courier()
            if courier is not None and courier.submit(layer_idx):
                self._courier_inflight.add(layer_idx)
                ship_mapped = True
                if (
                    non_blocking
                    and not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED
                    and not courier.direct_read
                ):
                    # Schedule the disk read for this layer's pages now, in
                    # one bulk request, so it overlaps the previous layer's
                    # compute instead of trickling in at fault-time beats.
                    advise_willneed(self._mapped_cpu_weights[layer_idx].values())
                    if self._first_pass:
                        # On the pass that may find pages cold, keep the drive
                        # saturated several layers ahead from parallel threads:
                        # one sequential stream idles the NVMe at ~1 GiB/s
                        # while a layer is staged and computed; twelve streams
                        # within one shard measured ~3 GiB/s on a GB10.
                        self._populate_ahead(layer_idx)

        # create gpu buffer and load from CPU buffer
        gpu_buffers: Dict[torch.dtype, torch.Tensor] = {}
        with (
            torch.inference_mode(False),
            torch.no_grad(),
            stream_context,
        ):
            for dtype, cpu_buffer in self._consolidated_cpu_weights.get(
                layer_idx, {}
            ).items():
                gpu_buffer = torch.empty(
                    cpu_buffer.shape, dtype=dtype, device=self.device
                )
                gpu_buffer.copy_(cpu_buffer, non_blocking=non_blocking)
                # offsets count elements, so they still index the cast buffer
                gpu_buffers[dtype] = self._in_use_dtype(gpu_buffer)

            # restore model's weights by their metadata using the same copy stream
            # so the recorded event covers both flat-buffer and stride-preserving copies.
            for name, meta in self._weight_metadata[layer_idx].items():
                target = self.get_target_with_name(name)
                if meta.get("mapped", False):
                    if ship_mapped:
                        # the courier stages and ships these; bound at collect
                        continue
                    # Straight from the mapping. Not pinned, so this copy runs
                    # on the compute thread rather than ahead of it, and a page
                    # the kernel has reclaimed is faulted back in here.
                    cpu_tensor = self._mapped_cpu_weights[layer_idx][name]
                    if not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_WILLNEED:
                        # A blocking read on this thread: fault the range in
                        # sequentially so a cold cache fills at drive speed.
                        populate_mapped_source([cpu_tensor])
                    gpu_tensor = torch.empty(
                        meta["shape"], dtype=meta["dtype"], device=self.device
                    )
                    gpu_tensor.copy_(cpu_tensor, non_blocking=False)
                    if self._mapped_source_is_cold(layer_idx):
                        _advise_mapped_source_cold(cpu_tensor, reclaim=True)
                    target.data = self._wrap_for_target(
                        target, self._in_use_dtype(gpu_tensor)
                    )
                    continue

                if meta.get("preserve_strides", False):
                    # Recreate the original view layout instead of flatten+view.
                    # ModelOpt FP8 relies on a transposed runtime weight layout,
                    # so preserving stride is part of correctness, not just an
                    # optimization detail.
                    cpu_tensor = self._strided_cpu_weights[layer_idx][name]
                    gpu_tensor = torch.empty_strided(
                        size=meta["shape"],
                        stride=meta["stride"],
                        dtype=meta["dtype"],
                        device=self.device,
                    )
                    gpu_tensor.copy_(cpu_tensor, non_blocking=non_blocking)
                    target.data = self._wrap_for_target(
                        target, self._in_use_dtype(gpu_tensor)
                    )
                    continue

                dtype = meta["dtype"]
                gpu_buffer = gpu_buffers[dtype]

                # map the parameter's data to the correct slice of the GPU buffer;
                # as_strided keeps size-one-dim strides, which pick the conv layout
                local_tensor = gpu_buffer[
                    meta["offset"] : meta["offset"] + meta["numel"]
                ].as_strided(meta["shape"], meta["stride"])
                target.data = self._wrap_for_target(target, local_tensor)

        if self.copy_stream is not None and capture_keepalive is None:
            # record after all copies so the consumer waits for every weight copy
            event = torch.get_device_module().Event()
            event.record(self.copy_stream)
            self._prefetch_events[layer_idx] = event

        if not ship_mapped:
            self._gpu_layers.add(layer_idx)
        elif not non_blocking:
            self._collect_mapped_layer(layer_idx)

    def _blocking_load_via_courier(self) -> bool:
        """Whether a blocking load should still go through the courier.

        A caller that needs the layer now (arming a resident set, the
        materialization of a permanent placement) otherwise faults the
        mapping in on this thread; when the courier reads directly, cold
        pages arrive at the drive's rate instead (measured 4.7 s vs 12 s for
        the same 47 GiB on one NVMe).
        """
        courier = self._ensure_mapped_courier()
        return courier is not None and courier.direct_read

    def _reset_mapped_courier(self) -> None:
        """Drop courier state after LoRA rewrites a mapped CPU store."""
        courier = self._mapped_courier
        if courier is not None:
            courier.close()
            self._mapped_courier = None
        self._courier_inflight.clear()
        self._mapped_store_dirty = False

    def _ensure_mapped_courier(self) -> Optional[MappedLayerCourier]:
        """The courier, built on first use; None where it cannot help."""
        if self._mapped_courier is not None:
            return self._mapped_courier
        if envs.SGLANG_DIFFUSION_DISABLE_MAPPED_COURIER:
            return None
        if getattr(self, "_courier_retired", False):
            # a courier that failed stays retired: its layers keep the synchronous copy
            return None
        if self.copy_stream is None or self._synchronous_mps:
            return None
        if not self._mapped_bytes:
            return None
        try:
            self._mapped_courier = MappedLayerCourier(
                mapped_cpu_weights=self._mapped_cpu_weights,
                weight_metadata=self._weight_metadata,
                device=self.device,
                pin_slots=current_platform.is_cuda(),
                # Measured on a GB10: a copy_ straight from file-backed pages ran
                # at 0.67 GiB/s (the driver stages pageable sources page by
                # page) and the process's anonymous memory grew past 100 GiB;
                # the pinned slots stay even on a shared pool.
                direct_copy=False,
                # A host that cannot cache the mapping re-reads it from the
                # drive every pass anyway, through 4 KiB faults at the mercy
                # of readahead; O_DIRECT into the slots reads at the drive's
                # sequential rate (9.4 vs ~1.1 GiB/s on a GB10 NVMe).
                direct_read=(
                    (
                        host_copies_are_redundant()
                        or page_cache_cannot_hold(self._mapped_bytes)
                    )
                    and not envs.SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ
                    # the size floor guards components re-streamed many times
                    # per request; one armed once (every layer resident) has
                    # no such pass to protect
                    and (
                        self._mapped_bytes >= MAPPED_DIRECT_READ_MIN_BYTES
                        or not self._streamed_order
                    )
                ),
                direct_read_always=host_copies_are_redundant(),
                cold_source=self._mapped_source_is_cold,
                populate_source=self._mapped_source_may_be_cold,
                await_populated=self._await_mapped_populated,
            )
            logger.info(
                "Layerwise offload: %s ships mapped layers through a courier "
                "thread with %d pinned slots, so their device copies overlap "
                "compute instead of stalling it.",
                self.layers_attr_str,
                MappedLayerCourier._NUM_SLOTS,
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            logger.info(
                "Layerwise offload: no courier for mapped layers (%s); they "
                "keep the synchronous copy.",
                exc,
            )
            self._mapped_courier = None
            self._courier_retired = True
        return self._mapped_courier

    def _collect_mapped_layer(self, layer_idx: int) -> None:
        """Bind a shipped layer's tensors on the compute thread."""
        courier = self._mapped_courier
        started = time.perf_counter()
        try:
            event, tensors = courier.collect(layer_idx)
        except BaseException as exc:
            # The courier is out of service: fall back to the direct
            # synchronous path for this and every later layer.
            logger.warning(
                "Layerwise offload: courier failed for layer %d (%s); mapped "
                "layers return to the synchronous copy.",
                layer_idx,
                exc,
            )
            self._mapped_courier = None
            self._courier_retired = True
            self._courier_inflight.discard(layer_idx)
            self.prefetch_layer(layer_idx, non_blocking=False)
            return
        # debug counter; a manager built without __init__ (tests) has none yet
        self._debug_collect_wait_s = getattr(self, "_debug_collect_wait_s", 0.0) + (
            time.perf_counter() - started
        )
        compute_stream = torch.get_device_module().current_stream()
        compute_stream.wait_event(event)
        with torch.inference_mode(False), torch.no_grad():
            for name, gpu_tensor in tensors.items():
                # wait_event orders the copy; record_stream keeps its storage
                # live until the consuming kernels finish.
                if gpu_tensor.device.type != "cpu":
                    gpu_tensor.record_stream(compute_stream)
                target = self.get_target_with_name(name)
                target.data = self._wrap_for_target(
                    target, self._in_use_dtype(gpu_tensor)
                )
        self._courier_inflight.discard(layer_idx)
        self._gpu_layers.add(layer_idx)

    @torch.compiler.disable
    def release_layer(self, layer_idx: int, force: bool = False) -> None:
        """
        lightweight release layer weights
        Basically set the reference count to the gpu weight tensor to zero. The weights on cpu is untouched

        Resident layers are kept across denoise steps
        """
        if not self.enabled or self.device is None:
            return
        # No host store to fall back to. `force` ends a stage-lifetime set;
        # it does not apply here.
        if layer_idx in self._permanent_set:
            return

        if not force and layer_idx in self._retained_set:
            return

        # clear prefetch event, since it's useless and needs to be reset
        self._prefetch_events.pop(layer_idx, None)

        if layer_idx not in self._gpu_layers:
            return

        with torch.inference_mode(False), torch.no_grad():
            for name, meta in self._weight_metadata.get(layer_idx, {}).items():
                target = self.get_target_with_name(name)
                # Wraparound prefetch will reload the layer when it is needed again
                target.data = self._get_shared_empty_tensor_for_target(
                    target, meta["dtype"]
                )

        self._gpu_layers.discard(layer_idx)
        if self._synchronous_mps:
            # mps dispatch is asynchronous, so a tensor rebinding alone leaves
            # prior layer allocations live until the command buffer drains
            torch.mps.synchronize()
            torch.mps.empty_cache()

    @torch.compiler.disable
    def release_after_use(self, *, keep_resident: bool = False) -> None:
        """This component's use has ended; release what that use was streaming.

        Distinct from `release_all`, which is the literal operation and stays
        that way for a full reset. A use ending asks a narrower question: the
        streamed window is certainly dead, but the resident set only is if
        nothing will want it before something else needs the room.

        The two were the same call, and that is why `resident_layers` does
        nothing for any component whose use is a single forward pass rather
        than a denoise loop -- the set is prefetched at the start of the use
        and dropped at the end of it, every request. `keep_resident` is how a
        caller that knows the memory picture says otherwise; it defaults to the
        long-standing behaviour, so nothing moves until someone asks.
        """
        self._release_layers(drop_resident=not keep_resident)

    @torch.compiler.disable
    def release_all(self) -> None:
        """Release every layer, resident ones included. A full reset."""
        self._release_layers(drop_resident=True)

    def _release_layers(self, *, drop_resident: bool) -> None:
        self._log_direct_read_summary()
        self._log_debug_timing()
        if self._mapped_populator is not None:
            self._mapped_populator.reset()
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # A layer still in flight holds device tensors inside the courier;
        # collecting binds and accounts for them so the release below sees them.
        for layer_idx in list(self._courier_inflight):
            self._collect_mapped_layer(layer_idx)

        for layer_idx in list(self._gpu_layers):
            # `force` is what overrides release_layer's own skip of the resident
            # set, so not forcing is all it takes to leave that set alone.
            self.release_layer(layer_idx, force=drop_resident)
        # The next use starts a new request; its first pass over the layers may
        # find their pages evicted and is the one worth faulting in
        # sequentially. Layers still on the device were never evicted.
        self._first_pass = drop_resident

    def rollback_materialization(self) -> None:
        """Restore streaming after a failed attempt to load every layer."""
        self.enabled = True
        try:
            # Don't bind mapped weights or retry a failed transfer while
            # recovering from an allocation failure.
            courier = self._mapped_courier
            for index in list(self._courier_inflight):
                self._courier_inflight.discard(index)
                if courier is not None and courier.pending(index):
                    try:
                        event, tensors = courier.collect(index)
                        event.synchronize()
                        del tensors
                    except Exception:
                        logger.warning(
                            "Discarding failed mapped transfer for layer %d", index
                        )
                        self._courier_retired = True
            # The last layer can have some tensors bound before it is counted
            # in _gpu_layers. Reset all host-backed bindings on this cold path.
            self._gpu_layers.update(self._weight_metadata)
            self.release_all()
            if courier is not None and getattr(self, "_courier_retired", False):
                self._reset_mapped_courier()
        finally:
            self.register_forward_hooks()

    @torch.compiler.disable
    def load_all_layers(self) -> None:
        """Load all layers from CPU to GPU."""
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        self._materializing_all = True
        try:
            for layer_idx in range(self.num_layers):
                if layer_idx not in self._gpu_layers:
                    # Anonymous host stores can fill the copy stream without a
                    # per-layer host wait. Checkpoint mappings still use the
                    # synchronous path: the mapped courier has a bounded slot
                    # ring intended to overlap one forward, not materialize a
                    # whole model at once.
                    self.prefetch_layer(
                        layer_idx,
                        non_blocking=not bool(self._mapped_cpu_weights.get(layer_idx)),
                    )
        finally:
            self._materializing_all = False
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

    def release_host_stores(self) -> None:
        """Drop rollback stores after a resident placement is validated.

        The real device tensors must already be materialized and the manager
        disabled. Repacking pinned stores as pageable here would copy the full
        checkpoint for data that will never be streamed again.
        """
        if self.enabled:
            raise RuntimeError("cannot release host stores while offload is enabled")
        if self._mapped_courier is not None:
            self._mapped_courier.close()
            self._mapped_courier = None
        if self._mapped_populator is not None:
            self._mapped_populator.close()
            self._mapped_populator = None
        if self._courier_inflight:
            raise RuntimeError(
                "cannot release host stores with mapped copies in flight"
            )

        self._consolidated_cpu_weights.clear()
        self._strided_cpu_weights.clear()
        self._mapped_cpu_weights.clear()
        self._mps_cpu_weights.clear()
        self._weight_metadata.clear()
        self._prefetch_events.clear()
        self._mapped_bytes = 0
        self._configured = False

    @torch.compiler.disable
    def sync_layer_to_cpu(self, layer_idx: int) -> None:
        """Sync a layer's weights from GPU back to CPU."""
        if not self.enabled or layer_idx not in self._gpu_layers:
            return
        if self._synchronous_mps:
            # inference does not mutate parameters; retain the original mapped
            # tensor instead of materializing a CPU copy after every layer
            return
        if layer_idx not in self._consolidated_cpu_weights:
            return

        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        # Collect current GPU weights and write back to CPU buffer
        for name, meta in self._weight_metadata.get(layer_idx, {}).items():
            if meta.get("mapped", False):
                # The store is the checkpoint file. Inference does not mutate
                # weights, so there is nothing to write back; writing would
                # copy-on-write the mapping into the anonymous memory this
                # exists to avoid.
                continue
            target = self.get_target_with_name(name)
            target_local = self._to_local_tensor(target)
            if meta.get("preserve_strides", False):
                self._strided_cpu_weights[layer_idx][name].copy_(target_local.cpu())
                continue

            gpu_weight = target_local.flatten().cpu()

            dtype = meta["dtype"]
            cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
            offset = meta["offset"]
            numel = meta["numel"]
            cpu_buffer[offset : offset + numel].copy_(gpu_weight)

    @torch.compiler.disable
    def sync_all_layers_to_cpu(self) -> None:
        """Sync all loaded layers' weights from GPU back to CPU."""
        if not self.enabled or self.device is None:
            return
        if self.copy_stream is not None:
            torch.get_device_module().current_stream().wait_stream(self.copy_stream)

        for layer_idx in list(self._gpu_layers):
            self.sync_layer_to_cpu(layer_idx)

    def _issue_host_copy(self, dest: torch.Tensor, src: torch.Tensor) -> None:
        """Blocking copy into the manager CPU dest."""
        src = src.detach()
        if src.device.type == "cuda" and not src.is_contiguous():
            src = src.contiguous()
        dest.copy_(src)

    @torch.compiler.disable
    def update_cpu_weights(
        self, weight_dict: Dict[str, torch.Tensor]
    ) -> Set[str] | None:
        """Update consolidated CPU buffers with new weights.

        When layerwise offload (--dit-layerwise-offload) is enabled, the
        offload manager replaces GPU parameters with small torch.empty((1,))
        placeholders while real weights live in consolidated pinned CPU
        buffers.

        The refit process writes new weights directly into the CPU buffers,
        bypassing the placeholders.  For any layer that happens to be resident
        on the GPU at update time, the live GPU tensor is also updated.

        Args:
            weight_dict: Mapping of parameter name to new weight tensor.

        Returns:
            Set of parameter names that were successfully updated.

        Raises:
            ValueError: If a weight's shape does not match the recorded
                metadata (i.e., the real shape, not the placeholder shape).
        """
        if not self.enabled:
            return None

        updated_names: Set[str] = set()
        if self._synchronous_mps:
            for name, loaded_weight in weight_dict.items():
                layer_idx = self._match_layer_idx(name)
                if layer_idx is None:
                    continue
                cpu_tensor = self._mps_cpu_weights.get(layer_idx, {}).get(name)
                if cpu_tensor is None:
                    continue
                if tuple(cpu_tensor.shape) != tuple(loaded_weight.shape):
                    raise ValueError(
                        f"Shape mismatch for {name}: "
                        f"expected={tuple(cpu_tensor.shape)}, "
                        f"loaded={tuple(loaded_weight.shape)}"
                    )
                replacement = loaded_weight.to(
                    device="cpu", dtype=cpu_tensor.dtype
                ).detach()
                self._mps_cpu_weights[layer_idx][name] = replacement
                if layer_idx in self._gpu_layers:
                    target = self.get_target_with_name(name)
                    target.data = self._wrap_for_target(
                        target,
                        replacement.to(device=target.device, dtype=target.dtype),
                    )
                updated_names.add(name)
            return updated_names

        for name, loaded_weight in weight_dict.items():
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None:
                continue
            meta_layer = self._weight_metadata.get(layer_idx)
            if meta_layer is None or name not in meta_layer:
                continue

            meta = meta_layer[name]
            local_loaded_weight = self._to_local_tensor(loaded_weight)
            if tuple(meta["shape"]) != tuple(local_loaded_weight.shape):
                raise ValueError(
                    f"Shape mismatch for {name}: "
                    f"expected={tuple(meta['shape'])}, "
                    f"loaded={tuple(local_loaded_weight.shape)}"
                )
            if local_loaded_weight.dtype != meta["dtype"]:
                raise ValueError(
                    f"Dtype mismatch for {name}: "
                    f"buffer={meta['dtype']}, incoming={local_loaded_weight.dtype}. "
                    "Casting would silently corrupt offloaded weights."
                )

            dtype = meta["dtype"]
            src = local_loaded_weight.detach()
            if src.dtype != dtype:
                src = src.to(dtype=dtype)
            if not src.is_contiguous():
                src = src.contiguous()
            if meta.get("mapped", False):
                # mmap is read-only; own a new CPU buffer and reuse it later.
                existing = self._mapped_cpu_weights[layer_idx].get(name)
                owned = (
                    existing is not None
                    and existing.device.type == "cpu"
                    and tuple(existing.shape) == tuple(meta["shape"])
                    and existing.dtype == dtype
                    and not self._mapped_regions.holds(existing)
                )
                if src.device.type == "cpu":
                    host_weight = existing if owned else src
                    if owned:
                        existing.copy_(src)
                elif owned:
                    host_weight = existing
                    self._issue_host_copy(host_weight, src)
                else:
                    host_weight = torch.empty(meta["shape"], dtype=dtype)
                    self._issue_host_copy(host_weight, src)
                self._mapped_cpu_weights[layer_idx][name] = host_weight
                self._mapped_store_dirty = True
                self._courier_inflight.discard(layer_idx)
                courier = self._mapped_courier
                if courier is not None:
                    with courier._ready:
                        courier._results.pop(layer_idx, None)
            elif meta.get("preserve_strides", False):
                self._issue_host_copy(self._strided_cpu_weights[layer_idx][name], src)
            else:
                offset = meta["offset"]
                numel = meta["numel"]
                cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
                self._issue_host_copy(
                    cpu_buffer[offset : offset + numel], src.flatten()
                )

            if layer_idx in self._gpu_layers:
                target = self.get_target_with_name(name)
                target_local = self._to_local_tensor(target)
                with torch.no_grad():
                    target_local.copy_(
                        src.to(device=target_local.device, dtype=target_local.dtype)
                    )

            updated_names.add(name)

        return updated_names

    @property
    def pin_budget(self) -> HostPinBudget:
        return self._pin_budget

    def offloaded_weight_bytes(self) -> int:
        """Physical bytes of this manager's weights, alignment padding included.

        The planner subtracts this from a storage-based component footprint and
        adds the device peak back, so it uses the unit of ``layer_weight_bytes``.
        """
        return sum(self.layer_weight_bytes().values())

    def layer_weight_bytes(self) -> dict[int, int]:
        """Physical bytes copied to the device for each managed layer."""
        totals = self.layer_host_store_bytes()
        for layer_idx, tensors in self._mapped_cpu_weights.items():
            totals[layer_idx] += sum(
                tensor.numel() * tensor.element_size() for tensor in tensors.values()
            )
        return totals

    def layer_host_store_bytes(self) -> dict[int, int]:
        """Physical anonymous host-store bytes booked for each managed layer."""
        totals = {layer_idx: 0 for layer_idx in self._weight_metadata}
        for layer_idx, buffers in self._consolidated_cpu_weights.items():
            totals[layer_idx] += sum(
                buffer.untyped_storage().nbytes() for buffer in buffers.values()
            )
        for layer_idx, tensors in self._strided_cpu_weights.items():
            totals[layer_idx] += sum(
                tensor.untyped_storage().nbytes() for tensor in tensors.values()
            )
        return totals

    def pinned_host_weight_bytes(self) -> int:
        layer_bytes = self.layer_host_store_bytes()
        return sum(
            layer_bytes.get(layer_idx, 0) for layer_idx in self.pinned_layer_indices()
        )

    def pinnable_layer_indices(self) -> tuple[int, ...]:
        """Layers whose anonymous host store can switch pinning in place."""
        if not self.pin_cpu_memory:
            return ()
        return tuple(
            layer_idx
            for layer_idx, placement in sorted(self._layer_hosting.items())
            if placement != "mapped"
        )

    def pinned_layer_indices(self) -> tuple[int, ...]:
        return tuple(
            layer_idx
            for layer_idx, placement in sorted(self._layer_hosting.items())
            if placement == "pinned"
        )

    def _repack_layer_host_store(self, layer_idx: int, *, pinned: bool) -> None:
        if self._mapped_cpu_weights.get(layer_idx):
            raise ValueError(
                f"layer {layer_idx} retains checkpoint mappings and cannot be repacked"
            )

        consolidated: Dict[torch.dtype, torch.Tensor] = {}
        for dtype, source in self._consolidated_cpu_weights.get(layer_idx, {}).items():
            target = (
                _pinned_empty(*source.shape, dtype=dtype)
                if pinned
                else torch.empty(source.shape, dtype=dtype, device="cpu")
            )
            target.copy_(source)
            consolidated[dtype] = target

        strided: Dict[str, torch.Tensor] = {}
        for name, source in self._strided_cpu_weights.get(layer_idx, {}).items():
            target = (
                _pinned_empty(source.shape, dtype=source.dtype, stride=source.stride())
                if pinned
                else torch.empty_strided(
                    size=source.shape,
                    stride=source.stride(),
                    dtype=source.dtype,
                    device="cpu",
                )
            )
            target.copy_(source)
            strided[name] = target

        self._consolidated_cpu_weights[layer_idx] = consolidated
        self._strided_cpu_weights[layer_idx] = strided

    def _set_layer_pinned(self, layer_idx: int, *, pinned: bool) -> None:
        current = self._layer_hosting[layer_idx]
        if (current == "pinned") == pinned:
            return
        layer_bytes = self.layer_host_store_bytes().get(layer_idx, 0)
        if pinned and not self._pin_budget.request(
            component_name=self._pin_component_name,
            weight_bytes=layer_bytes,
        ):
            raise MemoryError(
                f"host pin budget cannot pin {self._pin_component_name} "
                f"layer {layer_idx}"
            )
        # unpinned stores return their allowance through the storage finalizer
        # when the repack drops them; a new pin hands its lease to the new stores
        untracked_bytes = layer_bytes if pinned else 0
        try:
            self._repack_layer_host_store(layer_idx, pinned=pinned)
            if pinned:
                for stores in (
                    self._consolidated_cpu_weights.get(layer_idx, {}),
                    self._strided_cpu_weights.get(layer_idx, {}),
                ):
                    for tensor in stores.values():
                        storage = tensor.untyped_storage()
                        self._pin_budget.track_storage(storage)
                        untracked_bytes -= storage.nbytes()
        finally:
            self._pin_budget.release(untracked_bytes)
        self._layer_hosting[layer_idx] = "pinned" if pinned else "pageable"

    def _validated_pin_target(self, pinned_layers: Iterable[int]) -> set[int]:
        target = set()
        for idx in pinned_layers:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError("pinned layer indices must be integers")
            target.add(idx)
        pinnable = set(self.pinnable_layer_indices())
        if not target <= pinnable:
            raise ValueError(
                f"pinned layer selection contains non-pinnable layers: "
                f"{sorted(target - pinnable)}"
            )
        return target

    def set_pinned_layers(self, pinned_layers: Iterable[int]) -> tuple[int, ...]:
        """Reassign the manager's anonymous host stores between pin tiers.

        Mapped layers stay mapped: materializing them would consume host RAM
        outside the pin budget and can turn a bounded configuration into a host
        OOM. Unpins run before new pins, so one component can hand its
        allowance to another without a transient HostPin oversubscription.
        Returns the previously pinned layers.
        """
        with self._pin_budget.transaction():
            return self._apply_pin_target(self._validated_pin_target(pinned_layers))

    def _apply_pin_target(self, target: set[int]) -> tuple[int, ...]:
        previous = self.pinned_layer_indices()
        current = set(previous)
        changed_unpinned: list[int] = []
        changed_pinned: list[int] = []
        try:
            for layer_idx in sorted(current - target):
                self._set_layer_pinned(layer_idx, pinned=False)
                changed_unpinned.append(layer_idx)
            for layer_idx in sorted(target - current):
                self._set_layer_pinned(layer_idx, pinned=True)
                changed_pinned.append(layer_idx)
        except Exception:
            for layer_idx in reversed(changed_pinned):
                self._set_layer_pinned(layer_idx, pinned=False)
            for layer_idx in reversed(changed_unpinned):
                self._set_layer_pinned(layer_idx, pinned=True)
            raise
        return previous

    def _layer_bytes_by_residency(
        self, resident_layers: int | None, residency_policy: str | None
    ) -> tuple[list[int], list[int]]:
        count = self.resident_layers if resident_layers is None else resident_layers
        policy = self.residency_policy if residency_policy is None else residency_policy
        streamed = set(
            compute_streamed_layers(
                num_layers=self.num_layers, resident_layers=count, policy=policy
            )
        )
        layer_bytes = self.layer_weight_bytes()
        resident = [
            layer_bytes.get(index, 0)
            for index in range(self.num_layers)
            if index not in streamed
        ]
        return resident, [layer_bytes.get(index, 0) for index in streamed]

    def resident_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        """Managed bytes retained across denoise steps for a layer count."""
        resident, _ = self._layer_bytes_by_residency(resident_layers, residency_policy)
        return sum(resident)

    def peak_managed_device_weight_bytes(
        self,
        resident_layers: int | None = None,
        residency_policy: str | None = None,
    ) -> int:
        """Conservative managed-weight working set during this component's use.

        Resident layers coexist with the copy window. The layers in that window
        change throughout the forward, so the largest streamed layers serve as a
        placement-independent upper bound.
        """
        resident, streamed = self._layer_bytes_by_residency(
            resident_layers, residency_policy
        )
        # The pre-hook starts the next transfers before the post-hook frees
        # the current layer. Leading placement prefetches a whole second batch;
        # strided placement tops up only the next N streamed layers.
        policy = self.residency_policy if residency_policy is None else residency_policy
        window = (
            self.prefetch_size + 1
            if policy == RESIDENCY_POLICY_STRIDED
            else max(1, 2 * self.prefetch_size)
        )
        return sum(resident) + sum(sorted(streamed, reverse=True)[:window])

    @torch.compiler.disable
    def set_residency_layout(
        self, resident_layers: int, residency_policy: str
    ) -> tuple[int, str]:
        """Change the stage-scoped resident set between requests.

        CPU stores and hooks stay intact. The next component use loads the new
        resident set once and keeps it across denoise steps; request teardown
        still releases every layer, so other pipeline phases recover the VRAM.
        Returns the previous ``(resident_layers, residency_policy)``.
        """
        target = min(max(0, int(resident_layers)), self.num_layers)
        if residency_policy not in RESIDENCY_POLICIES:
            raise ValueError(
                f"unknown residency policy {residency_policy!r}; expected one of "
                f"{RESIDENCY_POLICIES}"
            )
        previous = (self.resident_layers, self.residency_policy)
        if (target, residency_policy) == previous:
            return previous
        self.release_all()
        self.resident_layers = target
        self.residency_policy = residency_policy
        self._streamed_order = compute_streamed_layers(
            num_layers=self.num_layers,
            resident_layers=target,
            policy=residency_policy,
        )
        self._resident_set = frozenset(range(self.num_layers)) - set(
            self._streamed_order
        )
        self._residency_active = False
        return previous

    def set_resident_layers(self, resident_layers: int) -> int:
        """Change only the stage-scoped resident-layer count."""
        previous, _ = self.set_residency_layout(resident_layers, self.residency_policy)
        return previous

    def has_cpu_weight(self, name: str) -> bool:
        """True if ``name`` is stored in this manager's CPU buffers."""
        if not self.enabled:
            return False
        if self._synchronous_mps:
            layer_idx = self._match_layer_idx(name)
            if layer_idx is None:
                return False
            return name in self._mps_cpu_weights.get(layer_idx, {})
        layer_idx = self._match_layer_idx(name)
        if layer_idx is None:
            return False
        meta_layer = self._weight_metadata.get(layer_idx)
        return bool(meta_layer and name in meta_layer)

    def iter_cpu_weights(self):
        """Yield (name, tensor) pairs from consolidated CPU buffers.

        This reconstructs the original weight tensors (with correct shapes)
        from the flat CPU buffers using stored metadata.  Unlike
        model.named_parameters(), which returns (1,) placeholders
        when offload is enabled, this method returns the real weights and
        can be used for checksum computation.
        """
        if self._synchronous_mps:
            for layer_idx in sorted(self._mps_cpu_weights):
                yield from self._mps_cpu_weights[layer_idx].items()
            return

        for layer_idx in sorted(self._weight_metadata):
            for name, meta in self._weight_metadata[layer_idx].items():
                if meta.get("mapped", False):
                    yield name, self._mapped_cpu_weights[layer_idx][name]
                    continue

                if meta.get("preserve_strides", False):
                    # Some quantized weights rely on a non-contiguous layout.
                    # Yield the strided tensor directly instead of rebuilding it
                    # from the flat buffer, which would silently lose the
                    # original stride information.
                    yield name, self._strided_cpu_weights[layer_idx][name]
                    continue

                dtype = meta["dtype"]
                offset = meta["offset"]
                numel = meta["numel"]
                shape = meta["shape"]
                cpu_buffer = self._consolidated_cpu_weights[layer_idx][dtype]
                yield name, cpu_buffer[offset : offset + numel].reshape(shape)

    def prepare_layer_for_forward(self, layer_idx: int) -> None:
        """Materialize one managed layer and schedule its successors.

        Forward hooks normally own this lifecycle. Model-specific forwards that
        intentionally call a block's internals instead of ``block(...)`` must
        invoke this method explicitly, because PyTorch cannot run that block's
        hooks when its ``__call__`` is bypassed.
        """
        if layer_idx == 0:
            self._activate_residency()
            self.prepare_for_next_req(non_blocking=False)
        elif (
            self._last_forwarded_layer is not None
            and layer_idx > self._last_forwarded_layer + 1
        ):
            self._release_skip_gap(
                last_ran=self._last_forwarded_layer, next_ran=layer_idx
            )
        if layer_idx not in self._gpu_layers:
            # LTX audio VAE traverses decoder.up in reverse order.
            self.prefetch_layer(layer_idx, non_blocking=False)
        if self.copy_stream is not None:
            compute_stream = torch.get_device_module().current_stream()
            if self._graph_capture_keepalive is not None:
                # join the capture stream in this segment, not across graph breaks
                compute_stream.wait_stream(self.copy_stream)
            elif layer_idx in self._prefetch_events:
                compute_stream.wait_event(self._prefetch_events[layer_idx])

        if self.residency_policy == RESIDENCY_POLICY_STRIDED:
            # Top up the stream at every layer rather than in bursts of
            # prefetch_size. Under `strided` the next streamed layer can be
            # several layers away, so index-based bursts would issue it late.
            for layer_to_prefetch in self._next_streamed(
                after=layer_idx, count=self.prefetch_size
            ):
                self.prefetch_layer(layer_to_prefetch, non_blocking=True)
        elif self.prefetch_size and layer_idx % self.prefetch_size == 0:
            for index in range(
                layer_idx + self.prefetch_size,
                layer_idx + 2 * self.prefetch_size,
            ):
                self.prefetch_layer(index % self.num_layers, non_blocking=True)

        successor = getattr(self.model, "layerwise_prefetch_successor", None)
        if successor is not None:
            successor(self, layer_idx)

    def finish_layer_forward(self, layer_idx: int) -> None:
        """Release a streamed layer after its forward completes."""
        self._last_forwarded_layer = layer_idx
        self.release_layer(layer_idx)

    def register_forward_hooks(self) -> None:
        if not self.enabled:
            return

        layers = dict(self.model.named_modules())[self.layers_attr_str]

        def make_pre_hook(layer_idx):
            def hook(module, input):
                self.prepare_layer_for_forward(layer_idx)

            return hook

        def make_post_hook(layer_idx):
            def hook(module, input, output):
                self.finish_layer_forward(layer_idx)

            return hook

        # register prefetch & release hooks for each layer
        self._forward_hooks.clear()
        for i, layer in enumerate(layers):
            pre_hook_handle = layer.register_forward_pre_hook(make_pre_hook(i))
            post_hook_handle = layer.register_forward_hook(make_post_hook(i))
            self._forward_hooks.extend([pre_hook_handle, post_hook_handle])

    def remove_forward_hooks(self) -> None:
        """Remove all registered forward hooks."""
        for hook_handle in self._forward_hooks:
            hook_handle.remove()
        self._forward_hooks.clear()


class LayerwiseOffloadableModuleMixin:
    """A mixin that registers forward hooks to enable layerwise offload."""

    # whether the current module is selected by the `dit` group
    layerwise_offload_dit_group_enabled: bool = True
    # H3 has a large packed-sequence working set on MPS, so its non-block
    # weights are materialized only for the subphase that consumes them
    mps_stream_non_layer_weights: bool = False

    # The list of names of this module's layer/block ModuleList or Sequential attributes.
    layer_names: List[str] = []

    # Dotted paths to gather-only vocab tables that may stay in host memory
    # under layerwise offload. See _host_resident_tables for what qualifies.
    host_resident_table_names: List[str] = []
    layerwise_offload_managers: list[LayerwiseOffloadManager] = []

    # Whether to park non-layer parameters on the host between uses. Costs a
    # transfer per request and is worth it only when device memory is the
    # binding constraint, so it follows --performance-mode memory.
    park_non_layer_weights_between_uses: bool = False
    # Pin those host copies. Default off: page-locked RAM cannot be reclaimed
    # (H3 12GB decode is tight). Models that restore on the request tail opt in.
    pin_parked_non_layer_weights: bool = False

    def _managed_layer_parameter_names(self) -> set:
        """Managed parameter names, including ``*.base_layer.weight`` aliases."""
        names: set[str] = set()
        for manager in self.layerwise_offload_managers:
            # Permanent layers have no host storage metadata, but still belong
            # to the manager and must remain on the device between uses.
            for name in manager._permanent_parameter_names:
                names.update(offload_param_name_aliases(name))
            for layer_names in manager._weight_metadata.values():
                for name in layer_names:
                    names.update(offload_param_name_aliases(name))
        return names

    def park_non_layer_weights(self, *, force: bool = False) -> None:
        """Move the parameters no manager streams back to the host.

        A layerwise component holds its non-layer parameters on the device for
        the whole request. That is right while it is the component being used
        and pure cost afterwards. Measured on H3 at 864x480 / 124 frames: the
        DiT keeps 2.09 GB and the text encoder 1.40 GB through a VAE decode
        that touches neither, and the decode is exactly where the budget runs
        out -- with the VAE's blocks held resident it needs 11.86 GiB against a
        12 GiB card, and fails for want of 20 MiB.

        Buffers are left where they are. Layerwise offload keeps them resident
        on purpose, because a shared buffer such as a RoPE cache is referenced
        by many layers.

        ``force=True`` parks even when headroom looks large (e.g. after release_all).
        """
        if not force and not self.park_non_layer_weights_between_uses:
            return
        if current_platform.is_mps():
            # MPS parks its own non-layer weights, scoped to subphases
            return
        managed = self._managed_layer_parameter_names()
        resident = [
            (name, parameter)
            for name, parameter in self.named_parameters()
            if name not in managed and parameter.device.type != "cpu"
        ]
        holds = sum(p.numel() * p.element_size() for _, p in resident)
        if not force and holds <= self._device_headroom_bytes() * PARK_SIGNIFICANCE:
            # There is room. Give back any host copies rather than hold them.
            # Restore any parameters still bound to placeholders first so we
            # do not leave weights as (1,) tensors after clearing the copies.
            self.restore_non_layer_weights()
            self._parked_non_layer_weights.clear()
            return

        parked = self._parked_non_layer_weights
        with torch.inference_mode(False), torch.no_grad():
            for name, parameter in resident:
                if name not in parked:
                    parked[name] = self._host_park_copy(parameter)
                parameter.data = self._park_placeholder(parameter)

    def _should_pin_parked_weights(self) -> bool:
        if (
            not self.pin_parked_non_layer_weights
            or current_platform.is_mps()
            or not torch.cuda.is_available()
        ):
            return False
        return any(
            manager.pin_cpu_memory for manager in self.layerwise_offload_managers
        )

    def _host_park_copy(self, parameter: torch.Tensor) -> torch.Tensor:
        host = parameter.detach().to("cpu", copy=True)
        if not self._should_pin_parked_weights():
            return host
        if host.is_pinned:
            return host
        try:
            return host.pin_memory()
        except RuntimeError as exc:
            logger.warning(
                "Could not pin parked non-layer weights (%s); restore stays synchronous",
                exc,
            )
            return host

    def _device_headroom_bytes(self) -> int:
        """What an allocation could get without the allocator growing its pool.

        `get_available_gpu_memory` reports driver-level free memory, which
        excludes blocks the caching allocator has already reserved and not
        handed out. On a warm process that undercounts the real headroom badly,
        so the allocator's own unused reserve is added back.
        """
        free = int(
            current_platform.get_available_gpu_memory(empty_cache=False) * (1 << 30)
        )
        device_module = torch.get_device_module()
        unused_reserve = (
            device_module.memory_reserved() - device_module.memory_allocated()
        )
        return free + max(0, unused_reserve)

    def _park_placeholder(self, parameter: torch.Tensor) -> torch.Tensor:
        """One shared stand-in per (device, dtype), not one per parked weight."""
        key = (parameter.device, parameter.dtype)
        placeholder = self._park_placeholders.get(key)
        if placeholder is None:
            placeholder = torch.empty(
                (1,), dtype=parameter.dtype, device=parameter.device
            )
            self._park_placeholders[key] = placeholder
        return placeholder

    def restore_non_layer_weights(self) -> None:
        """Bring parked parameters back before this component is used again."""
        parked = self._parked_non_layer_weights
        if not parked:
            return
        device = current_platform.get_local_torch_device()
        parameters = dict(self.named_parameters())
        if all(
            (parameter := parameters.get(name)) is not None
            and parameter.device == device
            and parameter.shape == host_tensor.shape
            for name, host_tensor in parked.items()
        ):
            return
        issued_async = False
        with torch.inference_mode(False), torch.no_grad():
            for name, host_tensor in parked.items():
                parameter = parameters.get(name)
                if parameter is None:
                    continue
                # Pinned host copies DMA directly. Pageable copies still stage
                # through the driver's bounce buffer and stay synchronous.
                if host_tensor.is_pinned:
                    parameter.data = host_tensor.to(device, non_blocking=True)
                    issued_async = True
                else:
                    parameter.data = host_tensor.to(device)
        if issued_async and torch.cuda.is_available():
            torch.cuda.current_stream(device).synchronize()

    def _capture_mps_cpu_non_layer_weights(self) -> None:
        managed_names = {
            name
            for manager in self.layerwise_offload_managers
            for weights in manager._mps_cpu_weights.values()
            for name in weights
        }
        self._mps_cpu_non_layer_parameters = {
            name: parameter.detach()
            for name, parameter in self.named_parameters()
            if name not in managed_names
        }
        self._mps_cpu_buffers = {
            name: buffer.detach() for name, buffer in self.named_buffers()
        }
        if not self.mps_stream_non_layer_weights:
            return

        parameters = dict(self.named_parameters())
        for name, tensor in self._mps_cpu_non_layer_parameters.items():
            parameters[name].data = torch.empty(
                (1,),
                dtype=tensor.dtype,
                device=current_platform.get_local_torch_device(),
            )
        buffers = dict(self.named_buffers())
        for name, tensor in self._mps_cpu_buffers.items():
            buffers[name].data = torch.empty(
                (1,),
                dtype=tensor.dtype,
                device=current_platform.get_local_torch_device(),
            )

    @staticmethod
    def _matches_mps_weight_prefix(name: str, prefixes: tuple[str, ...]) -> bool:
        return any(
            name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes
        )

    def materialize_mps_non_layer_weights(self, *prefixes: str) -> None:
        if not current_platform.is_mps() or not self.mps_stream_non_layer_weights:
            return
        selected_prefixes = tuple(prefixes)
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    parameters[name].data = tensor.to(
                        current_platform.get_local_torch_device()
                    )
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    buffers[name].data = tensor.to(
                        current_platform.get_local_torch_device()
                    )

    def release_mps_non_layer_weights(self, *prefixes: str) -> None:
        if not current_platform.is_mps() or not self.mps_stream_non_layer_weights:
            return
        selected_prefixes = tuple(prefixes)
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    parameters[name].data = torch.empty(
                        (1,),
                        dtype=tensor.dtype,
                        device=current_platform.get_local_torch_device(),
                    )
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                if self._matches_mps_weight_prefix(name, selected_prefixes):
                    buffers[name].data = torch.empty(
                        (1,),
                        dtype=tensor.dtype,
                        device=current_platform.get_local_torch_device(),
                    )
        torch.mps.synchronize()
        torch.mps.empty_cache()

    def restore_mps_cpu_non_layer_weights(self) -> None:
        if not current_platform.is_mps():
            return
        with torch.inference_mode(False), torch.no_grad():
            parameters = dict(self.named_parameters())
            for name, tensor in self._mps_cpu_non_layer_parameters.items():
                parameters[name].data = tensor
            buffers = dict(self.named_buffers())
            for name, tensor in self._mps_cpu_buffers.items():
                buffers[name].data = tensor

    @property
    def _parked_non_layer_weights(self) -> dict:
        store = self.__dict__.get("_parked_non_layer_weight_store")
        if store is None:
            store = {}
            self.__dict__["_parked_non_layer_weight_store"] = store
        return store

    @property
    def _park_placeholders(self) -> dict:
        store = self.__dict__.get("_park_placeholder_store")
        if store is None:
            store = {}
            self.__dict__["_park_placeholder_store"] = store
        return store

    def configure_layerwise_offload(
        self,
        server_args: ServerArgs,
        *,
        pin_budget: HostPinBudget | None = None,
        component_name: str | None = None,
        pin_during_initialization: bool = True,
    ):
        self.park_non_layer_weights_between_uses = (
            server_args.performance_mode == "memory"
        )
        self.layerwise_offload_managers = []
        named_modules = dict(self.named_modules())
        layer_specs = []
        # `--dit-*` is the group default these fall back to, not a scope.
        prefetch_value, resident_value, residency_policy, residency_lifetime = (
            server_args.layerwise_tuning_for(
                component_name,
                dit_group=self.layerwise_offload_dit_group_enabled,
            )
        )
        for layer_name in self.layer_names:
            module_list = named_modules.get(layer_name)
            if not isinstance(module_list, (torch.nn.ModuleList, torch.nn.Sequential)):
                continue
            if len(module_list) == 0:
                continue

            num_layers = len(module_list)
            if current_platform.is_mps() and prefetch_value == 0.0:
                prefetch_size = 0
            elif prefetch_value < 1.0:
                prefetch_size = 1 + int(round(prefetch_value * (num_layers - 1)))
            else:
                prefetch_size = int(prefetch_value)

            if resident_value <= 0:
                resident_layers = 0
            elif resident_value < 1.0:
                resident_layers = max(1, int(round(resident_value * num_layers)))
            else:
                resident_layers = min(num_layers, int(resident_value))

            layer_specs.append((layer_name, num_layers, prefetch_size, resident_layers))

        if not layer_specs:
            logger.debug(
                "No layerwise-offloadable ModuleList found for %s. Candidates: %s",
                self.__class__.__name__,
                self.layer_names,
            )
            return

        component_label = (
            f"{component_name} ({self.__class__.__name__})"
            if component_name is not None
            else self.__class__.__name__
        )
        logger.info(
            "Configuring layerwise offload for %s: %s",
            component_label,
            ", ".join(
                f"{layer_name} ({num_layers} layers)"
                for layer_name, num_layers, _, _ in layer_specs
            ),
        )
        started_at = perf_counter()

        for layer_name, num_layers, prefetch_size, resident_layers in layer_specs:
            # Pinning these weights is what lets the copy stream run ahead of
            # compute, but pinned pages are the ones the kernel cannot reclaim,
            # so they are handed out only while the budget lasts. The budget goes
            # to the manager rather than being spent here, because it is asked
            # per layer: a component too large to pin whole can still pin part of
            # itself. See _plan_layer_hosting.
            pin_component_name = f"{component_name or type(self).__name__}.{layer_name}"

            manager = LayerwiseOffloadManager(
                model=self,
                layers_attr_str=layer_name,
                num_layers=num_layers,
                enabled=True,
                pin_cpu_memory=server_args.pin_cpu_memory,
                pin_budget=pin_budget,
                pin_component_name=pin_component_name,
                pin_during_initialization=pin_during_initialization,
                prefetch_size=prefetch_size,
                resident_layers=resident_layers,
                initialize=False,
                residency_policy=residency_policy,
                residency_lifetime=residency_lifetime,
            )
            self.layerwise_offload_managers.append(manager)

        if current_platform.is_mps():
            for manager in self.layerwise_offload_managers:
                manager.initialize()
            self._capture_mps_cpu_non_layer_weights()
        else:
            enabled_managers = [
                manager
                for manager in self.layerwise_offload_managers
                if manager.enabled
            ]
            initialization_order = sorted(
                enabled_managers,
                key=lambda manager: manager._managed_parameter_bytes(),
                reverse=True,
            )
            # release the largest managed groups first when checkpoint loading
            # already placed weights on the accelerator; keep the stored manager
            # order unchanged for prefetch and forward lifecycle semantics
            for manager in initialization_order:
                manager._initialize_layer_weights()

            # Every managed layer group must be replaced before moving the
            # remaining parameters, otherwise an earlier manager transiently
            # moves later groups to the device.
            if enabled_managers and not any(
                manager._has_dtensor_weights for manager in enabled_managers
            ):
                device = enabled_managers[0].device
                host_resident = detach_host_resident_tables(self)
                self.to(device)
                restore_host_resident_tables(host_resident, device)

            for manager in enabled_managers:
                manager._finalize_initialization()

        managers = self.layerwise_offload_managers
        prefetch_sizes = ", ".join(
            str(value)
            for value in sorted({manager.prefetch_size for manager in managers})
        )
        policies = ", ".join(sorted({manager.residency_policy for manager in managers}))
        lifetimes = ", ".join(
            sorted({manager.residency_lifetime for manager in managers})
        )
        total_layers = sum(manager.num_layers for manager in managers)
        resident_layers = sum(manager.resident_layers for manager in managers)
        if envs.SGLANG_DIFFUSION_DEBUG_HOST_MEMORY:
            from sglang.multimodal_gen.runtime.managers.memory_managers.host_memory_breakdown import (
                log_anon_vmas,
            )

            log_anon_vmas(f"layerwise offload ready for {component_name}")
        logger.info(
            "Layerwise offload ready for %s in %.2fs: groups=%d, layers=%d, "
            "prefetch/group=%s, resident=%d/%d (%s), policy=%s",
            component_label,
            perf_counter() - started_at,
            len(managers),
            total_layers,
            prefetch_sizes,
            resident_layers,
            total_layers,
            lifetimes,
            policies,
        )

    def should_prefetch_layerwise_manager(
        self, manager: LayerwiseOffloadManager
    ) -> bool:
        """Whether ``prepare_for_next_req`` should stream this manager's head."""
        return manager.enabled

    def prepare_for_next_req(self):
        if self.layerwise_offload_managers is None:
            return
        for manager in self.layerwise_offload_managers:
            if not self.should_prefetch_layerwise_manager(manager):
                continue
            manager.prepare_for_next_req(non_blocking=True)

    def set_layerwise_resident_layers(self, resident_layers: int) -> tuple[int, ...]:
        """Apply one CLI-compatible resident-layer value to every layer group."""
        targets = tuple(
            min(max(0, int(resident_layers)), manager.num_layers)
            for manager in self.layerwise_offload_managers
        )
        return self.set_layerwise_resident_layer_counts(targets)

    def set_layerwise_resident_layer_counts(
        self, resident_layers: Sequence[int]
    ) -> tuple[int, ...]:
        """Apply an exact resident-layer count to every managed layer group."""
        previous, _ = self.set_layerwise_residency_layout(
            resident_layers,
            self.layerwise_residency_policies(),
        )
        return previous

    def layerwise_residency_policies(self) -> tuple[str, ...]:
        return tuple(
            manager.residency_policy for manager in self.layerwise_offload_managers
        )

    def set_layerwise_residency_layout(
        self,
        resident_layers: Sequence[int],
        residency_policies: Sequence[str],
    ) -> tuple[tuple[int, ...], tuple[str, ...]]:
        """Apply exact resident counts and policies to every managed group.

        All-or-nothing: a failure restores the groups already changed. Returns
        the previous ``(resident_layers, residency_policies)``.
        """
        if len(resident_layers) != len(self.layerwise_offload_managers):
            raise ValueError("layerwise resident-layer group count changed")
        if len(residency_policies) != len(self.layerwise_offload_managers):
            raise ValueError("layerwise residency-policy group count changed")
        previous = tuple(
            (manager.resident_layers, manager.residency_policy)
            for manager in self.layerwise_offload_managers
        )
        updated: list[LayerwiseOffloadManager] = []
        try:
            for manager, count, policy in zip(
                self.layerwise_offload_managers,
                resident_layers,
                residency_policies,
            ):
                manager.set_residency_layout(count, policy)
                updated.append(manager)
        except Exception:
            for manager, (count, policy) in zip(updated, previous):
                manager.set_residency_layout(count, policy)
            raise
        return (
            tuple(count for count, _ in previous),
            tuple(policy for _, policy in previous),
        )

    def restore_layerwise_residency_layout(
        self,
        resident_layers: Sequence[int],
        residency_policies: Sequence[str],
    ) -> None:
        self.set_layerwise_residency_layout(resident_layers, residency_policies)

    def layerwise_pinned_layers(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            manager.pinned_layer_indices()
            for manager in self.layerwise_offload_managers
        )

    def _validated_pin_targets(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> tuple[set[int], ...]:
        managers = self.layerwise_offload_managers
        if len(pinned_layers) != len(managers):
            raise ValueError("layerwise host-placement group count changed")
        return tuple(
            manager._validated_pin_target(target)
            for manager, target in zip(managers, pinned_layers)
        )

    def release_layerwise_pins_outside(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> None:
        """Release pins outside the target without acquiring new ones."""
        self._switch_layerwise_pins(pinned_layers, release_only=True)

    def _apply_layerwise_pinned_layers(
        self, targets: tuple[set[int], ...], *, release_only: bool = False
    ) -> None:
        # Release across all groups before acquiring pins on the shared budget.
        for manager, target in zip(self.layerwise_offload_managers, targets):
            manager._apply_pin_target(set(manager.pinned_layer_indices()) & target)
        if not release_only:
            for manager, target in zip(self.layerwise_offload_managers, targets):
                manager._apply_pin_target(target)

    def set_layerwise_pinned_layers(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> tuple[tuple[int, ...], ...]:
        """Switch all groups together and return the previous pins."""
        return self._switch_layerwise_pins(pinned_layers, release_only=False)

    def _switch_layerwise_pins(
        self, pinned_layers: Sequence[Sequence[int]], *, release_only: bool
    ) -> tuple[tuple[int, ...], ...]:
        budgets = {manager.pin_budget for manager in self.layerwise_offload_managers}
        with ExitStack() as stack:
            # Groups may share budgets. Acquire each once in a stable order.
            for budget in sorted(budgets, key=id):
                stack.enter_context(budget.transaction())
            targets = self._validated_pin_targets(pinned_layers)
            previous = self.layerwise_pinned_layers()
            try:
                self._apply_layerwise_pinned_layers(targets, release_only=release_only)
            except Exception:
                self._apply_layerwise_pinned_layers(tuple(map(set, previous)))
                raise
            return previous

    def restore_layerwise_pinned_layers(
        self, pinned_layers: Sequence[Sequence[int]]
    ) -> None:
        self.set_layerwise_pinned_layers(pinned_layers)

    def layerwise_pinned_host_bytes(self) -> int:
        return sum(
            manager.pinned_host_weight_bytes()
            for manager in self.layerwise_offload_managers
            if manager.enabled
        )

    def restore_layerwise_resident_layers(self, resident_layers: Sequence[int]) -> None:
        """Restore exact per-group counts captured before an automatic change."""
        if len(resident_layers) != len(self.layerwise_offload_managers):
            raise ValueError("layerwise resident-layer group count changed")
        self.set_layerwise_resident_layer_counts(resident_layers)

    def prefetch_layerwise_attr(
        self, layers_attr: str, layer_idx: int, *, non_blocking: bool = True
    ) -> None:
        """Prefetch one layer of the named manager, if that stack is active."""
        managers = self.layerwise_offload_managers
        if not managers:
            return
        for manager in managers:
            if not manager.enabled or manager.layers_attr_str != layers_attr:
                continue
            if not self.should_prefetch_layerwise_manager(manager):
                return
            manager.prefetch_layer(layer_idx, non_blocking=non_blocking)
            return

    def disable_offload(self) -> None:
        """Disable layerwise offload: load all layers to GPU and remove hooks.

        Also flips `manager.enabled` off so every layerwise path —
        is_layerwise_offloaded_module(), release_all(), prepare_for_next_req()
        — short-circuits until enable_offload() re-arms it. Without this, a
        residency strategy built while the module was offloaded (e.g. the
        temporary offload_during_compile window) keeps calling release_all()
        on use-site switches after the hooks are gone, replacing restored
        weights with (1,) placeholders that nothing swaps back in.
        """
        if self.layerwise_offload_managers is None:
            return
        touched: list[LayerwiseOffloadManager] = []
        try:
            for manager in self.layerwise_offload_managers:
                if not manager.enabled:
                    continue
                manager.remove_forward_hooks()
                touched.append(manager)
                # whoever disables offload edits the weights the host stores hold
                manager.set_use_dtype(None)
                manager.load_all_layers()
                manager.enabled = False
        except Exception:
            for manager in reversed(touched):
                try:
                    manager.rollback_materialization()
                except Exception:
                    logger.exception("Failed to restore layerwise offload")
            raise

    def enable_offload(self) -> None:
        """Re-enable layerwise offload: sync weights to CPU, release layers, and restore hooks."""
        if self.layerwise_offload_managers is None:
            return
        for manager in self.layerwise_offload_managers:
            if manager.enabled:
                # already armed; re-registering would double the forward hooks
                continue
            if manager._configured:
                manager.enabled = True
                manager.sync_all_layers_to_cpu()
                manager.release_all()
                manager.register_forward_hooks()

    def remove_layerwise_offload(self, *, to_cpu: bool = False) -> None:
        """Restore an ordinary component-managed module.

        HostPin allowances are returned first. Resident targets materialize
        every real layer on the device. Component-offload targets instead bind
        the manager's existing host tensors directly, avoiding a transient full
        device copy that can OOM while undoing a lazily configured placement.
        """
        managers = list(self.layerwise_offload_managers or ())
        if not managers:
            return
        for manager in managers:
            manager.set_pinned_layers(())
        if to_cpu:
            parameters = dict(self.named_parameters())
            with torch.inference_mode(False), torch.no_grad():
                for manager in managers:
                    if manager.enabled:
                        # Inference weights are immutable, but preserve any
                        # materialized update before releasing device tensors.
                        manager.sync_all_layers_to_cpu()
                        manager.release_all()
                        manager.remove_forward_hooks()
                        manager.enabled = False
                    for name, host_tensor in manager.iter_cpu_weights():
                        parameter = parameters.get(name)
                        if parameter is None:
                            raise RuntimeError(
                                f"layerwise parameter {name!r} disappeared"
                            )
                        local_tensor = host_tensor.detach()
                        parameter.data = (
                            manager._wrap_for_target(parameter, local_tensor)
                            if isinstance(parameter, DTensor)
                            else local_tensor
                        )
                for name, host_tensor in self._parked_non_layer_weights.items():
                    parameter = parameters.get(name)
                    if parameter is not None:
                        parameter.data = host_tensor
            if current_platform.is_mps():
                self.restore_mps_cpu_non_layer_weights()
            self.to("cpu")
        else:
            self.restore_non_layer_weights()
            self.disable_offload()
        self.layerwise_offload_managers = []
        self._parked_non_layer_weights.clear()
        self._park_placeholders.clear()

    def finalize_resident_layerwise_placement(self) -> None:
        """Discard offload stores once a resident placement has passed validation."""
        managers = list(self.layerwise_offload_managers or ())
        if not managers:
            return
        if any(manager.enabled for manager in managers):
            raise RuntimeError(
                "cannot finalize a resident placement while offload is enabled"
            )
        released_pinned_bytes = sum(
            manager.pinned_host_weight_bytes() for manager in managers
        )
        for manager in managers:
            manager.release_host_stores()
        self.layerwise_offload_managers = []
        self._parked_non_layer_weights.clear()
        self._park_placeholders.clear()
        # Emptying the host cache also drops the pinned blocks component-offload
        # modules recycle for their per-request D2H copies (re-pinning 14 GiB
        # costs ~5 s), so only a sizeable release is worth that.
        if released_pinned_bytes >= HOST_PIN_RELEASE_MIN_BYTES:
            release_unused_pinned_memory()


class LayerwiseUsageTracker:
    """Temporary per-layer call counters for one calibration request.

    Managers cannot provide this information when layerwise offload has not
    been configured yet or was disabled by a resident placement. Observe the
    declared layer groups directly and remove every hook before returning, so
    ordinary serving requests pay no counter or hook-dispatch cost.

    One module-global hook dispatches by layer identity instead of a hook per
    layer: models choose fast paths that require hook-free blocks, and a
    calibration warmup must run, and so compile and verify, the path serving
    takes.
    """

    def __init__(
        self,
        modules: Mapping[str, object],
        *,
        stage_name_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._handles: list[Any] = []
        self._recorders: dict[int, Callable[..., None]] = {}
        self._counts: dict[str, dict[str, list[int]]] = {}
        self._counts_by_stage: dict[str, dict[str, dict[str, list[int]]]] = {}
        self._stage_name_provider = stage_name_provider
        for component_name, module in modules.items():
            if not isinstance(module, LayerwiseOffloadableModuleMixin):
                continue
            named_modules = dict(module.named_modules())
            component_counts: dict[str, list[int]] = {}
            for layer_name in module.layer_names:
                layers = named_modules.get(layer_name)
                if not isinstance(layers, (torch.nn.ModuleList, torch.nn.Sequential)):
                    continue
                counts = [0] * len(layers)
                if not counts:
                    continue
                component_counts[layer_name] = counts
                for layer_index, layer in enumerate(layers):

                    def record_use(
                        _module,
                        _inputs,
                        *,
                        target_counts=counts,
                        target_index=layer_index,
                        target_component_name=component_name,
                        target_layer_name=layer_name,
                        target_layer_count=len(layers),
                    ) -> None:
                        target_counts[target_index] += 1
                        if self._stage_name_provider is None:
                            return
                        stage_name = self._stage_name_provider()
                        if stage_name is None:
                            return
                        stage_counts = self._counts_by_stage.setdefault(stage_name, {})
                        component_stage_counts = stage_counts.setdefault(
                            target_component_name, {}
                        )
                        layer_stage_counts = component_stage_counts.setdefault(
                            target_layer_name, [0] * target_layer_count
                        )
                        layer_stage_counts[target_index] += 1

                    self._recorders[id(layer)] = record_use
            if component_counts:
                self._counts[component_name] = component_counts
        if self._recorders:
            recorders = self._recorders

            def dispatch(module, inputs) -> None:
                record_use = recorders.get(id(module))
                if record_use is not None:
                    record_use(module, inputs)

            self._handles.append(
                torch.nn.modules.module.register_module_forward_pre_hook(dispatch)
            )

    def finish(self) -> dict[str, dict[str, tuple[int, ...]]]:
        counts, _ = self.finish_with_stages()
        return counts

    def finish_with_stages(
        self,
    ) -> tuple[
        dict[str, dict[str, tuple[int, ...]]],
        dict[str, dict[str, dict[str, tuple[int, ...]]]],
    ]:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._recorders.clear()
        counts = {
            component_name: {
                layer_name: tuple(counts)
                for layer_name, counts in component_counts.items()
            }
            for component_name, component_counts in self._counts.items()
        }
        counts_by_stage = {
            stage_name: {
                component_name: {
                    layer_name: tuple(counts)
                    for layer_name, counts in component_counts.items()
                }
                for component_name, component_counts in stage_counts.items()
            }
            for stage_name, stage_counts in self._counts_by_stage.items()
        }
        return counts, counts_by_stage


@contextmanager
def capture_layerwise_offload(model: torch.nn.Module, stream):
    """Capture pinned weight copies and retain their graph-owned lifetimes."""
    if not isinstance(model, torch.nn.Module):
        yield []
        return
    managers = list(
        dict.fromkeys(
            manager
            for module in model.modules()
            for manager in getattr(module, "layerwise_offload_managers", ()) or ()
            if manager.enabled
        )
    )
    keepalive = []
    if not managers:
        yield keepalive
        return
    for manager in managers:
        stores = (
            manager._consolidated_cpu_weights,
            manager._strided_cpu_weights,
            manager._mapped_cpu_weights,
        )
        sources = [
            tensor
            for store in stores
            for layer in store.values()
            for tensor in layer.values()
        ]
        if manager.device.type != "cuda" or any(
            tensor.numel() and not tensor.is_pinned() for tensor in sources
        ):
            raise ValueError(
                "Layerwise graph capture requires pinned CUDA weight sources"
            )
        keepalive.extend(sources)

    previous = []
    try:
        for manager in managers:
            # Include the first layer's copy in every replay; a prefetch from
            # the eager warmup must not become an uncaptured dependency.
            manager.release_all()
            previous.append((manager, manager.copy_stream))
            manager.copy_stream = stream
            manager._graph_capture_keepalive = keepalive
        # Component residency may rebind non-layer weights after capture.
        # Keep the original storage alive until the graph itself is dropped.
        keepalive.extend(
            tensor.detach()
            for tensor in (*model.parameters(), *model.buffers())
            if tensor.device.type == "cuda" and tensor.numel()
        )
        yield keepalive
    finally:
        for manager, copy_stream in reversed(previous):
            manager.release_all()
            manager._graph_capture_keepalive = None
            manager.copy_stream = copy_stream


def is_offload_placeholder(tensor: torch.Tensor) -> bool:
    return getattr(tensor, "numel", lambda: 0)() <= 1


def offload_param_name_aliases(name: str) -> tuple[str, ...]:
    """``name`` and its ``*.base_layer.*`` counterpart."""
    names = [name]
    if ".base_layer." in name:
        names.append(name.replace(".base_layer.", "."))
    else:
        head, sep, leaf = name.rpartition(".")
        if sep:
            names.append(f"{head}.base_layer.{leaf}")
    return tuple(dict.fromkeys(names))


def refresh_layerwise_targets(module: torch.nn.Module) -> None:
    """Repoint every manager at live Parameters after LoRA wrap."""
    if not is_layerwise_offloaded_module(module):
        return
    for manager in module.layerwise_offload_managers:
        manager.refresh_named_targets()


def _refresh_packed_from_manager(layer: torch.nn.Module) -> None:
    """Re-bind ``_packed_weight_cpu`` after the manager store is replaced."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return
    name = f"{prefix}.weight"
    for manager in getattr(root, "layerwise_offload_managers", None) or []:
        getter = getattr(manager, "get_cpu_weight", None)
        if not callable(getter):
            continue
        tensor = getter(name)
        if tensor is not None:
            layer._packed_weight_cpu = tensor.detach()
            return


def _release_stale_gpu_layer(layer: torch.nn.Module) -> None:
    """Release a stale GPU copy so the next prefetch reloads from CPU."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return
    name = f"{prefix}.weight"
    for manager in getattr(root, "layerwise_offload_managers", None) or []:
        match = getattr(manager, "_match_layer_idx", None)
        if not callable(match):
            continue
        layer_idx = match(name)
        if layer_idx is None:
            continue
        gpu_layers = getattr(manager, "_gpu_layers", None)
        if gpu_layers and layer_idx in gpu_layers:
            manager.release_layer(layer_idx, force=True)


def copy_into_packed_view(dest: torch.Tensor | None, src: torch.Tensor) -> bool:
    """Copy ``src`` into an offload CPU view. Refuse dtype/shape casts."""
    if dest is None or is_offload_placeholder(dest):
        return False
    src = src.detach()
    if dest.shape != src.shape or dest.dtype != src.dtype:
        return False
    dest.copy_(src)
    return True


def write_offload_params(
    layer: torch.nn.Module, tensors: dict[str, torch.Tensor]
) -> bool:
    """Write weights into layerwise CPU buffers, not GPU placeholders."""
    root = getattr(layer, "_offload_root", None)
    prefix = getattr(layer, "_offload_param_prefix", None)
    if root is None or prefix is None:
        return False
    managers = getattr(root, "layerwise_offload_managers", None)
    if not managers:
        return False
    named = {f"{prefix}.{key}": value for key, value in tensors.items()}
    owned: dict[str, object] = {}
    for manager in managers:
        if not getattr(manager, "enabled", False):
            continue
        for name in named:
            if name in owned:
                continue
            has = getattr(manager, "has_cpu_weight", None)
            if callable(has) and has(name):
                owned[name] = manager
    if not owned:
        return False
    missing: list[str] = []
    for name, value in named.items():
        manager = owned.get(name)
        if manager is None:
            continue
        updated = manager.update_cpu_weights({name: value}) or set()
        if name not in updated:
            missing.append(name)
    if missing:
        raise RuntimeError(
            f"layerwise LoRA writeback missed {missing} (prefix={prefix})"
        )
    _refresh_packed_from_manager(layer)
    return True


def finish_offload_writeback() -> None:
    """No-op; writeback is already synchronous."""
    return


def write_dense_weight(layer: torch.nn.Module, weight: torch.Tensor) -> None:
    """Write into the manager/view store. Do not replace the Parameter object."""
    dest = layer.weight
    if hasattr(dest, "to_local"):
        dest = dest.to_local()
    if write_offload_params(layer, {"weight": weight}):
        _release_stale_gpu_layer(layer)
        return
    packed_view = getattr(layer, "_packed_weight_cpu", None)
    if copy_into_packed_view(packed_view, weight):
        _release_stale_gpu_layer(layer)
        return
    if is_offload_placeholder(dest):
        raise RuntimeError(
            "layerwise LoRA writeback has no manager CPU view for a (1,) "
            "placeholder; convert_to_lora_layers must bind the offload root "
            "and _packed_weight_cpu first."
        )
    packed = weight.detach().to(device=dest.device, dtype=dest.dtype)
    if dest.data.is_inference() or dest.dtype != packed.dtype:
        dest.data = packed
    else:
        dest.data.copy_(packed)


def iter_materialized_weights(module: torch.nn.Module):
    """Yield (name, tensor) pairs with materialized weights, even under offload.

    When layerwise offload is active, module.named_parameters() returns
    (1,) placeholders for offloaded layers.  This function reads the
    actual data from the offload manager's CPU buffers and chains it with
    the non-offloaded parameters.
    """
    offload_managers: list = []
    if is_layerwise_offloaded_module(module):
        offload_managers = [m for m in module.layerwise_offload_managers if m.enabled]

    if not offload_managers:
        yield from module.named_parameters()
        return

    # Collect offloaded names and their real tensors from CPU buffers.
    offloaded_names: set[str] = set()
    for manager in offload_managers:
        for name, tensor in manager.iter_cpu_weights():
            offloaded_names.update(offload_param_name_aliases(name))
            yield name, tensor

    # Skip LoRA-wrapped aliases; those live tensors are often (1,) placeholders.
    for name, param in module.named_parameters():
        if name in offloaded_names:
            continue
        if is_offload_placeholder(param):
            continue
        yield name, param


def is_layerwise_offloaded_module(module: torch.nn.Module) -> bool:
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.enabled for manager in module.layerwise_offload_managers
    )


def streams_layers_every_forward(module: torch.nn.Module) -> bool:
    """True if at least one layer is copied from host memory on every forward,
    i.e. the module is layerwise offloaded and not every layer is resident."""
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.enabled and manager.resident_layers < manager.num_layers
        for manager in module.layerwise_offload_managers
    )


def is_resident_layerwise_module(module: torch.nn.Module) -> bool:
    """True if the module keeps a resident DiT layer set beyond the streaming
    prefetch window.
    """
    return isinstance(module, LayerwiseOffloadableModuleMixin) and any(
        manager.holds_residents for manager in module.layerwise_offload_managers
    )


def get_layerwise_offload_component_names_for_pipeline(
    modules: Mapping[str, object],
    component_names: Sequence[str] | None = None,
) -> list[str]:
    """Resolve layerwise selectors against the current pipeline modules.

    Explicit unsupported component names are kept so callers can report them.
    """
    normalized_component_names = normalize_layerwise_offload_components(component_names)
    selected_component_names = (
        set(normalized_component_names)
        if normalized_component_names is not None
        else None
    )

    if selected_component_names is None:
        return [
            component_name
            for component_name, module in modules.items()
            if isinstance(module, LayerwiseOffloadableModuleMixin)
            and module.layerwise_offload_dit_group_enabled
        ]

    if LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected_component_names:
        return [
            component_name
            for component_name, module in modules.items()
            if isinstance(module, torch.nn.Module)
        ]

    explicit_component_names = selected_component_names - {LAYERWISE_OFFLOAD_DIT_GROUP}
    select_dit_group = LAYERWISE_OFFLOAD_DIT_GROUP in selected_component_names
    selected_pipeline_component_names: list[str] = []
    for component_name, module in modules.items():
        # A component can be absent (e.g. the refiner on the preview-only tier)
        # while its slot stays in the module dict; there is nothing to stream.
        if module is None:
            continue
        if layerwise_component_matches_any_selection(
            component_name, explicit_component_names
        ):
            selected_pipeline_component_names.append(component_name)
            continue
        if select_dit_group and (
            is_dit_component_name(component_name)
            or (
                isinstance(module, LayerwiseOffloadableModuleMixin)
                and module.layerwise_offload_dit_group_enabled
            )
        ):
            selected_pipeline_component_names.append(component_name)
    return selected_pipeline_component_names


def _cast_to_use_dtype(module: torch.nn.Module, *, dtype: torch.dtype | None) -> None:
    """Cast as every other placement does, before the host stores fix the dtype;
    mixed-dtype modules (such as fp32 norms in a bf16 model) keep theirs."""
    if dtype is None:
        return
    dtypes = {p.dtype for p in module.parameters() if p.is_floating_point()}
    if len(dtypes) == 1 and dtype not in dtypes:
        module.to(dtype=dtype)


def configure_layerwise_offload_modules(
    modules: Mapping[str, object],
    server_args: ServerArgs,
    component_names: Sequence[str] | None = None,
    warn_missing: bool = True,
    *,
    pin_budget: HostPinBudget | None = None,
    use_dtypes: Mapping[str, torch.dtype] | None = None,
) -> list[str]:
    """Configure layerwise offload for the given modules, from the given component_names

    Args:
        modules: the dict of {component_name: component}, containing the components to be chosen from
        component_names: list of component names. component with names not in this list shouldn't be configured

    Returns a list of component names of modules configured to be layerwise-offload
    """

    # components which has already been configured to be layerwise-offload
    configured_component_names: list[str] = []
    configured_module_ids: set[int] = set()
    normalized_component_names = normalize_layerwise_offload_components(component_names)
    selected_component_names = (
        set(normalized_component_names)
        if normalized_component_names is not None
        else None
    )
    select_all = (
        selected_component_names is not None
        and LAYERWISE_OFFLOAD_ALL_COMPONENTS in selected_component_names
    )
    exact_layerwise_selectors = {
        selector
        for selector, mode in (server_args.component_residency or {}).items()
        if mode == LAYERWISE_OFFLOAD and selector not in COMPONENT_RESIDENCY_GROUPS
    }
    if server_args.component_residency is not None:
        selected_pipeline_component_names = [
            component_name
            for component_name, module in modules.items()
            if server_args.residency_mode(component_name) == LAYERWISE_OFFLOAD
            and (
                isinstance(module, torch.nn.Module)
                or component_name in exact_layerwise_selectors
            )
        ]
    else:
        required_resident = getattr(server_args, "_required_resident_components", ())
        selected_pipeline_component_names = [
            component_name
            for component_name in get_layerwise_offload_component_names_for_pipeline(
                modules,
                normalized_component_names,
            )
            if component_name not in required_resident
            and (
                server_args.auto_residency_mode(component_name) is None
                or server_args.residency_mode(component_name) == LAYERWISE_OFFLOAD
            )
        ]

    if (
        warn_missing
        and server_args.component_residency is not None
        and server_args.disagg_role == RoleType.MONOLITHIC
    ):
        missing_component_names = sorted(exact_layerwise_selectors - modules.keys())
        if missing_component_names:
            logger.warning(
                "Layerwise offload components are not currently loaded: %s. "
                "Available pipeline components: %s",
                missing_component_names,
                sorted(modules),
            )

    if warn_missing and selected_component_names is not None and not select_all:
        explicit_component_names = selected_component_names - {
            LAYERWISE_OFFLOAD_DIT_GROUP
        }
        missing_component_names = [
            selected_component_name
            for selected_component_name in explicit_component_names
            if not any(
                layerwise_component_matches_any_selection(
                    component_name, [selected_component_name]
                )
                for component_name in modules
            )
        ]
        if missing_component_names:
            logger.warning(
                "Layerwise offload components are not currently loaded: %s. "
                "Available pipeline components: %s",
                sorted(missing_component_names),
                sorted(modules),
            )

    unsupported_component_names = [
        component_name
        for component_name in selected_pipeline_component_names
        if not isinstance(modules[component_name], LayerwiseOffloadableModuleMixin)
    ]
    explicit_unsupported_component_names = [
        component_name
        for component_name in unsupported_component_names
        if (warn_missing and server_args.component_residency is None)
        or server_args.is_explicit_layerwise_offload_component(component_name)
    ]
    if explicit_unsupported_component_names:
        raise ComponentResidencyError(
            "Components selected for layerwise-offload do not support it: "
            f"{sorted(explicit_unsupported_component_names)}"
        )
    if unsupported_component_names:
        for component_name in unsupported_component_names:
            server_args.record_component_layerwise_capability(
                component_name, supported=False
            )
        selected_pipeline_component_names = [
            component_name
            for component_name in selected_pipeline_component_names
            if component_name not in unsupported_component_names
        ]
        logger.warning(
            "Auto layerwise selection skipped unsupported components; their "
            "existing placement remains active: %s",
            sorted(unsupported_component_names),
        )

    def _default_num_inference_steps() -> int:
        from sglang.multimodal_gen.registry import (
            get_model_info,
            get_pipeline_config_classes,
        )

        sampling_cls = None
        pipeline_class_name = server_args.pipeline_class_name
        if pipeline_class_name:
            config_classes = get_pipeline_config_classes(pipeline_class_name)
            if config_classes is not None:
                sampling_cls = config_classes[1]
        else:
            # The override is normally unset. Resolve the pipeline the way
            # build_pipeline does -- a cache hit by now -- because falling
            # back to 1 here turns the benefit ranking into a bare-bytes
            # ranking, and a once-per-request encoder can then outrank the
            # stepped DiT for the pin budget.
            model_path = server_args.model_path
            if model_path:
                model_info = get_model_info(
                    model_path,
                    backend=getattr(server_args, "backend", None),
                    model_id=getattr(server_args, "model_id", None),
                    revision=getattr(server_args, "revision", None),
                )
                if model_info is not None:
                    sampling_cls = model_info.sampling_param_cls
        if sampling_cls is None:
            return 1
        steps = sampling_cls().num_inference_steps
        if not steps:
            return 1
        return max(1, int(steps))

    default_steps = _default_num_inference_steps()

    def _h2d_bytes_a_pin_would_save(name: str) -> int:
        """What pinning this component is worth, in bytes moved per request.

        A DiT under layerwise offload re-streams its layers on every denoise
        step; everything else transfers once. Ranking on the product rather
        than on "is it the DiT" matters for few-step models, where a large
        one-shot text encoder can move more bytes per request than a small DiT
        stepped four times.
        """
        module = modules[name]
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            return 0
        return pin_benefit_bytes(
            weight_bytes=module_weight_bytes(module),
            uses_per_request=(
                default_steps if module.layerwise_offload_dit_group_enabled else 1
            ),
        )

    # Offer the budget in descending order of what a pin saves, so the bytes
    # that would move most often claim it first. sorted() is stable, so equal
    # rankings keep their original order.
    selected_pipeline_component_names = sorted(
        selected_pipeline_component_names,
        key=_h2d_bytes_a_pin_would_save,
        reverse=True,
    )
    if pin_budget is None:
        pin_budget = server_args.host_pin_budget()
    logger.info(
        "Layerwise offload host memory: %s; this worker may pin %.2f GiB "
        "after splitting the node allowance across %d local workers",
        describe_host_memory(),
        pin_budget.spendable_bytes / 1024**3,
        server_args.node_local_gpu_worker_count,
    )

    for component_name in selected_pipeline_component_names:
        module = modules[component_name]
        if not isinstance(module, LayerwiseOffloadableModuleMixin):
            continue
        server_args.record_component_layerwise_capability(
            component_name, supported=True
        )
        module_id = id(module)
        if module_id in configured_module_ids:
            # avoid duplicated configures on a same module
            continue

        configured_module_ids.add(module_id)

        if not is_layerwise_offloaded_module(module):
            _cast_to_use_dtype(module, dtype=(use_dtypes or {}).get(component_name))
            module.configure_layerwise_offload(
                server_args, pin_budget=pin_budget, component_name=component_name
            )
        if not is_layerwise_offloaded_module(module):
            raise ComponentResidencyError(
                f"Component {component_name!r} did not enable layerwise offload"
            )
        configured_component_names.append(component_name)

    if configured_component_names:
        # Report where the weights ended up, not just which components opted
        # in. The loader's per-component line runs before this, so it can only
        # ever describe the pre-offload placement.
        from sglang.multimodal_gen.runtime.loader.utils import (
            format_component_residency,
        )

        logger.info(
            "Layerwise offload summary: %s",
            ", ".join(
                f"{name} ({format_component_residency(modules[name])})"
                for name in configured_component_names
            ),
        )
    elif warn_missing:
        logger.debug("No selected pipeline component enabled layerwise offload")
    return configured_component_names

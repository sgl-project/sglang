from __future__ import annotations

import ctypes
import ctypes.util
import json
import logging
import math
import os
import pkgutil
import resource
import time
import weakref
from collections import defaultdict
from functools import lru_cache
from typing import Callable, Optional, Union

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.storage.mmap import (
    alloc_mmap,
    hugetlb_pool_free_bytes,
    tensor_uses_hugepage,
)
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import hugepage_size_requested
from sglang.srt.runtime_context import get_memory
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

_is_hip = is_hip()

_CUDA_HOST_REGISTERED_RANGES_ATTR = "_sglang_cuda_host_registered_ranges"
_HOST_LOCKED_RANGE_ATTR = "_sglang_host_locked_range"


def load_storage_backend_extra_config(extra_config: str | None) -> dict:
    """Parse --hicache-storage-backend-extra-config: inline JSON, or
    ``@path`` to a .json / .toml / .yaml file."""
    if not extra_config:
        return {}
    if not extra_config.startswith("@"):
        return json.loads(extra_config)
    path = extra_config[1:]
    ext = os.path.splitext(path)[1].lower()
    with open(path, "rb" if ext == ".toml" else "r") as f:
        if ext == ".json":
            return json.load(f)
        if ext == ".toml":
            import tomllib

            return tomllib.load(f)
        if ext in (".yaml", ".yml"):
            import yaml

            return yaml.safe_load(f)
    raise ValueError(f"Unsupported config file {path} (config format: {ext})")


class HostTensorAllocator:
    """Allocates the tensors that back HiCache host pools.

    A subclass may own that memory (e.g. a node-shared arena supplied by a
    storage backend through ``"allocator": "external"``). It then overrides
    the attributes and hooks below; the defaults keep the ordinary behavior.

    ``reserve_host_indices`` must give the same answer on every rank that
    shares a host radix tree (attention TP / CP and PP ranks), because those
    ranks commit identical host allocations. HiCacheController rejects an
    allocator that overrides it when such ranks exist.

    A side pool whose transfers take another pool's host indices
    (``indices_from_pool``, e.g. ``DSAIndexerPoolHost`` under the KV pool) never
    allocates or frees them itself, so its allocator gets no
    ``reserve_host_indices`` or ``release_host_indices`` calls, while
    ``translate_host_indices`` still runs on its transfers. Such an allocator
    must map those indices with the reservations of the pool they come from,
    e.g. by sharing that pool's allocator state.
    """

    # The allocator pins its memory for device transfers itself, so the pool
    # must not cudaHostRegister it.
    registers_host_memory = False
    # The memory is not this rank's (e.g. a node-shared arena): --hicache-size
    # caps the pages a pool holds and the host-RAM budget check is skipped.
    external_backing = False

    def __init__(self):
        """Initialize the HostTensorAllocator."""
        self.dtype = None
        self.dims = None

    def reserve_host_indices(self, pool, indices: torch.Tensor) -> bool:
        """Back ``indices`` before ``pool.alloc`` hands them out.

        False makes ``alloc`` return None, as when the pool itself is full;
        the caller then evicts and retries.
        """
        return True

    def release_host_indices(self, pool, indices: torch.Tensor) -> None:
        """``pool`` is freeing ``indices``. Called before the pool marks them
        free, so a raise leaves the pool unchanged."""

    def reset_host_indices(self, pool) -> None:
        """``pool`` was cleared."""

    def translate_host_indices(self, pool, host_indices: torch.Tensor) -> torch.Tensor:
        """Map ``pool``'s host token indices to rows of the tensor ``allocate``
        returned. Applied to L2 transfers (``prepare_transfer_indices``); a
        storage backend paired with a remapping allocator must translate its
        own page accesses (``HiCacheStorage.translates_host_indices``)."""
        return host_indices

    @property
    def remaps_host_indices(self) -> bool:
        return (
            type(self).translate_host_indices
            is not HostTensorAllocator.translate_host_indices
        )

    @property
    def uses_host_index_hooks(self) -> bool:
        cls = type(self)
        return (
            cls.reserve_host_indices is not HostTensorAllocator.reserve_host_indices
            or cls.release_host_indices is not HostTensorAllocator.release_host_indices
            or cls.reset_host_indices is not HostTensorAllocator.reset_host_indices
            or self.remaps_host_indices
        )

    @property
    def reserves_host_indices(self) -> bool:
        return (
            type(self).reserve_host_indices
            is not HostTensorAllocator.reserve_host_indices
        )

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"HostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        return alloc_mmap(dims, dtype)

    @classmethod
    def free_hugetlb_bytes(cls) -> int:
        """Free hugetlb-pool bytes allocate() could map from, else 0.

        Only the base allocate() maps MAP_HUGETLB (alloc_mmap honors
        SGLANG_HUGEPAGE_SIZE). A subclass that overrides allocate() gets its
        memory elsewhere and is credited nothing unless it overrides this too.
        """
        if not cls.supports_hugetlb():
            return 0
        return hugetlb_pool_free_bytes()

    @classmethod
    def supports_hugetlb(cls) -> bool:
        """Whether allocate() can honor the SGLANG hugepage policy."""
        return cls.allocate is HostTensorAllocator.allocate


class ShmHostTensorAllocator(HostTensorAllocator):
    def __init__(self):
        super().__init__()
        self.fds = []
        self.mms = []

    @property
    def fd(self):
        return self.fds[0] if self.fds else None

    @property
    def mm(self):
        return self.mms[0] if self.mms else None

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"ShmHostTensorAllocator only supports CPU allocations; got device={device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        from sglang.srt.mem_cache.storage.mmap import alloc_shm

        tensor, fd, mm = alloc_shm(dims, dtype)
        self.fds.append(fd)
        self.mms.append(mm)
        return tensor

    def __del__(self):
        for fd in getattr(self, "fds", []):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.fds = []


def _get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """The allocator class a storage backend resolves to, without instantiation.

    Each backend probe performs the third-party import the allocator's own
    construction performs, so an unimportable backend raises here exactly as
    get_allocator_from_storage() sees at instantiation (and falls back to the
    default allocator); tensorcast's SCRATCH transfer mode resolves there too.
    """
    if allocator_type == "mooncake":
        # MooncakeHostTensorAllocator.__init__ imports this.
        from mooncake.store import MooncakeHostMemAllocator  # noqa: F401

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeHostTensorAllocator,
        )

        return MooncakeHostTensorAllocator
    if allocator_type == "mori":
        from sglang.srt.mem_cache.storage.umbp.umbp_host_allocator import (
            UMBPHostTensorAllocator,
            _import_umbp,
        )

        _import_umbp()
        return UMBPHostTensorAllocator
    if allocator_type == "shm":
        return ShmHostTensorAllocator
    if allocator_type == "external":
        return _external_host_allocator_class(_storage_extra_config())
    if allocator_type == "tensorcast":
        from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
            tensorcast_host_allocator_class_from_runtime,
        )

        return tensorcast_host_allocator_class_from_runtime()
    return HostTensorAllocator


def get_allocator_from_storage(allocator_type):
    if allocator_type == "mooncake":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except ImportError:
            logger.warning(
                "Mooncake's tensor allocator requires mooncake >= 0.3.8.post1. "
                "Please upgrade Mooncake by 'pip install mooncake-transfer-engine --upgrade'. "
                "Fallback to use default allocator."
            )
            return HostTensorAllocator()
    if allocator_type == "mori":
        try:
            return _get_allocator_class_from_storage(allocator_type)()
        except (ImportError, RuntimeError) as exc:
            logger.warning(
                "UMBPHostTensorAllocator unavailable (%s). "
                "Falling back to torch.empty-based allocator.",
                exc,
            )
            return HostTensorAllocator()
    if allocator_type == "external":
        return _external_host_allocator()
    if allocator_type == "tensorcast":
        try:
            from sglang.srt.mem_cache.storage.tensorcast_store.host_allocator import (
                get_tensorcast_host_allocator_from_runtime,
            )

            return get_tensorcast_host_allocator_from_runtime()
        except ImportError:
            logger.warning(
                "TensorCast's tensor allocator requires tensorcast >= 0.1.1. Please install TensorCast by 'pip install tensorcast' or build from source by following https://tensorcast.ai/development/build-from-source/. Fallback to use default allocator"
            )
            return HostTensorAllocator()
    return _get_allocator_class_from_storage(allocator_type)()


def _storage_extra_config() -> dict:
    config = load_storage_backend_extra_config(
        get_memory().hicache_storage_backend_extra_config
    )
    return config if isinstance(config, dict) else {}


def _external_host_allocator_class(config: dict) -> type[HostTensorAllocator]:
    module_path = config.get("allocator_module")
    if not module_path:
        raise ValueError(
            'hicache storage extra config sets "allocator": "external" '
            'without "allocator_module"'
        )
    class_name = config.get("allocator_class", "HostArenaAllocator")
    cls = pkgutil.resolve_name(f"{module_path}:{class_name}")
    if not (isinstance(cls, type) and issubclass(cls, HostTensorAllocator)):
        raise TypeError(f"{module_path}.{cls!r} must subclass HostTensorAllocator")
    return cls


def _external_host_allocator() -> HostTensorAllocator:
    """Host allocator supplied by a dynamic storage backend.

    Selected with ``"allocator": "external"`` in the storage extra config, plus
    ``"allocator_module"`` and optionally ``"allocator_class"`` (default
    ``HostArenaAllocator``). The class is called with the extra config dict.

    Such an allocator may back host pools with memory the storage backend owns
    (e.g. a node-shared arena) by overriding the attributes and hooks of
    ``HostTensorAllocator``.
    """
    config = _storage_extra_config()
    return _external_host_allocator_class(config)(config)


def get_allocator_type() -> str:
    """The host-allocator kind the published HiCache configuration asks for."""

    backend = get_memory().hicache_storage_backend
    if backend == "shm":
        return "shm"
    if backend == "dynamic":
        allocator = _storage_extra_config().get("allocator")
        if allocator in ("shm", "external"):
            return allocator
    return backend or "default"


def get_storage_page_align(layout: str, allocator_type: str) -> int:
    """Bytes each host page's stride is rounded up to; 1 keeps pages packed.

    The storage backend asks for it: NIXL under O_DIRECT moves a
    ``page_first_direct`` page in place only if it starts on a block and spans
    whole blocks.
    """
    if layout != "page_first_direct" or allocator_type != "nixl":
        return 1
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )
    from sglang.srt.mem_cache.storage.nixl.nixl_utils import host_page_align

    extra_config = HybridCacheController.parse_storage_backend_extra_config(
        get_memory().hicache_storage_backend_extra_config
    )[0]
    return host_page_align(extra_config)


def get_allocator_class_from_storage(
    allocator_type: str,
) -> type[HostTensorAllocator]:
    """Best-effort allocator class for preflight budget checks."""
    try:
        return _get_allocator_class_from_storage(allocator_type)
    except (ImportError, RuntimeError):
        return HostTensorAllocator


def _cuda_host_register(
    buffer: torch.Tensor, registration_granularity_bytes: int | None = None
) -> None:
    # Avoid oversized cudaHostRegister calls on large host pools.
    cudart = torch.cuda.cudart()
    base = buffer.data_ptr()
    total = buffer.numel() * buffer.element_size()
    # cudaHostRegister requires hugetlb-backed ranges whose base or size are
    # hugepage-aligned, so round the size up to the hugepage size.
    hugepage_size = hugepage_size_requested() if tensor_uses_hugepage(buffer) else 0
    if hugepage_size:
        total = -(-total // hugepage_size) * hugepage_size
    chunk_limit_bytes = (
        max(envs.SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB.get(), 1) * 1024**3
    )
    # Preserve the legacy single-call behavior unless the caller provides a
    # copy granularity. Splitting an unknown page-first layout at an arbitrary
    # byte offset can make one cudaMemcpyBatchAsync span two registrations.
    chunk_bytes = total
    if registration_granularity_bytes is not None:
        if registration_granularity_bytes <= 0:
            raise ValueError(
                "registration_granularity_bytes must be positive, got "
                f"{registration_granularity_bytes}"
            )
        # Every internal boundary must align to both a complete copy unit and
        # a hugepage. Rounding to either grid separately can break the other.
        alignment_bytes = math.lcm(registration_granularity_bytes, hugepage_size or 1)
        if alignment_bytes > chunk_limit_bytes:
            raise ValueError(
                "Host registration alignment exceeds the configured chunk limit: "
                f"granularity={registration_granularity_bytes}, "
                f"hugepage={hugepage_size}, alignment={alignment_bytes}, "
                f"chunk_limit={chunk_limit_bytes}"
            )
        chunk_bytes = (chunk_limit_bytes // alignment_bytes) * alignment_bytes
    registered_ranges: list[tuple[int, int]] = []
    try:
        offset = 0
        while offset < total:
            size = min(chunk_bytes, total - offset)
            ptr = base + offset
            err = cudart.cudaHostRegister(ptr, size, 0)
            rc = int(err)
            if rc != 0:
                raise RuntimeError(
                    f"cudaHostRegister failed (rc={rc}, "
                    f"{cudart.cudaGetErrorString(err)}) at offset={offset} size={size} "
                    f"(total={total}, chunk_limit={chunk_bytes}); host buffer is not "
                    f"pinned and device transfers may silently return stale data."
                )
            registered_ranges.append((ptr, size))
            offset += size

        # Keep the exact registration bases alive with the tensor. CUDA requires
        # cudaHostUnregister to receive each base pointer, not just the tensor's
        # original base once after several independent registrations.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    except Exception:
        remaining_ranges = _cuda_host_unregister_ranges(
            cudart, registered_ranges, operation="registration rollback"
        )
        if remaining_ranges:
            setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
        raise
    if total > 0:
        _mlock_host_buffer(buffer)


def _cuda_host_unregister_ranges(
    cudart, registered_ranges: list[tuple[int, int]], *, operation: str
) -> list[tuple[int, int]]:
    failed_ranges = []
    for ptr, size in reversed(registered_ranges):
        err = cudart.cudaHostUnregister(ptr)
        rc = int(err)
        if rc != 0:
            failed_ranges.append((ptr, size))
            logger.warning(
                "cudaHostUnregister failed during %s (rc=%d, %s) for ptr=%#x size=%d",
                operation,
                rc,
                cudart.cudaGetErrorString(err),
                ptr,
                size,
            )
    failed_ranges.reverse()
    return failed_ranges


def _cuda_host_unregister(buffer: torch.Tensor) -> None:
    cudart = torch.cuda.cudart()
    registered_ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is None:
        # Compatibility for buffers registered before range metadata was added.
        registered_ranges = [
            (buffer.data_ptr(), buffer.numel() * buffer.element_size())
        ]
    if not registered_ranges:
        return

    remaining_ranges = _cuda_host_unregister_ranges(
        cudart, registered_ranges, operation="host-pool destroy"
    )
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, remaining_ranges)
    if not remaining_ranges:
        _munlock_host_buffer(buffer)


@lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    lib.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.mlock.restype = ctypes.c_int
    lib.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.munlock.restype = ctypes.c_int
    return lib


def _memlock_state() -> str:
    """This process's memlock limits, CAP_IPC_LOCK and locked memory, for logs."""
    status = {}
    with open("/proc/self/status") as f:
        for line in f:
            key, _, value = line.partition(":")
            status[key] = value.strip()
    cap_eff = status.get("CapEff")
    cap_ipc_lock = None if cap_eff is None else bool((int(cap_eff, 16) >> 14) & 1)
    soft, hard = (
        "unlimited" if limit == resource.RLIM_INFINITY else limit
        for limit in resource.getrlimit(resource.RLIMIT_MEMLOCK)
    )
    return (
        f"RLIMIT_MEMLOCK soft={soft} hard={hard}, CAP_IPC_LOCK={cap_ipc_lock}, "
        f"VmLck {status.get('VmLck')}"
    )


def _mlock_host_buffer(buffer: torch.Tensor) -> None:
    """mlock a pinned host buffer so that page aging never scans its pages.

    Pinning keeps the pages resident but leaves them on the evictable LRU, and
    aging clears the accessed flag of every page it scans there. Where the GPU
    reads host memory through the CPU page tables (ATS), its next access to such
    a page takes a page fault, which slows copies out of the buffer. Locked pages
    sit on the unevictable LRU and are not scanned.

    The lock only keeps device reads fast; the buffer is pinned either way. So a
    refused lock (a memlock limit below the buffer size without CAP_IPC_LOCK, as
    in many containers) logs a warning with the limits instead of failing.
    """
    ptr = buffer.data_ptr()
    size = buffer.numel() * buffer.element_size()
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    if soft != resource.RLIM_INFINITY and (
        hard == resource.RLIM_INFINITY or soft < hard
    ):
        # Raising the soft limit up to the hard limit needs no privilege.
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (hard, hard))
    start = time.perf_counter()
    rc = _libc().mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size))
    err = ctypes.get_errno()
    elapsed = time.perf_counter() - start
    if rc != 0:
        logger.warning(
            "mlock of a %.2f GiB pinned host buffer at %#x failed: errno %d (%s); "
            "%s. The buffer stays pinned but unlocked, so where the GPU reads host "
            "memory through the CPU page tables, page aging can make its reads of "
            "the buffer fault. Raise the memlock limit or grant CAP_IPC_LOCK.",
            size / 2**30,
            ptr,
            err,
            os.strerror(err),
            _memlock_state(),
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, (ptr, size))
    logger.info(
        "Host buffer mlock: %.2f GiB at [%#x, %#x) locked in %.2f s; %s",
        size / 2**30,
        ptr,
        ptr + size,
        elapsed,
        _memlock_state(),
    )


def _munlock_host_buffer(buffer: torch.Tensor) -> None:
    locked_range = getattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)
    if locked_range is None:
        return
    ptr, size = locked_range
    if _libc().munlock(ctypes.c_void_p(ptr), ctypes.c_size_t(size)) != 0:
        err = ctypes.get_errno()
        logger.warning(
            "munlock failed during host-pool destroy (errno %d, %s) for ptr=%#x size=%d",
            err,
            os.strerror(err),
            ptr,
            size,
        )
        return
    setattr(buffer, _HOST_LOCKED_RANGE_ATTR, None)


@lru_cache(maxsize=1)
def _hip_runtime() -> ctypes.CDLL:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    # Bind the copy torch loaded; dlopen by soname could load a second HIP runtime.
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in this process")
    lib = ctypes.CDLL(path)
    lib.hipHostMalloc.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_uint,
    ]
    lib.hipHostMalloc.restype = ctypes.c_int
    lib.hipHostFree.argtypes = [ctypes.c_void_p]
    lib.hipHostFree.restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _hip_host_malloc(nbytes: int) -> int:
    lib = _hip_runtime()
    ptr = ctypes.c_void_p()
    # hipHostMallocDefault, the flags torch's pinned allocator uses.
    rc = lib.hipHostMalloc(ctypes.byref(ptr), nbytes, 0)
    if rc != 0:
        raise RuntimeError(
            f"hipHostMalloc of {nbytes / 1e9:.2f} GB for a HiCache host pool failed "
            f"(rc={rc}, {lib.hipGetErrorString(rc).decode()}). With "
            "HSA_USERPTR_FOR_PAGED_MEM=0 host pools are GTT memory, which all ranks "
            "on a node share up to /sys/class/drm/card*/device/mem_info_gtt_total. "
            "Reduce --hicache-size or unset HSA_USERPTR_FOR_PAGED_MEM."
        )
    return ptr.value


def _hip_host_free(ptr: int) -> None:
    rc = _hip_runtime().hipHostFree(ptr)
    if rc != 0:
        logger.warning("hipHostFree failed (rc=%d) for ptr=%#x", rc, ptr)


@lru_cache(maxsize=1)
def _log_hip_owned_host_pool() -> None:
    logger.info(
        "HSA_USERPTR_FOR_PAGED_MEM=0: allocating HiCache host pools with "
        "hipHostMalloc (GTT) instead of hipHostRegister (USERPTR)."
    )
    if envs.SGLANG_HUGEPAGE_SIZE.get():
        logger.warning(
            "SGLANG_HUGEPAGE_SIZE is ignored for hipHostMalloc HiCache host pools."
        )


def hip_host_memory_is_gtt(
    allocator: Optional[Union[HostTensorAllocator, type[HostTensorAllocator]]],
) -> bool:
    """Whether host memory pinned through ``allocator`` (an instance or its class)
    is hipHostMalloc'd GTT memory, which HSA_USERPTR_FOR_PAGED_MEM=0 selects on ROCm."""
    allocator_cls = allocator if isinstance(allocator, type) else type(allocator)
    return (
        _is_hip
        and os.environ.get("HSA_USERPTR_FOR_PAGED_MEM") == "0"
        # Any other caller owns its backing (shm fds, registered buffers): USERPTR.
        and allocator_cls is HostTensorAllocator
    )


def _uses_hip_owned_host_memory(
    pin_memory: bool, allocator: HostTensorAllocator
) -> bool:
    # hipHostRegister memory is USERPTR even with HSA_USERPTR_FOR_PAGED_MEM=0; any page
    # migration in it stalls every GPU queue while KFD revalidates. GTT never migrates.
    return pin_memory and hip_host_memory_is_gtt(allocator)


def alloc_owned_host_tensor(
    dims: tuple,
    dtype: torch.dtype,
    alloc: Callable[[int], int],
    free: Callable[[int], None],
) -> torch.Tensor:
    """A host tensor over ``alloc(nbytes)`` memory, released by ``free(ptr)``.

    Unlike torch pin_memory, whose host allocator rounds each block up to a
    power of two, the allocation has exactly the tensor's size.
    """
    numel = math.prod(dims)
    nbytes = numel * dtype.itemsize
    ptr = alloc(nbytes)
    try:
        array = (ctypes.c_uint8 * nbytes).from_address(ptr)
        buffer = torch.frombuffer(array, dtype=dtype, count=numel).reshape(dims)
    except BaseException:
        free(ptr)
        raise
    # Freed with the tensor's last view; at interpreter exit the driver reclaims it.
    weakref.finalize(array, free, ptr).atexit = False
    return buffer


def _alloc_hip_host_tensor(dims: tuple, dtype: torch.dtype) -> torch.Tensor:
    # Not torch pin_memory: a 180 GB pool would pin 256 GiB of GTT.
    buffer = alloc_owned_host_tensor(
        dims=dims, dtype=dtype, alloc=_hip_host_malloc, free=_hip_host_free
    )
    # Not host-registered, so HostKVCache.destroy() must not cudaHostUnregister it.
    setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, [])
    return buffer


def alloc_with_host_register(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: HostTensorAllocator,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor and pin host memory: register it with cudaHostRegister, then
    mlock it. Pinning only applies when pin_memory=True. On ROCm with
    HSA_USERPTR_FOR_PAGED_MEM=0, default-allocator pools come from hipHostMalloc.
    """
    if _uses_hip_owned_host_memory(pin_memory=pin_memory, allocator=allocator):
        assert device == "cpu", f"HiCache host pools are CPU memory; got {device!r}"
        _log_hip_owned_host_pool()
        return _alloc_hip_host_tensor(dims=dims, dtype=dtype)
    buffer = allocator.allocate(dims, dtype=dtype, device=device)
    if allocator.registers_host_memory:
        # The allocator pinned its backing itself (possibly shared by several
        # pools); HostKVCache.destroy() must not unregister this view.
        setattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, [])
    elif pin_memory:
        _cuda_host_register(buffer, registration_granularity_bytes)
    return buffer


def alloc_with_pin_memory(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate tensor using PyTorch's built-in pin_memory flag.
    """
    buffer = torch.empty(dims, dtype=dtype, device=device, pin_memory=pin_memory)
    return buffer


def alloc_with_pin_memory_npu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """
    Allocate an NPU host tensor using the configured host-memory backend.
    """
    from sglang.srt.mem_cache.pool_host.npu_host_memory import get_host_memory_backend

    backend = get_host_memory_backend()
    if backend is not None:
        return backend.alloc(dims, dtype, device, pin_memory, allocator)
    return alloc_with_pin_memory(dims, dtype, device, pin_memory, allocator)


def alloc_with_pin_memory_xpu(
    dims: tuple,
    dtype: torch.dtype,
    device: str,
    pin_memory: bool,
    allocator: None,
    registration_granularity_bytes: int | None = None,
) -> torch.Tensor:
    """`alloc_with_pin_memory`, failing on a null pinned buffer.

    torch-xpu returns `data_ptr() == 0` from a failed pinned allocation instead of
    raising; an empty tensor has a null pointer on every backend and is fine.
    """
    buffer = alloc_with_pin_memory(
        dims=dims,
        dtype=dtype,
        device=device,
        pin_memory=pin_memory,
        allocator=allocator,
    )
    if pin_memory and buffer.numel() > 0 and buffer.data_ptr() == 0:
        n_bytes = buffer.numel() * buffer.element_size()
        raise RuntimeError(
            f"Pinned host memory allocation of {n_bytes / (1024**3):.1f} GiB "
            f"({n_bytes} bytes) returned a null pointer"
        )
    return buffer


def alloc_padded_pages(
    alloc_func,
    page_dims: tuple,
    page_num: int,
    page_stride_bytes: int,
    dtype: torch.dtype,
    **kwargs,
) -> torch.Tensor:
    """Allocate a ``(page_num, *page_dims)`` view whose pages start
    ``page_stride_bytes`` apart in one allocation (see get_storage_page_align)."""
    assert page_stride_bytes % dtype.itemsize == 0
    raw = alloc_func(
        (page_num, page_stride_bytes // dtype.itemsize),
        dtype=dtype,
        registration_granularity_bytes=page_stride_bytes,
        **kwargs,
    )
    pages = raw[:, : math.prod(page_dims)].unflatten(1, page_dims)
    # destroy() unregisters the view it holds, so it needs the allocation's ranges.
    registered_ranges = getattr(raw, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    if registered_ranges is not None:
        setattr(pages, _CUDA_HOST_REGISTERED_RANGES_ATTR, registered_ranges)
    return pages


@lru_cache(maxsize=1)
def _resolve_device_accessible_ptr_fn():
    try:
        from sgl_kernel.kvcacheio import get_device_accessible_ptr
    except ImportError:
        get_device_accessible_ptr = None
    else:
        if not hasattr(torch.ops.sgl_kernel, "get_device_accessible_ptr"):
            get_device_accessible_ptr = None

    if get_device_accessible_ptr is None:
        # CUDA's UVA makes host and device addresses equal; on HIP they differ.
        if _is_hip:
            raise ImportError(
                "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
                "installed sglang-kernel. It is required on ROCm, where registered "
                "host memory carries a distinct device address. Rebuild sglang-kernel "
                "from python/sglang/kernels/aot (setup_rocm.py)."
            )
        logger.warning(
            "sgl_kernel.kvcacheio.get_device_accessible_ptr is missing from the "
            "installed sglang-kernel; using raw host addresses for kernel pointer "
            "tables. Build sglang-kernel from python/sglang/kernels/aot to enable it."
        )
    return get_device_accessible_ptr


def make_kernel_ptr_table(
    tensors: list[torch.Tensor],
    target_device: torch.device | str,
    *,
    host_memory_registered: bool,
) -> torch.Tensor:
    device = torch.device(target_device)
    get_device_accessible_ptr = (
        _resolve_device_accessible_ptr_fn()
        if host_memory_registered and device.type == "cuda"
        else None
    )
    if get_device_accessible_ptr is not None:
        if device.index is None:
            device_index = torch.cuda.current_device()
        else:
            device_index = device.index
        pointers = [
            get_device_accessible_ptr(tensor, device_index) for tensor in tensors
        ]
    else:
        pointers = [tensor.data_ptr() for tensor in tensors]
    return torch.tensor(
        pointers,
        dtype=torch.uint64,
        device=device,
    )


ALLOC_MEMORY_FUNCS = defaultdict(
    lambda: alloc_with_host_register,
    {
        "npu": alloc_with_pin_memory_npu,
        "musa": alloc_with_pin_memory,
        "xpu": alloc_with_pin_memory_xpu,
    },
)


def device_uses_allocator(device: Union[str, torch.device]) -> bool:
    """Whether allocations for ``device`` go through the HostTensorAllocator.

    npu/musa allocate with torch.empty(pin_memory=True) and never see it.
    """
    # ALLOC_MEMORY_FUNCS is keyed by device *type* string ("npu"/"musa"/...);
    # an indexed "npu:0" string or a torch.device must collapse to the type
    # first, or the defaultdict silently reports the host-register default.
    if isinstance(device, torch.device):
        key = device.type
    else:
        key = str(device).partition(":")[0]
    return ALLOC_MEMORY_FUNCS[key] is alloc_with_host_register

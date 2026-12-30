import asyncio
import ctypes
import ctypes.util
import errno
import logging
import math
import mmap
import os
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import Enum, auto
from queue import Empty, Queue
from typing import Any, List, Optional, Tuple

import torch

try:
    from sgl_kernel.kvcacheio import transfer_embedding_ranges_direct
except ImportError:
    transfer_embedding_ranges_direct = None

from sglang.srt.mem_cache.embedding_store import EmbeddingStore
from sglang.srt.mem_cache.pool_host.common import (
    _cuda_host_register,
    _cuda_host_unregister,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import (
    create_device_event,
    create_device_stream,
    device_stream_context,
)

logger = logging.getLogger(__name__)

if transfer_embedding_ranges_direct is not None and not hasattr(
    torch.ops.sgl_kernel, "transfer_embedding_ranges_direct"
):
    transfer_embedding_ranges_direct = None

TARGET_PAGE_BYTES = 256 * 1024
VISION_POOL_RATIO = 0.8

_IS_LINUX = sys.platform.startswith("linux")
_MAP_ANONYMOUS = getattr(mmap, "MAP_ANONYMOUS", getattr(mmap, "MAP_ANON", 0x20))
_MADV_WILLNEED = getattr(mmap, "MADV_WILLNEED", 3)
_MADV_DONTNEED = getattr(mmap, "MADV_DONTNEED", 4)
_MADV_DONTFORK = getattr(mmap, "MADV_DONTFORK", 10)
_MADV_HUGEPAGE = getattr(mmap, "MADV_HUGEPAGE", 14)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_THP_ALIGN_BYTES = 2 * 1024 * 1024

# Anchor host pool buffers whose RDMA unregistration or active I/O drain failed.
_RETAINED_HOST_POOL_BUFFERS: List[Any] = []


def _load_linux_libc() -> Optional[ctypes.CDLL]:
    if not _IS_LINUX:
        return None
    try:
        name = ctypes.util.find_library("c") or "libc.so.6"
        lib = ctypes.CDLL(name, use_errno=True)
        lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        lib.madvise.restype = ctypes.c_int
        return lib
    except OSError:
        return None


_LINUX_LIBC = _load_linux_libc()


def _dtype_element_size(dtype: torch.dtype) -> int:
    return torch.tensor([], dtype=dtype).element_size()


def compute_page_size(dim: int, element_size: int = 4) -> int:
    return max(TARGET_PAGE_BYTES // (dim * element_size), 1)


class _MmapHostPoolBuffer:
    """Self-contained anonymous MAP_PRIVATE mmap buffer with in-place page release/rebind.

    Preserves a stable virtual address on ``pool.tensor`` across
    ``release_memory_occupation`` (``cudaHostUnregister`` + Linux ``MADV_DONTNEED``)
    and ``resume_memory_occupation`` (``MADV_POPULATE_WRITE`` / ``MADV_WILLNEED`` +
    ``cudaHostRegister``).
    """

    def __init__(
        self,
        mm: mmap.mmap,
        tensor: torch.Tensor,
        alloc_bytes: int,
        pin_memory: bool,
        cuda_registered: bool,
    ) -> None:
        self.mm: Optional[mmap.mmap] = mm
        self.tensor: Optional[torch.Tensor] = tensor
        self.base_ptr: int = int(tensor.data_ptr())
        self.alloc_bytes: int = int(alloc_bytes)
        self.pin_memory: bool = bool(pin_memory)
        self._cuda_registered: bool = bool(cuda_registered)
        self._released: bool = False
        self._discard_pending: bool = False
        self._closed: bool = False

    @classmethod
    def allocate(
        cls,
        total_tokens: int,
        dim: int,
        dtype: torch.dtype,
        pin_memory: bool,
    ) -> Tuple[torch.Tensor, Optional["_MmapHostPoolBuffer"]]:
        if total_tokens <= 0 or dim <= 0:
            return torch.empty((0, max(dim, 0)), dtype=dtype), None

        element_size = _dtype_element_size(dtype)
        numel = int(total_tokens) * int(dim)
        nbytes = numel * element_size
        page_size = mmap.PAGESIZE
        alloc_bytes = math.ceil(nbytes / page_size) * page_size

        try:
            mm = mmap.mmap(
                -1,
                alloc_bytes,
                flags=mmap.MAP_PRIVATE | _MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Anonymous MAP_PRIVATE mmap allocation failed (%s); falling back to torch.empty.",
                exc,
            )
            use_pin = bool(pin_memory and torch.cuda.is_available())
            return (
                torch.empty((total_tokens, dim), dtype=dtype, pin_memory=use_pin),
                None,
            )

        try:
            tensor = torch.frombuffer(mm, dtype=dtype, count=numel).view(
                total_tokens, dim
            )
            base_ptr = int(tensor.data_ptr())
            if _LINUX_LIBC is not None:
                # Prevent fork() from marking pinned MAP_PRIVATE pages Copy-On-Write.
                rc = _LINUX_LIBC.madvise(
                    ctypes.c_void_p(base_ptr),
                    ctypes.c_size_t(alloc_bytes),
                    _MADV_DONTFORK,
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    if err not in (errno.EINVAL, errno.ENOSYS):
                        raise OSError(
                            err, f"madvise(MADV_DONTFORK): {os.strerror(err)}"
                        )
                if alloc_bytes >= _THP_ALIGN_BYTES:
                    _LINUX_LIBC.madvise(
                        ctypes.c_void_p(base_ptr),
                        ctypes.c_size_t(alloc_bytes),
                        _MADV_HUGEPAGE,
                    )
            buf = cls(
                mm=mm,
                tensor=tensor,
                alloc_bytes=alloc_bytes,
                pin_memory=pin_memory,
                cuda_registered=False,
            )
            buf._populate_pages()
            if pin_memory and torch.cuda.is_available():
                _cuda_host_register(tensor)
                buf._cuda_registered = True
            return tensor, buf
        except BaseException:
            tensor = None
            try:
                mm.close()
            except BufferError:
                pass
            raise

    def _populate_pages(self) -> None:
        if _LINUX_LIBC is None or self.mm is None or self.alloc_bytes <= 0:
            return
        rc = _LINUX_LIBC.madvise(
            ctypes.c_void_p(self.base_ptr),
            ctypes.c_size_t(self.alloc_bytes),
            _MADV_POPULATE_WRITE,
        )
        if rc == 0:
            return
        err = ctypes.get_errno()
        if err not in (errno.EINVAL, errno.ENOSYS):
            raise OSError(err, f"madvise(MADV_POPULATE_WRITE): {os.strerror(err)}")
        _LINUX_LIBC.madvise(
            ctypes.c_void_p(self.base_ptr),
            ctypes.c_size_t(self.alloc_bytes),
            _MADV_WILLNEED,
        )
        # Touch one byte per page on kernels < 5.14 so writable PTEs exist before cudaHostRegister.
        step = mmap.PAGESIZE
        with memoryview(self.mm) as mv:
            n = len(mv)
            batch = 16384 * step
            zeros = bytes(16384)
            for off in range(0, n, batch):
                end = min(off + batch, n)
                sl = mv[off:end:step]
                sl[:] = zeros[: len(sl)]

    @staticmethod
    def _madvise_dontneed_raw(base_ptr: int, alloc_bytes: int) -> None:
        if _LINUX_LIBC is None or base_ptr <= 0 or alloc_bytes <= 0:
            return
        rc = _LINUX_LIBC.madvise(
            ctypes.c_void_p(base_ptr),
            ctypes.c_size_t(alloc_bytes),
            _MADV_DONTNEED,
        )
        if rc != 0:
            err = ctypes.get_errno()
            logger.warning(
                "madvise(MADV_DONTNEED) failed on host embedding pool (errno=%d: %s)",
                err,
                os.strerror(err),
            )

    def release_memory_occupation(self, discard: bool = True) -> None:
        if self._closed:
            return
        if self._cuda_registered and self.tensor is not None:
            _cuda_host_unregister(self.tensor)
            self._cuda_registered = False
        if discard:
            self._madvise_dontneed_raw(self.base_ptr, self.alloc_bytes)
            self._discard_pending = False
        else:
            self._discard_pending = True
        self._released = True

    def discard_released_memory(self) -> bool:
        if self._closed or not self._discard_pending:
            return False
        self._madvise_dontneed_raw(self.base_ptr, self.alloc_bytes)
        self._discard_pending = False
        return True

    def resume_memory_occupation(self) -> None:
        if self._closed:
            raise RuntimeError("Cannot resume closed _MmapHostPoolBuffer")
        self._discard_pending = False
        if self._released:
            self._populate_pages()
            self._released = False
        if (
            self.pin_memory
            and torch.cuda.is_available()
            and not self._cuda_registered
            and self.tensor is not None
        ):
            _cuda_host_register(self.tensor)
            self._cuda_registered = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._discard_pending = False
        if self._cuda_registered and self.tensor is not None:
            try:
                _cuda_host_unregister(self.tensor)
            except Exception:
                logger.warning(
                    "Failed to unregister CUDA host pool buffer during close()",
                    exc_info=True,
                )
            self._cuda_registered = False
        self.tensor = None
        mm = self.mm
        self.mm = None
        if mm is not None:
            self._madvise_dontneed_raw(self.base_ptr, self.alloc_bytes)
            try:
                mm.close()
            except BufferError:
                pass


class EntryState(Enum):
    FILLING = auto()
    READY = auto()


@dataclass(frozen=True)
class PageRun:
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length

    def page_ids(self) -> List[int]:
        return list(range(self.start, self.end))


class RangePageAllocator:
    """Range-aware page allocator that prefers contiguous physical page runs."""

    def __init__(self, num_pages: int):
        self.free_ranges: List[Tuple[int, int]] = (
            [(0, num_pages)] if num_pages > 0 else []
        )

    def allocate(self, num_tokens: int, page_size: int) -> Optional[List[PageRun]]:
        required_pages = math.ceil(num_tokens / page_size)
        if required_pages <= 0:
            return []
        if self.free_pages < required_pages:
            return None

        for idx, (start, length) in enumerate(self.free_ranges):
            if length >= required_pages:
                run = PageRun(start, required_pages)
                if length == required_pages:
                    self.free_ranges.pop(idx)
                else:
                    self.free_ranges[idx] = (
                        start + required_pages,
                        length - required_pages,
                    )
                return [run]

        runs: List[PageRun] = []
        remaining = required_pages
        while remaining > 0 and self.free_ranges:
            start, length = self.free_ranges.pop(0)
            take = min(length, remaining)
            runs.append(PageRun(start, take))
            remaining -= take
            if take < length:
                self.free_ranges.insert(0, (start + take, length - take))

        if remaining != 0:
            self.free(runs)
            return None
        return runs

    def free(self, runs: List[PageRun]):
        if not runs:
            return
        for run in runs:
            if run.length > 0:
                self.free_ranges.append((run.start, run.length))
        self.free_ranges.sort()

        merged: List[Tuple[int, int]] = []
        for start, length in self.free_ranges:
            if not merged:
                merged.append((start, length))
                continue
            prev_start, prev_length = merged[-1]
            prev_end = prev_start + prev_length
            if prev_end >= start:
                merged[-1] = (prev_start, max(prev_end, start + length) - prev_start)
            else:
                merged.append((start, length))
        self.free_ranges = merged

    @property
    def free_pages(self) -> int:
        return sum(length for _, length in self.free_ranges)


class EvictableLRU:
    """Per-pool eviction candidate queue.

    Only entries that can be freed immediately (READY, zero read pins)
    belong in this queue.  The controller is responsible for
    adding and removing entries at the right state transitions; this
    class does not inspect entry state.
    """

    def __init__(self):
        self._lru: OrderedDict[str, float] = OrderedDict()

    def touch(self, mm_hash: str):
        """Mark as recently used (move to tail of the queue)."""
        self._lru.pop(mm_hash, None)
        self._lru[mm_hash] = time.time()

    def remove(self, mm_hash: str):
        """Remove from candidates."""
        self._lru.pop(mm_hash, None)

    def pop_oldest(self) -> Optional[str]:
        """Pop the least-recently-used candidate. Returns None if empty."""
        if not self._lru:
            return None
        mm_hash, _ = self._lru.popitem(last=False)
        return mm_hash

    def __len__(self) -> int:
        return len(self._lru)

    def __contains__(self, mm_hash: str) -> bool:
        return mm_hash in self._lru

    def keys(self):
        return self._lru.keys()


@dataclass
class EmbeddingPool:
    modality: str
    dim: int
    dtype: torch.dtype
    page_size: int
    tensor: torch.Tensor
    num_pages: int
    allocator: RangePageAllocator
    page_bytes: int
    pool_size_bytes: int
    pin_memory: bool = True
    mmap_buffer: Optional[_MmapHostPoolBuffer] = None
    registered: bool = False

    @classmethod
    def create(
        cls,
        modality: str,
        dim: int,
        pool_size_bytes: int,
        dtype: torch.dtype = torch.float32,
        pin_memory: bool = True,
    ) -> "EmbeddingPool":
        if not dim or dim <= 0:
            return cls(
                modality=modality,
                dim=0,
                dtype=dtype,
                page_size=1,
                tensor=torch.empty((0, 0), dtype=dtype),
                num_pages=0,
                allocator=RangePageAllocator(0),
                page_bytes=0,
                pool_size_bytes=pool_size_bytes,
                pin_memory=pin_memory,
                mmap_buffer=None,
                registered=False,
            )
        element_size = _dtype_element_size(dtype)
        page_size = compute_page_size(dim, element_size)
        capacity_tokens = max(0, pool_size_bytes) // (dim * element_size)
        num_pages = capacity_tokens // page_size
        total_tokens = num_pages * page_size
        tensor, mmap_buf = _MmapHostPoolBuffer.allocate(
            total_tokens=total_tokens,
            dim=dim,
            dtype=dtype,
            pin_memory=pin_memory,
        )
        page_bytes = page_size * dim * element_size
        return cls(
            modality=modality,
            dim=dim,
            dtype=dtype,
            page_size=page_size,
            tensor=tensor,
            num_pages=num_pages,
            allocator=RangePageAllocator(num_pages),
            page_bytes=page_bytes,
            pool_size_bytes=pool_size_bytes,
            pin_memory=pin_memory,
            mmap_buffer=mmap_buf,
            registered=False,
        )


@dataclass
class EmbeddingCacheEntry:
    hash: str
    modality: object
    num_tokens: int
    dim: int
    page_runs: List[PageRun]
    state: EntryState
    ref_count: int = 0
    waiting_count: int = 0

    @property
    def page_ids(self) -> List[int]:
        return [page_id for run in self.page_runs for page_id in run.page_ids()]

    def pin(self):
        self.ref_count += 1

    def unpin(self):
        if self.ref_count <= 0:
            logger.warning("unpin called with ref_count=0 for %s", self.hash)
            return
        self.ref_count -= 1

    def is_evictable(self) -> bool:
        return (
            self.state == EntryState.READY
            and self.ref_count == 0
            and self.waiting_count == 0
        )


def _build_storage_transfer_buffers(
    entry: EmbeddingCacheEntry, pool: EmbeddingPool
) -> Tuple[List[int], List[int]]:
    """Build host page-run buffers for storage GET and PUT operations."""
    if not entry.page_runs:
        return [], []

    ptrs: List[int] = []
    sizes: List[int] = []
    remaining_tokens = entry.num_tokens
    element_size = _dtype_element_size(pool.dtype)

    for run in entry.page_runs:
        if remaining_tokens <= 0:
            break
        valid_tokens = min(pool.page_size * run.length, remaining_tokens)
        ptr = pool.tensor[run.start * pool.page_size].data_ptr()
        size_bytes = valid_tokens * entry.dim * element_size
        ptrs.append(ptr)
        sizes.append(size_bytes)
        remaining_tokens -= valid_tokens
    return ptrs, sizes


def _build_host_device_transfer_plan(
    entry: EmbeddingCacheEntry,
    pool: EmbeddingPool,
    src_is_pool: bool,
    dst_token_offset: int = 0,
) -> Tuple[List[int], List[int], List[int]]:
    """Build token ranges for transferring between the host pool and device."""
    src_starts: List[int] = []
    dst_starts: List[int] = []
    lengths: List[int] = []
    copied = 0

    for run in entry.page_runs:
        valid_tokens = min(pool.page_size * run.length, entry.num_tokens - copied)
        if valid_tokens <= 0:
            break

        pool_start = run.start * pool.page_size
        if src_is_pool:
            src_starts.append(pool_start)
            dst_starts.append(dst_token_offset + copied)
        else:
            src_starts.append(copied)
            dst_starts.append(pool_start)
        lengths.append(valid_tokens)
        copied += valid_tokens

    return src_starts, dst_starts, lengths


@dataclass
class AsyncCopyHandle:
    event: object
    entry_hash: str
    device: Optional[torch.device] = None
    _src_ref: object = None

    def is_complete(self) -> bool:
        if self.event is None:
            return True
        return bool(self.event.query())

    def wait(self):
        if self.event is not None:
            self.event.synchronize()
        self._src_ref = None


class EmbeddingPrefetchOperation:
    """Groups all missing images of a request for a single batch GET."""

    def __init__(
        self,
        req_id: str,
        keys: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
        wait_hashes: Tuple[str, ...] = (),
    ):
        self.req_id = req_id
        self.keys = keys
        # Entries another request is already filling; this request waits for
        # them instead of treating them as misses and recomputing.
        self.wait_hashes = tuple(wait_hashes)
        self.ptrs = ptrs
        self.sizes = sizes
        self.is_finished = False
        self.success = False
        self.l2_missed = False
        self._lock = threading.Lock()

    def mark_done(self, success: bool):
        with self._lock:
            self.success = success
            self.is_finished = True


class EmbeddingInsertOperation:
    """Groups all newly computed images of a request for a single batch PUT."""

    def __init__(self, keys: List[str], ptrs: List[List[int]], sizes: List[List[int]]):
        self.keys = keys
        self.ptrs = ptrs
        self.sizes = sizes


class EmbeddingCacheController:
    io_thread: Optional[threading.Thread] = None
    _io_join_timeout_s: float = 2.0
    _active_storage_io: int = 0
    _memory_released: bool = False
    _destroyed: bool = False

    def __init__(
        self,
        *args,
        embedding_store: Optional[EmbeddingStore] = None,
        max_pool_size_gb=4.0,
        hidden_dims: dict = None,
        tp_rank: Optional[int] = None,
        tp_size: Optional[int] = None,
        tp_group=None,
        all_rank_get=False,
        enable_eviction: bool = True,
        max_eviction_batch: int = 100,
        dtype: torch.dtype = torch.float32,
    ):
        if args:
            if isinstance(args[0], int) and (
                len(args) >= 2 and isinstance(args[1], int)
            ):
                # Legacy positional (tp_rank, tp_size[, embedding_store, max_pool_size_gb, ...])
                tp_rank = args[0]
                tp_size = args[1]
                if len(args) >= 3:
                    embedding_store = args[2]
                if len(args) >= 4:
                    max_pool_size_gb = args[3]
                if len(args) >= 5:
                    hidden_dims = args[4]
                if len(args) >= 6:
                    tp_group = args[5]
            else:
                # Current positional (embedding_store[, max_pool_size_gb, hidden_dims, ...])
                embedding_store = args[0]
                if len(args) >= 2:
                    max_pool_size_gb = args[1]
                if len(args) >= 3:
                    hidden_dims = args[2]
                if len(args) >= 4:
                    all_rank_get = args[3]
                if len(args) >= 5:
                    enable_eviction = args[4]
                if len(args) >= 6:
                    max_eviction_batch = args[5]
                if len(args) >= 7:
                    dtype = args[6]

        if tp_size is None:
            try:
                parallel = get_parallel()
                self.tp_world_size = parallel.tp_size
                self.tp_group = (
                    tp_group
                    if tp_group is not None
                    else (
                        parallel.tp_group.cpu_group
                        if parallel.tp_group is not None
                        else None
                    )
                )
                self.tp_rank = parallel.tp_rank if tp_rank is None else tp_rank
            except Exception:
                self.tp_world_size = 1
                self.tp_group = tp_group
                self.tp_rank = 0 if tp_rank is None else tp_rank
        else:
            self.tp_world_size = tp_size
            self.tp_group = tp_group
            self.tp_rank = 0 if tp_rank is None else tp_rank

        self.all_rank_get = all_rank_get
        self.hidden_dims = hidden_dims or {}
        # Pool dtype must match the model's embedding dtype so that pool views,
        # ViT output, and the final send buffer share one dtype — assembly then
        # copies without any cast. Defaults to float32 for backward compat.
        self.dtype = dtype
        self.element_size = _dtype_element_size(self.dtype)
        self.enable_eviction = enable_eviction
        self.max_eviction_batch = max_eviction_batch

        self.embedding_store = embedding_store
        self.total_pool_size_bytes = int(max_pool_size_gb * 1024**3)
        self._memory_released = False
        self._destroyed = False
        self._io_join_timeout_s = 2.0
        self._active_storage_io = 0
        self._pending_copy_events: set[Any] = set()
        self.vision_pool, self.audio_pool = self._create_pools(
            pin_memory=torch.cuda.is_available()
        )
        self.pools = {
            "vision": self.vision_pool,
            "audio": self.audio_pool,
        }

        self.entries = {}
        # self.lock protects entries, pool allocators, entry state/pins,
        # and per-pool evictable LRUs. Do not mutate without holding self.lock.
        self.vision_pool.evictable = EvictableLRU()
        self.audio_pool.evictable = EvictableLRU()

        self.stats = {
            "total_allocated": 0,
            "total_evicted": 0,
            "eviction_count": 0,
            "allocation_failures": 0,
        }

        self._copy_streams = {}

        self.ongoing_prefetch = {}
        self.pinned_pages: int = 0
        self._waiting_refs: dict[str, int] = {}
        self._reserved_key_pages: dict[str, int] = {}
        self.prefetch_queue = Queue()
        self.insert_queue = Queue()

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.io_thread = None

        try:
            if self.embedding_store is not None:
                self._register_pool_buffer(self.vision_pool)
                self._register_pool_buffer(self.audio_pool)

            # The rank-0-only encoder path coordinates masks in MMEncoder. Creating
            # a group here would require ranks that do not own a controller to join.
            if self.all_rank_get and self.tp_world_size > 1:
                if self.tp_group is None:
                    raise ValueError("tp_group must be provided when tp_size > 1")
                from sglang.srt.distributed.parallel_state import (
                    create_custom_parallel_group,
                )

                group_ranks = torch.distributed.get_process_group_ranks(self.tp_group)
                self.prefetch_tp_group = create_custom_parallel_group(
                    group_ranks=group_ranks, backend="gloo"
                )
            else:
                self.prefetch_tp_group = None

            if self.embedding_store is not None:
                self._start_io_thread()
        except BaseException:
            self._rollback_init_pools()
            raise

    def _rollback_init_pools(self) -> None:
        self.stop_event.set()
        if isinstance(self.io_thread, threading.Thread) and self.io_thread.is_alive():
            self.io_thread.join(timeout=self._io_join_timeout_s)
        io_still_alive = (
            isinstance(self.io_thread, threading.Thread) and self.io_thread.is_alive()
        )
        store = self.embedding_store
        for pool in (self.vision_pool, self.audio_pool):
            if pool is None:
                continue
            unreg_ok = (
                False if io_still_alive else self._unregister_one_pool(store, pool)
            )
            if unreg_ok:
                pool.tensor = torch.empty((0, pool.dim), dtype=pool.dtype)
                if pool.mmap_buffer is not None:
                    pool.mmap_buffer.close()
                    pool.mmap_buffer = None
            else:
                self._retain_pool_backing(pool)

    @staticmethod
    def _retain_pool_backing(pool: EmbeddingPool) -> None:
        if pool.mmap_buffer is not None:
            if pool.mmap_buffer not in _RETAINED_HOST_POOL_BUFFERS:
                _RETAINED_HOST_POOL_BUFFERS.append(pool.mmap_buffer)
        elif pool.tensor.numel() > 0:
            if pool.tensor not in _RETAINED_HOST_POOL_BUFFERS:
                _RETAINED_HOST_POOL_BUFFERS.append(pool.tensor)

    def _unregister_one_pool(self, store: Any, pool: Optional[EmbeddingPool]) -> bool:
        if pool is None or pool.tensor.numel() == 0:
            if pool is not None:
                pool.registered = False
            return True
        if not pool.registered:
            return True
        if store is None:
            logger.error(
                "[Rank %s] Cannot unregister %s host embedding pool: store is None; "
                "retaining pool buffer to prevent RDMA UAF.",
                self.tp_rank,
                pool.modality,
            )
            self._retain_pool_backing(pool)
            return False
        if not hasattr(store, "unregister_buffer"):
            if not pool.registered:
                return True
            logger.error(
                "[Rank %s] Cannot unregister %s host embedding pool: store lacks "
                "unregister_buffer; retaining pool buffer to prevent RDMA UAF.",
                self.tp_rank,
                pool.modality,
            )
            self._retain_pool_backing(pool)
            return False
        try:
            res = store.unregister_buffer(pool.tensor)
        except Exception:
            logger.error(
                "[Rank %s] Failed to unregister %s host embedding pool buffer; "
                "retaining pool buffer and registration tracking to prevent UAF.",
                self.tp_rank,
                pool.modality,
                exc_info=True,
            )
            self._retain_pool_backing(pool)
            return False
        if res is False or (
            isinstance(res, int) and not isinstance(res, bool) and res != 0
        ):
            logger.error(
                "[Rank %s] unregister_buffer returned %r for %s host embedding pool; "
                "retaining pool buffer and registration tracking to prevent UAF.",
                self.tp_rank,
                res,
                pool.modality,
            )
            self._retain_pool_backing(pool)
            return False
        pool.registered = False
        return True

    def _start_io_thread(self):
        if (
            not isinstance(self.io_thread, threading.Thread)
            or not self.io_thread.is_alive()
        ):
            self.io_thread = threading.Thread(target=self._io_loop, daemon=True)
            self.io_thread.start()

    def _io_thread_alive(self) -> bool:
        return (
            isinstance(self.io_thread, threading.Thread) and self.io_thread.is_alive()
        )

    def attach_embedding_store(self, embedding_store: EmbeddingStore):
        """Attach a backing EmbeddingStore lazily and register local pinned pools."""
        if self._memory_released:
            self.resume_memory_occupation()
        with self.lock:
            if self.embedding_store is not None:
                return
            self.stop_event.clear()
            self.embedding_store = embedding_store
            try:
                self._register_pool_buffer(self.vision_pool)
                self._register_pool_buffer(self.audio_pool)
            except BaseException:
                self._unregister_one_pool(embedding_store, self.vision_pool)
                self._unregister_one_pool(embedding_store, self.audio_pool)
                self.embedding_store = None
                raise
            self._start_io_thread()

    def storage_io_pending(self) -> int:
        """Count prefetch/insert operations queued or in flight on the IO thread."""
        total_unfinished = 0
        for q in (self.prefetch_queue, self.insert_queue):
            if q is not None:
                total_unfinished += q.unfinished_tasks
        return max(int(self._active_storage_io), total_unfinished)

    @property
    def memory_released(self) -> bool:
        return bool(self._memory_released)

    def _is_idle_locked(self) -> bool:
        if self.ongoing_prefetch or self._waiting_refs:
            return False
        return not any(
            entry.state == EntryState.FILLING
            or entry.ref_count > 0
            or entry.waiting_count > 0
            for entry in self.entries.values()
        )

    def is_idle_for_memory_release(self) -> bool:
        """Read-only check whether the host pool has no active pins or in-flight IO."""
        if self._destroyed or self.storage_io_pending() > 0:
            return False
        with self.lock:
            return self._is_idle_locked()

    def _quiesce_io_and_cuda(self, timeout: Optional[float] = None) -> bool:
        """Stop IO worker thread and synchronize pending CUDA copy events/streams."""
        self.stop_event.set()
        wait_s = (
            float(self._io_join_timeout_s)
            if timeout is None
            else max(0.0, float(timeout))
        )
        io_thread = self.io_thread
        if isinstance(io_thread, threading.Thread):
            if io_thread is not threading.current_thread() and io_thread.is_alive():
                io_thread.join(timeout=wait_s)
            if io_thread.is_alive():
                logger.error(
                    "[Rank %s] Timed out waiting %.2fs for EmbeddingCacheController "
                    "IO thread to quiesce; retaining host pools and RDMA registrations "
                    "to prevent UAF.",
                    self.tp_rank,
                    wait_s,
                )
                for pool in (self.vision_pool, self.audio_pool):
                    if pool is not None:
                        self._retain_pool_backing(pool)
                return False
            self.io_thread = None
        else:
            if self._active_storage_io > 0:
                deadline = time.monotonic() + wait_s
                while self._active_storage_io > 0 and time.monotonic() < deadline:
                    time.sleep(0.002)
                if self._active_storage_io > 0:
                    logger.error(
                        "[Rank %s] Active storage I/O (%d) did not quiesce; "
                        "retaining host pools to prevent UAF.",
                        self.tp_rank,
                        self._active_storage_io,
                    )
                    for pool in (self.vision_pool, self.audio_pool):
                        if pool is not None:
                            self._retain_pool_backing(pool)
                    return False
            self.io_thread = None

        pending_events = list(getattr(self, "_pending_copy_events", ()))
        for ev in pending_events:
            try:
                ev.synchronize()
            except Exception:
                logger.error(
                    "[Rank %s] Failed to synchronize pending CUDA copy event; "
                    "retaining host pools to prevent DMA UAF.",
                    self.tp_rank,
                    exc_info=True,
                )
                for pool in (self.vision_pool, self.audio_pool):
                    if pool is not None:
                        self._retain_pool_backing(pool)
                return False
            if hasattr(self, "_pending_copy_events"):
                self._pending_copy_events.discard(ev)

        for dev_key, stream in list((self._copy_streams or {}).items()):
            if dev_key.startswith("cuda") and hasattr(stream, "synchronize"):
                try:
                    stream.synchronize()
                except Exception:
                    logger.error(
                        "[Rank %s] Failed to synchronize CUDA copy stream %s; "
                        "retaining host pools to prevent DMA UAF.",
                        self.tp_rank,
                        dev_key,
                        exc_info=True,
                    )
                    for pool in (self.vision_pool, self.audio_pool):
                        if pool is not None:
                            self._retain_pool_backing(pool)
                    return False
        return True

    def _detach_and_close_store(self, *, timeout: Optional[float] = None) -> bool:
        """Stop IO worker, deregister pool buffers from RDMA NIC, and close store.

        Returns True iff active I/O quiesced, all registered pool buffers cleanly
        unregistered, and the store closed without failure.
        """
        if not self._quiesce_io_and_cuda(timeout=timeout):
            return False

        with self.lock:
            store = self.embedding_store
            pools = [p for p in (self.vision_pool, self.audio_pool) if p is not None]

        if store is not None:
            all_unreg = True
            for pool in pools:
                if not self._unregister_one_pool(store, pool):
                    all_unreg = False
            if not all_unreg:
                return False
            if hasattr(store, "close"):
                try:
                    close_res = store.close()
                except Exception:
                    logger.error(
                        "[Rank %s] Failed to close embedding store; retaining host "
                        "pools to prevent RDMA UAF.",
                        self.tp_rank,
                        exc_info=True,
                    )
                    for pool in pools:
                        self._retain_pool_backing(pool)
                    return False
                if close_res is False:
                    logger.error(
                        "[Rank %s] Embedding store close() reported failure; "
                        "retaining host pools to prevent RDMA UAF.",
                        self.tp_rank,
                    )
                    for pool in pools:
                        self._retain_pool_backing(pool)
                    return False

        with self.lock:
            self.embedding_store = None
            self.entries.clear()
            self._reserved_key_pages.clear()
            self.ongoing_prefetch.clear()
            self._waiting_refs.clear()
            self.pinned_pages = 0
            for pool in self.pools.values():
                pool.allocator = RangePageAllocator(pool.num_pages)
                pool.evictable = EvictableLRU()
        return True

    def release_memory_occupation(self, discard: bool = True) -> bool:
        """Clear idle entries, detach RDMA store, and unpin/discard mmap physical pages in place."""
        if self._destroyed:
            return False
        if not self.is_idle_for_memory_release():
            return False
        # Strict ordering: ibv_dereg_mr + store.close() MUST succeed before
        # cudaHostUnregister + madvise(MADV_DONTNEED) drops physical page mappings.
        if not self._detach_and_close_store():
            return False
        for pool in self.pools.values():
            if pool.mmap_buffer is not None:
                pool.mmap_buffer.release_memory_occupation(discard=discard)
        with self.lock:
            self._memory_released = True
        return True

    def discard_released_memory(self) -> bool:
        """Drop physical pages left resident by release_memory_occupation(discard=False)."""
        discarded = False
        for pool in self.pools.values():
            if (
                pool.mmap_buffer is not None
                and pool.mmap_buffer.discard_released_memory()
            ):
                discarded = True
        return discarded

    def resume_memory_occupation(self) -> None:
        """Repopulate physical pages in place via MADV_POPULATE_WRITE and re-pin keeping pool.tensor VA."""
        if self._destroyed:
            raise RuntimeError("Cannot resume destroyed EmbeddingCacheController")
        with self.lock:
            if not self._memory_released:
                return
            for pool in self.pools.values():
                if pool.mmap_buffer is not None:
                    pool.mmap_buffer.resume_memory_occupation()
                pool.allocator = RangePageAllocator(pool.num_pages)
                pool.evictable = EvictableLRU()
            self.stop_event.clear()
            self._memory_released = False

    def close(self, timeout: Optional[float] = None) -> bool:
        """Final teardown: quiesce I/O, deregister RDMA store, unpin CUDA host buffers, and munmap pools.

        If active I/O fails to quiesce or buffer unregistration fails, retains
        backing host memory and registration tracking to prevent RDMA UAF.
        """
        if self._destroyed:
            return True
        if not self._detach_and_close_store(timeout=timeout):
            return False
        with self.lock:
            pools = list(self.pools.values())
            for pool in pools:
                pool.tensor = torch.empty((0, pool.dim), dtype=pool.dtype)
                pool.allocator = RangePageAllocator(pool.num_pages)
                pool.evictable = EvictableLRU()
            self._memory_released = True
            self._destroyed = True
        for pool in pools:
            mmap_buf = pool.mmap_buffer
            pool.mmap_buffer = None
            if mmap_buf is not None:
                mmap_buf.close()
        return True

    def _create_pools(self, pin_memory: bool) -> Tuple[EmbeddingPool, EmbeddingPool]:
        # vision pool uses IMAGE dim (IMAGE == VIDEO dim in all supported models)
        vision_dim = self.hidden_dims.get(Modality.IMAGE) or self.hidden_dims.get(
            Modality.VIDEO
        )
        audio_dim = self.hidden_dims.get(Modality.AUDIO)
        if audio_dim:
            if vision_dim:
                vision_bytes = int(self.total_pool_size_bytes * VISION_POOL_RATIO)
                audio_bytes = self.total_pool_size_bytes - vision_bytes
            else:
                vision_dim = audio_dim
                vision_bytes = 0
                audio_bytes = self.total_pool_size_bytes
        else:
            audio_dim = vision_dim
            vision_bytes = self.total_pool_size_bytes
            audio_bytes = 0
        vision_pool = EmbeddingPool.create(
            "vision", vision_dim, vision_bytes, self.dtype, pin_memory
        )
        try:
            audio_pool = EmbeddingPool.create(
                "audio", audio_dim, audio_bytes, self.dtype, pin_memory
            )
        except BaseException:
            if vision_pool.mmap_buffer is not None:
                vision_pool.tensor = torch.empty((0, vision_pool.dim), dtype=self.dtype)
                vision_pool.mmap_buffer.close()
                vision_pool.mmap_buffer = None
            raise
        return vision_pool, audio_pool

    def _register_pool_buffer(self, pool: EmbeddingPool):
        if pool.tensor.numel() == 0:
            if pool.pool_size_bytes > 0:
                logger.warning(
                    f"[Rank {self.tp_rank}] {pool.modality} embedding pool has zero pages; "
                    f"dim={pool.dim}, budget={pool.pool_size_bytes} bytes"
                )
            return
        self.embedding_store.register_buffer(pool.tensor)
        pool.registered = True
        logger.info(
            f"[Rank {self.tp_rank}] Registered {pool.modality} embedding pool: "
            f"dim={pool.dim}, pages={pool.num_pages}, "
            f"page_tokens={pool.page_size}, "
            f"capacity={pool.num_pages * pool.page_bytes / 1024**2:.2f} MB"
        )

    def _get_pool(self, modality: Modality) -> Optional[EmbeddingPool]:
        if modality == Modality.AUDIO:
            return self.audio_pool
        if modality in (Modality.IMAGE, Modality.VIDEO):
            return self.vision_pool
        return None

    # --- LRU and state helpers (caller must hold self.lock) ---

    def _lru_touch(self, mm_hash: str):
        """Mark an evictable entry as recently used in its pool's LRU."""
        entry = self.entries.get(mm_hash)
        if entry is None or not entry.is_evictable():
            return
        pool = self._get_pool(entry.modality)
        if pool is not None:
            pool.evictable.touch(mm_hash)

    def _mark_ready(self, entry: EmbeddingCacheEntry):
        """Transition a FILLING entry to READY."""
        entry.state = EntryState.READY
        pool = self._get_pool(entry.modality)
        if pool is not None and entry.is_evictable():
            pool.evictable.touch(entry.hash)

    def _pin_read(self, entry: EmbeddingCacheEntry):
        """Pin a READY entry for a read transfer."""
        if entry.ref_count == 0:
            pool = self._get_pool(entry.modality)
            if pool is not None:
                pool.evictable.remove(entry.hash)
        entry.pin()

    def _unpin_read(self, entry: EmbeddingCacheEntry):
        """Release a read transfer pin."""
        entry.unpin()
        if entry.is_evictable():
            pool = self._get_pool(entry.modality)
            if pool is not None:
                pool.evictable.touch(entry.hash)

    def _pin_waiting(self, entry: EmbeddingCacheEntry):
        """Mark an entry as waiting in prefetch buffer (non-evictable, ref_count unchanged)."""
        if entry.is_evictable():
            pool = self._get_pool(entry.modality)
            if pool is not None:
                pool.evictable.remove(entry.hash)
        entry.waiting_count += 1

    def _unpin_waiting(self, entry: EmbeddingCacheEntry):
        """Release a waiting mark; return entry to evictable slot if unused and READY."""
        if entry.waiting_count <= 0:
            return
        entry.waiting_count -= 1
        if entry.is_evictable():
            pool = self._get_pool(entry.modality)
            if pool is not None:
                pool.evictable.touch(entry.hash)

    # --- Eviction ---

    def _evict_entry(self, mm_hash: str, remove_lru: bool = True):
        """Free one entry and remove metadata.

        Caller must hold self.lock.
        """
        entry = self.entries.get(mm_hash)
        if entry is None:
            return
        pool = self._get_pool(entry.modality)
        if remove_lru and pool is not None:
            pool.evictable.remove(mm_hash)
        pool.allocator.free(entry.page_runs)
        self.stats["total_evicted"] += entry.num_tokens * entry.dim * self.element_size
        del self.entries[mm_hash]

    def _evict_for_pool(self, pool: EmbeddingPool, required_pages: int):
        """Evict oldest entries from this pool until enough pages are free.

        Caller must hold self.lock.
        """
        if pool.allocator.free_pages >= required_pages:
            return

        evicted = 0
        while pool.allocator.free_pages < required_pages:
            if evicted >= self.max_eviction_batch:
                break
            mm_hash = pool.evictable.pop_oldest()
            if mm_hash is None:
                break
            entry = self.entries.get(mm_hash)
            if entry is None:
                continue
            self._evict_entry(mm_hash, remove_lru=False)
            evicted += 1

        if evicted > 0:
            self.stats["eviction_count"] += 1
            logger.debug(
                f"[Rank {self.tp_rank}] Evicted {evicted} embeddings from "
                f"{pool.modality} pool"
            )

    def _allocate_with_eviction(
        self, pool: EmbeddingPool, num_tokens: int
    ) -> Optional[List[PageRun]]:
        """Allocate pages, evicting LRU entries from the same pool if needed.

        Caller must hold self.lock.
        """
        required_pages = math.ceil(num_tokens / pool.page_size)
        if required_pages > pool.num_pages:
            self.stats["allocation_failures"] += 1
            return None

        if self.enable_eviction:
            self._evict_for_pool(pool, required_pages)

        page_runs = pool.allocator.allocate(num_tokens, pool.page_size)
        if page_runs is not None:
            self.stats["total_allocated"] += num_tokens * pool.dim * self.element_size
        else:
            self.stats["allocation_failures"] += 1
            logger.warning(
                f"[Rank {self.tp_rank}] Cannot allocate {required_pages} pages "
                f"in {pool.modality} pool: free={pool.allocator.free_pages}"
            )
        return page_runs

    def prefetch(
        self,
        req_id: str,
        mm_hashes: List[str],
        expected_tokens: List[int],
        modality=None,
    ):
        """Issues ONE batch GET for cache-hit embeddings that are not local yet."""
        pool = self._get_pool(modality)
        if pool is None:
            logger.warning(f"prefetch: unknown modality {modality}; skipping.")
            return

        keys, all_ptrs, all_sizes = [], [], []
        wait_hashes = []

        with self.lock:
            for mm_hash, num_tokens in zip(mm_hashes, expected_tokens):
                w_cnt = self._waiting_refs.get(mm_hash, 0)
                entry = self.entries.get(mm_hash)
                if entry is not None:
                    if w_cnt > 0 and entry.waiting_count == 0:
                        if entry.is_evictable():
                            pool.evictable.remove(mm_hash)
                        entry.waiting_count = w_cnt
                    if entry.state == EntryState.READY:
                        self._lru_touch(mm_hash)
                    else:
                        wait_hashes.append(mm_hash)
                    continue

                page_runs = self._allocate_with_eviction(pool, int(num_tokens))
                if page_runs is None:
                    logger.warning(
                        f"Req {req_id}: Failed to allocate {num_tokens} tokens "
                        f"in {pool.modality} pool; falling back to encoder."
                    )
                    continue

                entry = EmbeddingCacheEntry(
                    hash=mm_hash,
                    modality=modality,
                    num_tokens=int(num_tokens),
                    dim=pool.dim,
                    page_runs=page_runs,
                    state=EntryState.FILLING,
                    waiting_count=w_cnt,
                )
                self.entries[mm_hash] = entry
                keys.append(mm_hash)
                entry_ptrs, entry_sizes = _build_storage_transfer_buffers(entry, pool)
                all_ptrs.append(entry_ptrs)
                all_sizes.append(entry_sizes)

            if not keys and not wait_hashes:
                return

            op = EmbeddingPrefetchOperation(
                req_id, keys, all_ptrs, all_sizes, wait_hashes
            )
            self.ongoing_prefetch[req_id] = op
            if not keys:
                # Only waiting on other fills: nothing to GET.
                op.mark_done(True)
                return
            logger.debug(
                f"Req {req_id}: Starting global fetch for {len(keys)} "
                f"embeddings from Mooncake."
            )
            self.prefetch_queue.put(op)

    def insert_batch(
        self,
        mm_hashes: List[str],
        modality: Modality = None,
    ):
        """Issues ONE batch PUT for embeddings already in the host pool.

        Only READY entries are pushed to Mooncake for multi-node sharing.
        If an entry was never stored (e.g. store_to_pool_async allocation failed),
        it is silently skipped.
        """
        pool = self._get_pool(modality)
        if pool is None:
            logger.warning(f"insert_batch: unknown modality {modality}; skipping.")
            return

        keys, all_ptrs, all_sizes = [], [], []
        skipped_count = 0

        with self.lock:
            for mm_hash in mm_hashes:
                entry = self.entries.get(mm_hash)
                if entry is None or entry.state != EntryState.READY:
                    skipped_count += 1
                    continue

                self._pin_read(entry)
                keys.append(mm_hash)
                entry_ptrs, entry_sizes = _build_storage_transfer_buffers(entry, pool)
                all_ptrs.append(entry_ptrs)
                all_sizes.append(entry_sizes)

            if keys:
                logger.info(
                    f"Global Cache: Inserting {len(keys)} embeddings into "
                    f"Mooncake cluster ({skipped_count} skipped)"
                )
                self.insert_queue.put(
                    EmbeddingInsertOperation(keys, all_ptrs, all_sizes)
                )

    def _finish_get(self, op: EmbeddingPrefetchOperation, results: List[bool]):
        with self.lock:
            for mm_hash, success in zip(op.keys, results):
                entry = self.entries.get(mm_hash)
                if entry is None:
                    continue
                if success:
                    if entry.state == EntryState.FILLING:
                        self._mark_ready(entry)
                else:
                    pool = self._get_pool(entry.modality)
                    pool.evictable.remove(mm_hash)
                    pool.allocator.free(entry.page_runs)
                    del self.entries[mm_hash]
        op.l2_missed = bool(op.keys) and not all(results)
        op.mark_done(all(results))

    def _finish_put(self, op: EmbeddingInsertOperation, results: List[bool]):
        with self.lock:
            for mm_hash, success in zip(op.keys, results):
                entry = self.entries.get(mm_hash)
                if entry is None:
                    continue
                if not success:
                    logger.warning(
                        f"[Rank {self.tp_rank}] Mooncake PUT failed for "
                        f"{mm_hash}; keeping local cache entry."
                    )
                self._unpin_read(entry)

    def _io_loop(self):
        """Asynchronous worker handling both Batch GET and Batch PUT."""
        while not self.stop_event.is_set():
            processed_any = False

            try:
                op = self.prefetch_queue.get_nowait()
                self._active_storage_io += 1
                try:
                    store = self.embedding_store
                    if store is None:
                        results = [False] * len(op.keys)
                    else:
                        results = store.batch_get_into_multi_buffers(
                            op.keys, op.ptrs, op.sizes
                        )
                except Exception:
                    logger.exception("Mooncake multi-buffer GET failed")
                    results = [False] * len(op.keys)
                finally:
                    self._active_storage_io = max(0, self._active_storage_io - 1)
                success_count = sum(results)
                logger.debug(
                    f"Mooncake GET Finished: Req {op.req_id}, "
                    f"Successfully fetched {success_count}/{len(op.keys)} embeddings."
                )
                self._finish_get(op, results)
                self.prefetch_queue.task_done()
                processed_any = True
            except Empty:
                pass

            try:
                op = self.insert_queue.get_nowait()
                self._active_storage_io += 1
                try:
                    store = self.embedding_store
                    if store is None:
                        results = [False] * len(op.keys)
                    else:
                        results = store.batch_put_from_multi_buffers(
                            op.keys, op.ptrs, op.sizes
                        )
                except Exception:
                    logger.exception("Mooncake multi-buffer PUT failed")
                    results = [False] * len(op.keys)
                finally:
                    self._active_storage_io = max(0, self._active_storage_io - 1)
                self._finish_put(op, results)
                logger.debug(
                    f"Mooncake PUT Finished: Stored {sum(results)}/{len(op.keys)} "
                    f"embeddings in cluster."
                )
                self.insert_queue.task_done()
                processed_any = True
            except Empty:
                pass

            if not processed_any:
                time.sleep(0.001)

    def check_prefetch_progress(self, req_id: str) -> bool:
        """TP-Group barrier: ensures all cards have the request batch ready."""
        local_ready = False
        with self.lock:
            if req_id not in self.ongoing_prefetch:
                local_ready = True
            else:
                op = self.ongoing_prefetch[req_id]
                if op.is_finished and not any(
                    self._is_filling(h) for h in op.wait_hashes
                ):
                    local_ready = True

        if self.all_rank_get and self.tp_world_size > 1:
            ready_tensor = torch.tensor(
                [1 if local_ready else 0], dtype=torch.int, device="cpu"
            )
            torch.distributed.all_reduce(
                ready_tensor,
                op=torch.distributed.ReduceOp.MIN,
                group=self.prefetch_tp_group,
            )
            local_ready = ready_tensor.item() == 1

        if local_ready:
            self.discard_prefetch(req_id)
            return True
        return False

    def discard_prefetch(self, req_id: str) -> None:
        """Drop tracking state for a finished, timed-out, or cancelled prefetch."""
        with self.lock:
            self.ongoing_prefetch.pop(req_id, None)

    def _is_filling(self, mm_hash: str) -> bool:
        """Caller holds self.lock. A failed fill removes its entry."""
        entry = self.entries.get(mm_hash)
        return entry is not None and entry.state == EntryState.FILLING

    def load_to_device_async(
        self, mm_hash: str, dst_tensor: torch.Tensor, dst_token_offset: int
    ) -> Optional[AsyncCopyHandle]:
        """Async host-pool -> device copy for a single READY entry.

        Returns an AsyncCopyHandle on success, or None if the entry is
        missing/not ready.  Pass returned handles to wait_load_to_device().
        """
        with self.lock:
            entry = self.entries.get(mm_hash)
            if entry is None:
                logger.warning(f"Hash {mm_hash} not found in local cache")
                return None
            if entry.state != EntryState.READY:
                logger.warning(f"Hash {mm_hash} is not ready; state={entry.state.name}")
                return None
            self._pin_read(entry)

        pool = self._get_pool(entry.modality)
        try:
            device = dst_tensor.device
            copy_stream = self._get_copy_stream(device)
            if device.type == "cuda":
                producer_stream = torch.cuda.current_stream(device)
                copy_stream.wait_stream(producer_stream)
                dst_tensor.record_stream(copy_stream)
            event = create_device_event(device)
            with device_stream_context(copy_stream):
                self._copy_embedding_page_runs(
                    src=pool.tensor,
                    dst=dst_tensor,
                    entry=entry,
                    pool=pool,
                    src_is_pool=True,
                    dst_token_offset=dst_token_offset,
                )
                event.record(copy_stream)
            if hasattr(self, "_pending_copy_events") and event is not None:
                with self.lock:
                    self._pending_copy_events.add(event)
            return AsyncCopyHandle(event, mm_hash, device=torch.device(device))
        except Exception:
            with self.lock:
                self._unpin_read(entry)
            raise

    def wait_load_to_device(self, handles: List[AsyncCopyHandle]):
        """Wait for async GPU copies and release pool pins."""
        for handle in handles:
            handle.wait()
            if hasattr(self, "_pending_copy_events") and handle.event is not None:
                with self.lock:
                    self._pending_copy_events.discard(handle.event)
        with self.lock:
            for handle in handles:
                entry = self.entries.get(handle.entry_hash)
                if entry is not None:
                    self._unpin_read(entry)

    def get_pool_views(
        self, mm_hashes: List[str]
    ) -> List[Optional[List[torch.Tensor]]]:
        """Return zero-copy slice lists into the host pool for READY entries.

        Each element is a list of tensor views (one per page run) or None
        if the entry is missing/not ready. The caller should flatten these
        into a single list and do one torch.cat at the end.
        Call release_pool_views() when done.
        """
        results: List[Optional[List[torch.Tensor]]] = []
        with self.lock:
            for mm_hash in mm_hashes:
                entry = self.entries.get(mm_hash)
                if entry is None or entry.state != EntryState.READY:
                    results.append(None)
                    continue
                self._pin_read(entry)
                pool = self._get_pool(entry.modality)
                slices = []
                copied = 0
                for run in entry.page_runs:
                    valid = min(pool.page_size * run.length, entry.num_tokens - copied)
                    if valid <= 0:
                        break
                    start = run.start * pool.page_size
                    slices.append(pool.tensor[start : start + valid])
                    copied += valid
                results.append(slices)
        return results

    def release_pool_views(self, mm_hashes: List[str]):
        """Release pins acquired by get_pool_views."""
        with self.lock:
            for mm_hash in mm_hashes:
                entry = self.entries.get(mm_hash)
                if entry is not None:
                    self._unpin_read(entry)

    def _get_copy_stream(self, device: torch.device):
        key = str(device)
        stream = self._copy_streams.get(key)
        if stream is None:
            stream = create_device_stream(device)
            self._copy_streams[key] = stream
        return stream

    def _copy_embedding_page_runs(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        entry: EmbeddingCacheEntry,
        pool: EmbeddingPool,
        src_is_pool: bool,
        dst_token_offset: int = 0,
    ) -> None:
        """Copy one embedding entry between its host pool and a CUDA tensor."""
        src_starts, dst_starts, lengths = _build_host_device_transfer_plan(
            entry, pool, src_is_pool, dst_token_offset
        )
        if not lengths:
            return

        has_cuda_side = src.device.type == "cuda" or dst.device.type == "cuda"
        if has_cuda_side and transfer_embedding_ranges_direct is not None:
            transfer_embedding_ranges_direct(
                src,
                dst,
                src_starts,
                dst_starts,
                lengths,
            )
            return

        for src_start, dst_start, valid_tokens in zip(src_starts, dst_starts, lengths):
            dst[dst_start : dst_start + valid_tokens].copy_(
                src[src_start : src_start + valid_tokens],
                non_blocking=True,
            )

    def has_local_embedding(self, mm_hash: str) -> bool:
        with self.lock:
            entry = self.entries.get(mm_hash)
            return entry is not None and entry.state == EntryState.READY

    def store_to_pool_async(
        self,
        mm_hashes: List[str],
        tensors: List[torch.Tensor],
        modality=None,
    ) -> List[Tuple["EmbeddingCacheEntry", "AsyncCopyHandle"]]:
        """Launch async D2H copies into host paged pool.

        Allocates pages and launches D2H copies on a side stream but does
        NOT wait for completion. Entries remain in FILLING state.

        Items that cannot be stored (FILLING conflict, allocation failure,
        dim mismatch) are silently skipped — the caller's assembly step
        falls back to the GPU tensor for those items.

        Returns: pending D2H handles; pass to wait_store_to_pool().
        """
        for tensor in tensors:
            if tensor.device.type not in ("cuda", "npu"):
                raise ValueError(
                    f"store_to_pool_async expects CUDA or NPU tensors, "
                    f"got device={tensor.device}"
                )

        pool = self._get_pool(modality)
        if pool is None:
            return []

        pending: List[Tuple[torch.Tensor, EmbeddingCacheEntry]] = []
        with self.lock:
            for mm_hash, tensor in zip(mm_hashes, tensors):
                if tensor.ndim != 2:
                    tensor = tensor.reshape(-1, tensor.shape[-1])
                num_tokens, actual_dim = int(tensor.shape[0]), int(tensor.shape[1])

                if actual_dim != pool.dim:
                    logger.warning(
                        f"[Rank {self.tp_rank}] Embedding dim mismatch for "
                        f"{mm_hash}: pool.dim={pool.dim}, tensor.dim={actual_dim}; "
                        f"skipping pool store"
                    )
                    continue

                entry = self.entries.get(mm_hash)
                if entry is not None:
                    if entry.state == EntryState.READY:
                        self._lru_touch(mm_hash)
                        continue
                    if entry.state == EntryState.FILLING:
                        continue
                    self._evict_entry(mm_hash)

                page_runs = self._allocate_with_eviction(pool, num_tokens)
                if page_runs is None:
                    continue

                entry = EmbeddingCacheEntry(
                    hash=mm_hash,
                    modality=modality,
                    num_tokens=num_tokens,
                    dim=actual_dim,
                    page_runs=page_runs,
                    state=EntryState.FILLING,
                )
                self.entries[mm_hash] = entry
                pending.append((tensor, entry))

        handles: List[Tuple[EmbeddingCacheEntry, AsyncCopyHandle]] = []
        for tensor, entry in pending:
            handle = self._copy_tensor_to_pool(tensor, entry, pool)
            handles.append((entry, handle))

        return handles

    def wait_store_to_pool(
        self,
        handles: List[Tuple["EmbeddingCacheEntry", "AsyncCopyHandle"]],
    ):
        """Wait for async D2H copies and mark entries READY."""
        completed = []
        errors = []
        for entry, handle in handles:
            try:
                handle.wait()
                if hasattr(self, "_pending_copy_events") and handle.event is not None:
                    with self.lock:
                        self._pending_copy_events.discard(handle.event)
                completed.append(True)
            except BaseException as error:
                completed.append(False)
                errors.append(error)

        with self.lock:
            for (entry, _), success in zip(handles, completed, strict=True):
                current = self.entries.get(entry.hash)
                if current is entry and current.state == EntryState.FILLING:
                    if success:
                        self._mark_ready(current)
                    else:
                        self._evict_entry(entry.hash)

        if errors:
            first_error = errors[0]
            if len(errors) > 1:
                first_error.add_note(
                    f"{len(errors) - 1} additional embedding copy operation(s) failed"
                )
            raise first_error

    def _copy_tensor_to_pool(
        self, tensor: torch.Tensor, entry: EmbeddingCacheEntry, pool: EmbeddingPool
    ) -> AsyncCopyHandle:
        """Async D2H copy of a CUDA tensor into pool pages."""
        src = tensor.detach()
        if src.ndim != 2:
            src = src.reshape(-1, src.shape[-1])
        if not src.is_contiguous():
            src = src.contiguous()

        device = src.device
        producer_stream = torch.get_device_module(device).current_stream(device)
        copy_stream = self._get_copy_stream(device)
        copy_stream.wait_stream(producer_stream)
        src.record_stream(copy_stream)
        event = create_device_event(device)
        with device_stream_context(copy_stream):
            self._copy_embedding_page_runs(
                src=src,
                dst=pool.tensor,
                entry=entry,
                pool=pool,
                src_is_pool=False,
            )
            event.record(copy_stream)
        if hasattr(self, "_pending_copy_events") and event is not None:
            with self.lock:
                self._pending_copy_events.add(event)
        return AsyncCopyHandle(
            event=event,
            entry_hash=entry.hash,
            device=torch.device(device),
            _src_ref=src,
        )

    def get_embedding_dim(self, modality=None) -> int:
        return self._get_pool(modality).dim

    def get_stats(self) -> dict:
        """Return cache statistics."""
        with self.lock:
            allocated_bytes = sum(
                sum(run.length for run in entry.page_runs)
                * self._get_pool(entry.modality).page_bytes
                for entry in self.entries.values()
            )
            free_bytes = sum(
                pool.allocator.free_pages * pool.page_bytes
                for pool in self.pools.values()
            )
            return {
                **self.stats,
                "num_cached": len(self.entries),
                "num_pinned": sum(
                    1 for entry in self.entries.values() if entry.ref_count > 0
                ),
                "allocated_mb": allocated_bytes / 1024**2,
                "free_mb": free_bytes / 1024**2,
                "total_mb": sum(
                    pool.num_pages * pool.page_bytes for pool in self.pools.values()
                )
                / 1024**2,
                "vision_free_pages": self.vision_pool.allocator.free_pages,
                "audio_free_pages": self.audio_pool.allocator.free_pages,
            }

    async def batch_is_exist(self, mm_hashes: List[str]) -> List[bool]:
        with self.lock:
            local_results = []
            for h in mm_hashes:
                entry = self.entries.get(h)
                if entry is not None and entry.state == EntryState.READY:
                    self._lru_touch(h)
                    local_results.append(True)
                else:
                    local_results.append(False)
        local_hit_count = sum(local_results)

        global_hit_count = 0
        if not all(local_results):
            missing_indices = [i for i, res in enumerate(local_results) if not res]
            missing_hashes = [mm_hashes[i] for i in missing_indices]

            global_exists = await asyncio.to_thread(
                self.embedding_store.batch_is_exist, missing_hashes
            )
            global_hit_count = sum(global_exists)

            for i, exists in zip(missing_indices, global_exists):
                local_results[i] = exists

        total = len(mm_hashes)
        miss_count = total - local_hit_count - global_hit_count
        logger.info(
            f"=== Multi-Level Cache Check === "
            f"Total: {total} | "
            f"Local Hits: {local_hit_count} | "
            f"Global Hits: {global_hit_count} | "
            f"Misses (GPU Work): {miss_count}"
        )
        return local_results

    # ------------------------------------------------------------------
    # Pull-cache window reservation, promotion, and paged slice H2D APIs
    # ------------------------------------------------------------------
    def pool_budget_pages(
        self, max_pinned_ratio: float, modality=Modality.IMAGE
    ) -> int:
        pool = self._get_pool(modality)
        if pool is None or pool.num_pages <= 0:
            return 0
        return int(pool.num_pages * max_pinned_ratio)

    def total_needed_pages(
        self, token_counts: List[int], modality=Modality.IMAGE
    ) -> int:
        if not token_counts:
            return 0
        pool = self._get_pool(modality)
        if pool is None:
            return 0
        page_sz = max(int(pool.page_size), 1)
        return sum((int(tok) + page_sz - 1) // page_sz for tok in token_counts)

    def needed_empty_pages(
        self, mm_hashes: List[str], token_counts: List[int], modality=Modality.IMAGE
    ) -> int:
        """Pages that must be claimed from empty/evictable slots (excludes active reserved/pinned keys)."""
        if not mm_hashes:
            return 0
        pool = self._get_pool(modality)
        if pool is None:
            return 0
        page_sz = max(int(pool.page_size), 1)
        needed_pages = 0
        with self.lock:
            for h, tok in zip(mm_hashes, token_counts):
                if h in self._reserved_key_pages:
                    continue
                entry = self.entries.get(h)
                if entry is not None:
                    needed_pages += sum(r.length for r in entry.page_runs)
                else:
                    needed_pages += (int(tok) + page_sz - 1) // page_sz
        return needed_pages

    def reserve_waiting_keys(
        self, mm_hashes: List[str], token_counts: List[int], modality=Modality.IMAGE
    ) -> None:
        """Transition keys from EMPTY/EVICTABLE into WAITING buffer state."""
        if not mm_hashes:
            return
        pool = self._get_pool(modality)
        if pool is None:
            return
        page_sz = max(int(pool.page_size), 1)
        with self.lock:
            for h, tok in zip(mm_hashes, token_counts):
                self._waiting_refs[h] = self._waiting_refs.get(h, 0) + 1
                entry = self.entries.get(h)
                if entry is not None:
                    self._pin_waiting(entry)
                    pages = sum(r.length for r in entry.page_runs)
                else:
                    pages = (int(tok) + page_sz - 1) // page_sz
                if h not in self._reserved_key_pages:
                    self._reserved_key_pages[h] = pages
                    self.pinned_pages += pages

    def release_waiting_keys(self, mm_hashes: List[str]) -> None:
        """Release WAITING buffer state back to EMPTY/EVICTABLE (on abort/timeout/miss)."""
        if not mm_hashes:
            return
        with self.lock:
            for h in mm_hashes:
                entry = self.entries.get(h)
                if entry is not None:
                    self._unpin_waiting(entry)
                w_cnt = self._waiting_refs.get(h, 0) - 1
                if w_cnt <= 0:
                    self._waiting_refs.pop(h, None)
                else:
                    self._waiting_refs[h] = w_cnt
                if h not in self._waiting_refs and (
                    entry is None or entry.ref_count == 0
                ):
                    pages = self._reserved_key_pages.pop(h, 0)
                    self.pinned_pages = max(0, self.pinned_pages - pages)

    def promote_waiting_to_in_use(self, mm_hashes: List[str]) -> None:
        """Atomically transition keys from WAITING to IN_USE (read-pinned) upon harvest."""
        if not mm_hashes:
            return
        with self.lock:
            for h in mm_hashes:
                entry = self.entries.get(h)
                if entry is None or entry.state != EntryState.READY:
                    raise RuntimeError(
                        f"EPD buffer entry {h} missing or unready during harvest"
                    )
            for h in mm_hashes:
                entry = self.entries[h]
                self._pin_read(entry)
                self._unpin_waiting(entry)
                w_cnt = self._waiting_refs.get(h, 0) - 1
                if w_cnt <= 0:
                    self._waiting_refs.pop(h, None)
                else:
                    self._waiting_refs[h] = w_cnt

    def unpin_read_keys(self, mm_hashes) -> None:
        """Release IN_USE read pins once forward H2D finishes."""
        if not mm_hashes:
            return
        with self.lock:
            for h in mm_hashes:
                entry = self.entries.get(h)
                if entry is not None and entry.ref_count > 0:
                    self._unpin_read(entry)
                if h not in self._waiting_refs and (
                    entry is None or entry.ref_count == 0
                ):
                    pages = self._reserved_key_pages.pop(h, 0)
                    self.pinned_pages = max(0, self.pinned_pages - pages)

    def step_active_prefetch(
        self,
        op_id: str,
        mm_hashes: List[str],
        token_counts: List[int],
        now: float,
        last_ts: float,
        retry_interval_s: float,
        max_l2_miss_attempts: int,
        l2_miss_count: int = 0,
        modality=Modality.IMAGE,
    ) -> Tuple[bool, float, int]:
        if not mm_hashes:
            return False, last_ts, l2_miss_count
        with self.lock:
            op = self.ongoing_prefetch.get(op_id)
            if op is not None:
                if not op.is_finished:
                    return True, last_ts, l2_miss_count
                self.ongoing_prefetch.pop(op_id, None)
                if op.l2_missed:
                    l2_miss_count += 1
            missing_h, missing_t = [], []
            any_filling = False
            for h, tok in zip(mm_hashes, token_counts):
                entry = self.entries.get(h)
                if entry is None:
                    missing_h.append(h)
                    missing_t.append(tok)
                elif entry.state != EntryState.READY:
                    any_filling = True
            if not missing_h:
                return any_filling, last_ts, l2_miss_count
            if l2_miss_count >= max_l2_miss_attempts:
                return True, last_ts, l2_miss_count
            if (now - last_ts) < retry_interval_s:
                return True, last_ts, l2_miss_count

        self.prefetch(op_id, missing_h, missing_t, modality)
        with self.lock:
            if op_id not in self.ongoing_prefetch:
                all_ready = not any_filling and all(
                    (e := self.entries.get(h)) is not None
                    and e.state == EntryState.READY
                    for h in mm_hashes
                )
                return (not all_ready), now, l2_miss_count
        return True, now, l2_miss_count

    def copy_entry_rows_to_gpu(
        self,
        mm_hash: str,
        row_lo: int,
        row_hi: int,
        dst: torch.Tensor,
        dst_pos: int,
        modality=Modality.IMAGE,
    ) -> None:
        if row_hi <= row_lo:
            return
        entry = self.entries.get(mm_hash)
        if entry is None:
            raise RuntimeError(
                f"EPD cache entry {mm_hash} missing while pinned for forward"
            )
        pool = self._get_pool(modality)
        if pool is None:
            raise RuntimeError(f"EPD pool missing for modality {modality}")
        cur = 0
        out_pos = dst_pos
        for run in entry.page_runs:
            run_tokens = min(pool.page_size * run.length, entry.num_tokens - cur)
            if run_tokens <= 0:
                break
            ov_lo = max(cur, row_lo)
            ov_hi = min(cur + run_tokens, row_hi)
            if ov_lo < ov_hi:
                src_off = run.start * pool.page_size + (ov_lo - cur)
                n_copy = ov_hi - ov_lo
                dst[out_pos : out_pos + n_copy].copy_(
                    pool.tensor[src_off : src_off + n_copy],
                    non_blocking=True,
                )
                out_pos += n_copy
            cur += run_tokens
            if cur >= row_hi:
                break
        if out_pos != dst_pos + (row_hi - row_lo):
            raise RuntimeError(
                f"Incomplete paged H2D copy for {mm_hash}: "
                f"copied {out_pos - dst_pos} != expected {row_hi - row_lo}"
            )

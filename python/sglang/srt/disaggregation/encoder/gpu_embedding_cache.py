from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.embedding_cache_controller import (
    EvictableLRU,
    PageRun,
    RangePageAllocator,
    _dtype_element_size,
    compute_page_size,
)
from sglang.srt.mem_cache.embedding_store import EmbeddingStore

logger = logging.getLogger(__name__)

DEFAULT_ENCODER_GPU_CACHE_MEM_FRACTION = 0.85
MAX_SAFE_ENCODER_GPU_CACHE_MEM_FRACTION = 0.90


def _normalize_device(device: object) -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    elif isinstance(device, int):
        dev = torch.device("cuda", device)
    elif isinstance(device, str) and device:
        dev = torch.device(device)
    else:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        if dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
    return dev


def resolve_encoder_gpu_pool_size_bytes(
    device: torch.device,
    max_pool_size_gb: Optional[float] = None,
) -> int:
    if max_pool_size_gb is not None:
        return max(0, int(float(max_pool_size_gb) * (1024**3)))

    if envs.SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB.is_set():
        requested = max(
            0, int(float(envs.SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB.get()) * (1024**3))
        )
        if device.type == "cuda" and torch.cuda.is_available() and requested > 0:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            max_safe = int(free_bytes * MAX_SAFE_ENCODER_GPU_CACHE_MEM_FRACTION)
            if requested > max_safe:
                clamped = max(
                    0, int(free_bytes * DEFAULT_ENCODER_GPU_CACHE_MEM_FRACTION)
                )
                logger.warning(
                    "Requested SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB (%.2f GiB) exceeds "
                    "90%% of free GPU memory (%.2f GiB) on %s; clamping to %.2f GiB.",
                    requested / (1024**3),
                    free_bytes / (1024**3),
                    device,
                    clamped / (1024**3),
                )
                return clamped
        return requested

    if device.type == "cuda" and torch.cuda.is_available():
        free_bytes, _ = torch.cuda.mem_get_info(device)
        return max(0, int(free_bytes * DEFAULT_ENCODER_GPU_CACHE_MEM_FRACTION))

    return max(
        0, int(float(envs.SGLANG_MM_GLOBAL_CACHE_POOL_SIZE_GB.get()) * (1024**3))
    )


@dataclass
class _GpuCacheEntry:
    key: str
    num_tokens: int
    page_runs: List[PageRun]
    ready: bool = False
    ref_count: int = 0
    failed: bool = False
    done_event: threading.Event = field(default_factory=threading.Event)

    def is_evictable(self) -> bool:
        return self.ready and self.ref_count == 0


@dataclass
class _StagedGpuPut:
    pooled_entries: List[Tuple[_GpuCacheEntry, bool]]
    overflow_items: List[Tuple[str, torch.Tensor]]
    inflight_entries: List[_GpuCacheEntry]
    cuda_event: Optional[torch.cuda.Event] = None


class EncoderGpuEmbeddingCache:
    """Pre-registered contiguous GPU HBM paged LRU cache for Mooncake pull-cache encoders.

    Embeddings stay in pre-registered GPU HBM pages and are pushed directly to
    Mooncake L2 via GPUDirect RDMA without host staging or double CPU buffering.
    """

    def __init__(
        self,
        embedding_store: Optional[EmbeddingStore],
        embedding_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        device: object = "cuda",
        max_pool_size_gb: Optional[float] = None,
    ) -> None:
        self.embedding_store = embedding_store
        self.dim = int(embedding_dim)
        self.dtype = dtype
        self.device = _normalize_device(device)
        self.element_size = _dtype_element_size(self.dtype)
        self.row_bytes = self.dim * self.element_size
        self.page_size = compute_page_size(self.dim, self.element_size)

        self.pool_size_bytes = resolve_encoder_gpu_pool_size_bytes(
            self.device, max_pool_size_gb=max_pool_size_gb
        )
        capacity_tokens = (
            self.pool_size_bytes // self.row_bytes if self.row_bytes > 0 else 0
        )
        self.num_pages = capacity_tokens // self.page_size if self.page_size > 0 else 0
        total_tokens = self.num_pages * self.page_size

        self.pool_tensor = torch.empty(
            (total_tokens, self.dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.allocator = RangePageAllocator(self.num_pages)
        self.evictable = EvictableLRU()
        self.entries: dict[str, _GpuCacheEntry] = {}
        self.lock = threading.Lock()
        self._pool_registered = False
        self._closed = False
        self.stats = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "overflow_puts": 0,
        }

        if self.embedding_store is not None and self.pool_tensor.numel() > 0:
            self.embedding_store.register_buffer(self.pool_tensor)
            self._pool_registered = True

        actual_gib = (total_tokens * self.row_bytes) / (1024**3)
        logger.info(
            "Encoder GPU embedding cache initialized: capacity=%.2f GiB "
            "(%d pages x %d tokens, dim=%d, dtype=%s, device=%s, registered=%s)",
            actual_gib,
            self.num_pages,
            self.page_size,
            self.dim,
            self.dtype,
            self.device,
            self._pool_registered,
        )

    def close(self) -> None:
        with self.lock:
            if getattr(self, "_closed", False):
                return
            self._closed = True
            store = self.embedding_store
            self.embedding_store = None
            pool_tensor = self.pool_tensor
            was_registered = self._pool_registered
            self._pool_registered = False
            self.entries.clear()
            self.evictable = EvictableLRU()
            self.allocator = RangePageAllocator(0)
        if store is not None:
            if (
                was_registered
                and pool_tensor.numel() > 0
                and hasattr(store, "unregister_buffer")
            ):
                try:
                    store.unregister_buffer(pool_tensor)
                except Exception:
                    logger.warning(
                        "Failed to unregister Encoder GPU embedding cache buffer",
                        exc_info=True,
                    )
            if hasattr(store, "close"):
                try:
                    store.close()
                except Exception:
                    logger.warning(
                        "Failed to close Encoder embedding store",
                        exc_info=True,
                    )
        with self.lock:
            self.pool_tensor = torch.empty(
                (0, self.dim), dtype=self.dtype, device="cpu"
            )

    def _pin_locked(self, entry: _GpuCacheEntry) -> None:
        if entry.is_evictable():
            self.evictable.remove(entry.key)
        entry.ref_count += 1

    def _unpin_locked(self, entry: _GpuCacheEntry) -> None:
        if entry.ref_count > 0:
            entry.ref_count -= 1
        if entry.is_evictable() and self.entries.get(entry.key) is entry:
            self.evictable.touch(entry.key)

    def _touch_locked(self, entry: _GpuCacheEntry) -> None:
        if entry.is_evictable():
            self.evictable.touch(entry.key)

    def touch_keys(self, keys: Iterable[str]) -> None:
        """Refresh local GPU HBM L1 LRU timestamps for keys hit in L2."""
        with self.lock:
            for key in keys:
                entry = self.entries.get(key)
                if entry is not None:
                    self._touch_locked(entry)

    def has_any_local_key(
        self,
        keys: Iterable[str],
        *,
        record_misses: bool = False,
    ) -> bool:
        """Fast check whether any key is currently resident or in-flight in L1.

        When ``record_misses=True`` and none of ``keys`` is present in L1,
        increments ``self.stats["misses"]`` by the number of probed keys under
        the same lock acquisition so callers skipping ``repush_hits_to_l2``
        preserve identical L1 miss accounting without double-counting partial
        hits (which fall through to ``repush_hits_to_l2``).
        """
        with self.lock:
            missed = 0
            for key in keys:
                if key in self.entries:
                    return True
                missed += 1
            if record_misses and missed:
                self.stats["misses"] += missed
            return False

    def _allocate_with_eviction_locked(
        self, num_tokens: int
    ) -> Optional[List[PageRun]]:
        if self.num_pages <= 0 or num_tokens <= 0:
            return None
        runs = self.allocator.allocate(num_tokens, self.page_size)
        if runs is not None:
            return runs
        required_pages = (num_tokens + self.page_size - 1) // self.page_size
        if required_pages > self.num_pages:
            return None
        while self.allocator.free_pages < required_pages:
            victim_key = self.evictable.pop_oldest()
            if victim_key is None:
                break
            victim = self.entries.get(victim_key)
            if victim is None or not victim.is_evictable():
                continue
            self.allocator.free(victim.page_runs)
            del self.entries[victim_key]
            self.stats["evictions"] += 1
        return self.allocator.allocate(num_tokens, self.page_size)

    def _build_ptrs_and_sizes(
        self, entry: _GpuCacheEntry
    ) -> Tuple[List[int], List[int]]:
        ptrs: List[int] = []
        sizes: List[int] = []
        remaining = entry.num_tokens
        base_ptr = int(self.pool_tensor.data_ptr())
        for run in entry.page_runs:
            if remaining <= 0:
                break
            valid_tokens = min(self.page_size * run.length, remaining)
            ptrs.append(base_ptr + (run.start * self.page_size) * self.row_bytes)
            sizes.append(valid_tokens * self.row_bytes)
            remaining -= valid_tokens
        return ptrs, sizes

    def _copy_into_page_runs(
        self, src: torch.Tensor, page_runs: List[PageRun], num_tokens: int
    ) -> None:
        remaining = num_tokens
        src_offset = 0
        non_blocking = src.is_cuda and self.pool_tensor.is_cuda
        for run in page_runs:
            if remaining <= 0:
                break
            valid_tokens = min(self.page_size * run.length, remaining)
            dst_start = run.start * self.page_size
            self.pool_tensor[dst_start : dst_start + valid_tokens].copy_(
                src[src_offset : src_offset + valid_tokens],
                non_blocking=non_blocking,
            )
            src_offset += valid_tokens
            remaining -= valid_tokens

    def _call_store_batch_put(
        self,
        keys: List[str],
        ptrs: List[List[int]],
        sizes: List[List[int]],
        *,
        skip_exist_check: bool = True,
    ) -> List[bool]:
        if self.embedding_store is None:
            return [False] * len(keys)
        if skip_exist_check:
            try:
                return self.embedding_store.batch_put_from_multi_buffers(
                    keys, ptrs, sizes, skip_exist_check=True
                )
            except TypeError:
                pass
        return self.embedding_store.batch_put_from_multi_buffers(keys, ptrs, sizes)

    def repush_hits_to_l2(
        self,
        l2_miss_keys: List[str],
        *,
        skip_exist_check: bool = True,
    ) -> Tuple[List[str], bool]:
        """Push local GPU HBM cache hits back into Mooncake L2 without ViT recompute."""
        if not l2_miss_keys:
            return [], True

        still_missing: List[str] = []
        ready_entries: List[_GpuCacheEntry] = []
        inflight_entries: List[_GpuCacheEntry] = []

        with self.lock:
            for key in l2_miss_keys:
                entry = self.entries.get(key)
                if entry is None:
                    self.stats["misses"] += 1
                    still_missing.append(key)
                elif entry.ready:
                    self.stats["hits"] += 1
                    self._pin_locked(entry)
                    self._touch_locked(entry)
                    ready_entries.append(entry)
                else:
                    inflight_entries.append(entry)

        repush_ok = True
        if ready_entries:
            try:
                keys = [e.key for e in ready_entries]
                all_ptrs: List[List[int]] = []
                all_sizes: List[List[int]] = []
                for e in ready_entries:
                    p, s = self._build_ptrs_and_sizes(e)
                    all_ptrs.append(p)
                    all_sizes.append(s)
                results = self._call_store_batch_put(
                    keys, all_ptrs, all_sizes, skip_exist_check=skip_exist_check
                )
                if len(results) != len(keys) or not all(results):
                    repush_ok = False
            except Exception:
                logger.exception("Failed to repush GPU HBM cache hits to Mooncake L2")
                repush_ok = False
            finally:
                with self.lock:
                    for e in ready_entries:
                        self._unpin_locked(e)

        for entry in inflight_entries:
            entry.done_event.wait()
            if entry.failed:
                still_missing.append(entry.key)

        return still_missing, repush_ok

    def stage_and_prepare_l2_put(
        self,
        keys: List[str],
        tensors: List[torch.Tensor],
    ) -> _StagedGpuPut:
        """Copy newly computed ViT slices into pre-registered GPU HBM pages on the
        caller's CUDA stream and record a completion event for RDMA PUT."""
        if not keys or not tensors:
            return _StagedGpuPut([], [], [], None)

        pooled_entries: List[Tuple[_GpuCacheEntry, bool]] = []
        copies_to_run: List[Tuple[torch.Tensor, _GpuCacheEntry]] = []
        overflow_items: List[Tuple[str, torch.Tensor]] = []
        inflight_entries: List[_GpuCacheEntry] = []
        normalized: List[Tuple[str, torch.Tensor]] = []

        for key, raw in zip(keys, tensors):
            src = raw.detach()
            if src.ndim != 2:
                src = src.reshape(-1, src.shape[-1])
            if src.dtype != self.dtype:
                src = src.to(dtype=self.dtype)
            normalized.append((key, src))

        with self.lock:
            for key, src in normalized:
                num_tokens, actual_dim = int(src.shape[0]), int(src.shape[1])
                existing = self.entries.get(key)
                if existing is not None:
                    if existing.ready:
                        self._pin_locked(existing)
                        self._touch_locked(existing)
                        pooled_entries.append((existing, False))
                        continue
                    inflight_entries.append(existing)
                    continue

                page_runs = (
                    self._allocate_with_eviction_locked(num_tokens)
                    if actual_dim == self.dim and num_tokens > 0
                    else None
                )
                if page_runs is None:
                    self.stats["overflow_puts"] += 1
                    overflow_items.append((key, src.contiguous()))
                    continue

                entry = _GpuCacheEntry(
                    key=key,
                    num_tokens=num_tokens,
                    page_runs=page_runs,
                    ready=False,
                    ref_count=1,
                )
                self.entries[key] = entry
                pooled_entries.append((entry, True))
                copies_to_run.append((src, entry))

        try:
            for src, entry in copies_to_run:
                self._copy_into_page_runs(src, entry.page_runs, entry.num_tokens)

            cuda_dev = None
            if self.pool_tensor.is_cuda and copies_to_run:
                cuda_dev = self.pool_tensor.device
            else:
                for _, t in overflow_items:
                    if t.is_cuda:
                        cuda_dev = t.device
                        break
            cuda_event = None
            if cuda_dev is not None:
                cuda_event = torch.cuda.Event()
                cuda_event.record(torch.cuda.current_stream(cuda_dev))
        except Exception:
            with self.lock:
                for entry, is_new in pooled_entries:
                    if is_new:
                        entry.failed = True
                        if self.entries.get(entry.key) is entry:
                            self.allocator.free(entry.page_runs)
                            del self.entries[entry.key]
                        entry.ref_count = 0
                        entry.done_event.set()
                    else:
                        self._unpin_locked(entry)
            raise

        return _StagedGpuPut(
            pooled_entries=pooled_entries,
            overflow_items=overflow_items,
            inflight_entries=inflight_entries,
            cuda_event=cuda_event,
        )

    def finish_staged_l2_put(
        self,
        staged: _StagedGpuPut,
        *,
        skip_exist_check: bool = True,
    ) -> bool:
        """Wait for the producer CUDA event and issue GPUDirect RDMA PUT to Mooncake L2."""
        if (
            not staged.pooled_entries
            and not staged.overflow_items
            and not staged.inflight_entries
        ):
            return True

        if staged.cuda_event is not None:
            staged.cuda_event.synchronize()

        put_keys: List[str] = []
        all_ptrs: List[List[int]] = []
        all_sizes: List[List[int]] = []
        registered_overflow: List[torch.Tensor] = []
        registered_ptrs: set[int] = set()
        put_results: List[bool] = []
        put_ok = True

        try:
            for entry, _ in staged.pooled_entries:
                p, s = self._build_ptrs_and_sizes(entry)
                put_keys.append(entry.key)
                all_ptrs.append(p)
                all_sizes.append(s)

            for key, tensor in staged.overflow_items:
                ptr = int(tensor.data_ptr())
                nbytes = int(tensor.numel() * tensor.element_size())
                if (
                    self.embedding_store is not None
                    and nbytes > 0
                    and ptr not in registered_ptrs
                ):
                    self.embedding_store.register_buffer(tensor)
                    registered_overflow.append(tensor)
                    registered_ptrs.add(ptr)
                put_keys.append(key)
                all_ptrs.append([ptr])
                all_sizes.append([nbytes])

            if put_keys:
                put_results = self._call_store_batch_put(
                    put_keys, all_ptrs, all_sizes, skip_exist_check=skip_exist_check
                )
                if len(put_results) != len(put_keys) or not all(put_results):
                    put_ok = False
        except Exception:
            logger.exception("Failed to finish GPUDirect PUT to Mooncake L2")
            put_ok = False
            put_results = [False] * len(put_keys)
        finally:
            for tensor in registered_overflow:
                try:
                    self.embedding_store.unregister_buffer(tensor)
                except Exception:
                    logger.warning(
                        "Failed to unregister overflow embedding buffer ptr=%#x",
                        int(tensor.data_ptr()),
                        exc_info=True,
                    )
            with self.lock:
                for idx, (entry, is_new) in enumerate(staged.pooled_entries):
                    item_ok = put_results[idx] if idx < len(put_results) else False
                    if is_new:
                        # GPU copy already synchronized above; keep valid local HBM
                        # entry cached even if remote L2 PUT reported an error.
                        entry.ready = True
                        entry.failed = not item_ok
                        self._unpin_locked(entry)
                        entry.done_event.set()
                    else:
                        self._unpin_locked(entry)

        for entry in staged.inflight_entries:
            entry.done_event.wait()
            if entry.failed:
                put_ok = False

        return put_ok

    def store_and_put_batch(
        self,
        keys: List[str],
        tensors: List[torch.Tensor],
        *,
        skip_exist_check: bool = True,
    ) -> bool:
        """Synchronous helper to stage tensors into the pool and finish L2 PUT."""
        staged = self.stage_and_prepare_l2_put(keys, tensors)
        return self.finish_staged_l2_put(staged, skip_exist_check=skip_exist_check)

"""Bounded CPU storage and single-flight coordination for MM preprocessing.

Model processors store prompt-independent ``MediaArtifact`` values here. This
module knows nothing about a model or media format: it provides byte-accounted
LRU storage and ensures concurrent misses for one key share one computation.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import ctypes
import dataclasses
import sys
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Generic,
    Optional,
    Protocol,
    TypeVar,
    runtime_checkable,
)

import msgspec
import numpy as np
import torch
from PIL import Image

K = TypeVar("K")
V = TypeVar("V")
_USE_RESULT = object()

# Retain an item computed after its key was seen before, or one whose request
# carries another item the cache has seen: a conversation resending its history.
ADMIT_ON_REUSE = "reuse"
# Retain every computed item.
ADMIT_ALL = "all"
CACHE_ADMISSION_POLICIES = (ADMIT_ON_REUSE, ADMIT_ALL)
# cap one cached video at half the budget so a giant clip cannot wipe live entries
VIDEO_CACHE_MAX_ENTRY_FRACTION = 0.5
_TRIM_THRESHOLD_BYTES = 256 * 1024 * 1024
_TRIM_LOCK = threading.Lock()
_MALLOC_TRIM: Optional[Callable[[int], int]] = None
if sys.platform == "linux":
    try:
        _libc = ctypes.CDLL("libc.so.6")
        _malloc_trim = _libc.malloc_trim
        _malloc_trim.argtypes = [ctypes.c_size_t]
        _malloc_trim.restype = ctypes.c_int
        _MALLOC_TRIM = _malloc_trim
    except (OSError, AttributeError):
        _MALLOC_TRIM = None


def _trim_host_heap(*, blocking: bool = False) -> None:
    """return freed multi-arena glibc heap pages to the os"""
    if _MALLOC_TRIM is None:
        return
    if not _TRIM_LOCK.acquire(blocking=blocking):
        return
    try:
        _MALLOC_TRIM(0)
    finally:
        _TRIM_LOCK.release()


@dataclass(frozen=True)
class CacheLookup(Generic[V]):
    """A resolved value returned immediately or after shared computation."""

    value: V
    hit: bool
    joined: bool = False


@dataclass(frozen=True)
class CacheMiss(Generic[K, V]):
    """Handle for one in-flight cache miss.

    Exactly one handle has ``should_compute=True`` and must publish the result.
    Other handles for the same key wait on the shared ``future``.
    """

    key: K
    future: concurrent.futures.Future[V]
    generation: int
    should_compute: bool
    evicted: Optional[V] = None
    seen_before: bool = False


class MissAbandoned(RuntimeError):
    """The computing caller gave up on a miss because another key failed.

    The key itself may be fine, so a waiter can claim it again. It carries no
    cause, so a waiter does not keep the failed caller's inputs alive.
    """


@dataclass
class _Entry(Generic[V]):
    value: V
    size_bytes: int


@runtime_checkable
class CacheSizeProvider(Protocol):
    """Explicitly expose the owned values that count against a cache budget."""

    def cache_size_items(self) -> Sequence[Any]: ...


@runtime_checkable
class _FeatureArtifact(Protocol):
    feature: Any


def _extract_feature_tensor(value: Any) -> Optional[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return value
    if isinstance(value, _FeatureArtifact) and isinstance(value.feature, torch.Tensor):
        return value.feature
    return None


def _replace_feature_tensor_value(value: Any, new_tensor: torch.Tensor) -> Any:
    if isinstance(value, torch.Tensor):
        return new_tensor
    if isinstance(value, msgspec.Struct):
        return msgspec.structs.replace(value, feature=new_tensor)
    if dataclasses.is_dataclass(value):
        return dataclasses.replace(value, feature=new_tensor)
    return value


def estimate_cache_size_bytes(value: Any) -> Optional[int]:
    """Estimate owned CPU bytes, returning None for GPU-backed artifacts."""
    seen: set[int] = set()

    def visit(item: Any) -> Optional[int]:
        if item is None or isinstance(item, (bool, int, float)):
            return sys.getsizeof(item)
        item_id = id(item)
        if item_id in seen:
            return 0
        seen.add(item_id)

        if isinstance(item, torch.Tensor):
            if item.device.type != "cpu":
                return None
            return item.untyped_storage().nbytes()
        if isinstance(item, np.ndarray):
            return int(item.nbytes)
        if isinstance(item, Image.Image):
            return len(item.tobytes())
        if isinstance(item, (bytes, bytearray, memoryview)):
            return len(item)
        if isinstance(item, str):
            return len(item.encode())
        if isinstance(item, CacheSizeProvider):
            return visit(item.cache_size_items())
        if isinstance(item, Mapping):
            total = 0
            for key, child in item.items():
                key_size = visit(key)
                child_size = visit(child)
                if key_size is None or child_size is None:
                    return None
                total += key_size + child_size
            return total
        if isinstance(item, (list, tuple, set)):
            total = 0
            for child in item:
                child_size = visit(child)
                if child_size is None:
                    return None
                total += child_size
            return total
        return sys.getsizeof(item)

    return visit(value)


class MultimodalPreprocessCache(Generic[K, V]):
    """Thread-safe CPU LRU with per-key async single-flight.

    ``max_size_bytes`` and ``max_entries`` bound retained values. In-flight
    computations are tracked separately and are not part of the LRU budget.
    ``clear()`` invalidates cache writes from old computations so a flush cannot
    be undone by work that started before it.

    ``admission`` decides which computed values are retained (``admits``). The
    reuse policy remembers the last ``max_entries`` keys it saw, without values.
    """

    def __init__(
        self,
        max_size_bytes: int,
        max_entries: int = 8192,
        *,
        admission: str = ADMIT_ON_REUSE,
    ):
        if max_size_bytes < 0:
            raise ValueError("max_size_bytes must be non-negative")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if admission not in CACHE_ADMISSION_POLICIES:
            raise ValueError(
                f"admission must be one of {CACHE_ADMISSION_POLICIES}, got {admission!r}"
            )
        self.max_size_bytes = max_size_bytes
        self.max_entries = max_entries
        self.admission = admission
        self._entries: OrderedDict[K, _Entry[V]] = OrderedDict()
        self._seen: OrderedDict[K, None] = OrderedDict()
        self._inflight: dict[K, tuple[concurrent.futures.Future[V], int]] = {}
        self._background_tasks: set[asyncio.Task] = set()
        self._tensor_keys: dict[int, set[K]] = {}
        self._clear_hooks: list[Callable[[], None]] = []
        self._lock = threading.Lock()
        self._generation = 0
        self._bytes_since_trim = 0
        self.current_size_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.singleflight_joins = 0
        self.declined = 0

    @property
    def enabled(self) -> bool:
        """Whether values can be retained; zero bytes is the cache kill switch."""
        return self.max_size_bytes > 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: K) -> bool:
        with self._lock:
            return key in self._entries

    def get(self, key: K) -> Optional[V]:
        """Read and touch an LRU entry, recording a hit or miss."""
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return entry.value

    def _index_feature_tensor_locked(self, key: K, value: V) -> None:
        if (tensor := _extract_feature_tensor(value)) is not None:
            self._tensor_keys.setdefault(id(tensor), set()).add(key)

    def _unindex_feature_tensor_locked(self, key: K, value: V) -> None:
        if (tensor := _extract_feature_tensor(value)) is None:
            return
        tid = id(tensor)
        if (keys := self._tensor_keys.get(tid)) is not None:
            keys.discard(key)
            if not keys:
                del self._tensor_keys[tid]

    def register_clear_hook(self, hook: Callable[[], None]) -> None:
        """run hook outside the cache lock whenever clear() resets the cache"""
        with self._lock:
            self._clear_hooks.append(hook)

    def replace_feature_tensor(
        self, old_tensor: torch.Tensor, new_tensor: torch.Tensor
    ) -> bool:
        """swap a retained CPU feature tensor in place without duplicating storage"""
        if old_tensor is new_tensor:
            return False
        should_trim = False
        with self._lock:
            keys = self._tensor_keys.pop(id(old_tensor), None)
            if not keys:
                return False
            swapped, reclaimed = False, 0
            old_bytes = old_tensor.untyped_storage().nbytes()
            remaining = set(keys)
            try:
                for key in keys:
                    entry = self._entries.get(key)
                    if (
                        entry is None
                        or _extract_feature_tensor(entry.value) is not old_tensor
                    ):
                        remaining.discard(key)
                        continue
                    updated = _replace_feature_tensor_value(entry.value, new_tensor)
                    if updated is entry.value:
                        continue
                    entry.value = updated
                    remaining.discard(key)
                    self._index_feature_tensor_locked(key, updated)
                    reclaimed += old_bytes
                    swapped = True
            finally:
                entry = None
                if remaining:
                    self._tensor_keys.setdefault(id(old_tensor), set()).update(
                        remaining
                    )
            if swapped and reclaimed > 0:
                self._bytes_since_trim += reclaimed
                if self._bytes_since_trim >= _TRIM_THRESHOLD_BYTES:
                    self._bytes_since_trim = 0
                    should_trim = True
        if should_trim:
            _trim_host_heap(blocking=False)
        return swapped

    def evict_feature_tensor(self, tensor: torch.Tensor) -> bool:
        """drop cached entries still backed by tensor so its storage can be freed"""
        should_trim = False
        with self._lock:
            keys = self._tensor_keys.pop(id(tensor), None)
            if not keys:
                return False
            evicted, reclaimed = False, 0
            for key in keys:
                entry = self._entries.get(key)
                if entry is None or _extract_feature_tensor(entry.value) is not tensor:
                    continue
                self._entries.pop(key)
                self.current_size_bytes -= entry.size_bytes
                self.evictions += 1
                reclaimed += entry.size_bytes
                evicted = True
            entry = None
            if evicted and reclaimed > 0:
                self._bytes_since_trim += reclaimed
                if self._bytes_since_trim >= _TRIM_THRESHOLD_BYTES:
                    self._bytes_since_trim = 0
                    should_trim = True
        if should_trim:
            _trim_host_heap(blocking=False)
        return evicted

    def demote_feature_tensor(self, shm_tensor: torch.Tensor) -> bool:
        """move a shared-memory feature back to host heap before unlinking its file"""
        with self._lock:
            if id(shm_tensor) not in self._tensor_keys:
                return False
        try:
            cloned = shm_tensor.clone()
            return self.replace_feature_tensor(shm_tensor, cloned)
        except Exception:
            self.evict_feature_tensor(shm_tensor)
            raise

    def get_if_present(
        self,
        key: K,
        predicate: Callable[[V], bool],
        *,
        evict_on_reject: bool = False,
    ) -> Optional[V]:
        """Use a compatible entry without recording an absent speculative miss.

        The predicate runs while holding the cache lock, so a caller cannot use
        an entry that another thread replaces between validation and lookup.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            if not predicate(entry.value):
                if evict_on_reject:
                    self._entries.pop(key)
                    self._unindex_feature_tensor_locked(key, entry.value)
                    self.current_size_bytes -= entry.size_bytes
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return entry.value

    def _insert_entry_locked(
        self,
        key: K,
        value: V,
        size_bytes: int,
        *,
        generation: Optional[int],
    ) -> Optional[bool]:
        """Insert under the lock so replaced/evicted entries drop before trimming."""
        with self._lock:
            # A pre-flush computation may finish, but it must not repopulate the
            # new cache generation.
            if generation is not None and generation != self._generation:
                return None
            reclaimed_bytes = 0
            old = self._entries.pop(key, None)
            if old is not None:
                self._unindex_feature_tensor_locked(key, old.value)
                self.current_size_bytes -= old.size_bytes
                reclaimed_bytes += old.size_bytes
            while self._entries and (
                self.current_size_bytes + size_bytes > self.max_size_bytes
                or len(self._entries) >= self.max_entries
            ):
                evicted_key, evicted = self._entries.popitem(last=False)
                self._unindex_feature_tensor_locked(evicted_key, evicted.value)
                self.current_size_bytes -= evicted.size_bytes
                reclaimed_bytes += evicted.size_bytes
                self.evictions += 1
            self._entries[key] = _Entry(value=value, size_bytes=size_bytes)
            self._index_feature_tensor_locked(key, value)
            self.current_size_bytes += size_bytes
            self._bytes_since_trim += reclaimed_bytes + size_bytes
            if self._bytes_since_trim >= _TRIM_THRESHOLD_BYTES:
                self._bytes_since_trim = 0
                return True
            return False

    def __setitem__(self, key: K, value: V) -> None:
        self.put(key, value)

    def put(
        self,
        key: K,
        value: V,
        size_bytes: Optional[int] = None,
        *,
        _generation: Optional[int] = None,
        max_entry_bytes: Optional[int] = None,
    ) -> bool:
        """Insert a value if it is CPU-sizeable and fits the configured budget.

        With automatic sizing, returns ``False`` when caching is disabled, the
        value contains a GPU tensor, the value is too large, or its generation
        predates ``clear()``. ``max_entry_bytes`` caps one entry before eviction
        so an oversized item cannot wipe live cache entries.
        """
        if not self.enabled:
            return False
        if size_bytes is None:
            size_bytes = estimate_cache_size_bytes(value)
        entry_limit = (
            self.max_size_bytes
            if max_entry_bytes is None
            else min(self.max_size_bytes, max(0, max_entry_bytes))
        )
        if size_bytes is None or size_bytes < 0 or size_bytes > entry_limit:
            return False

        should_trim = self._insert_entry_locked(
            key, value, size_bytes, generation=_generation
        )
        if should_trim is None:
            return False
        if should_trim:
            _trim_host_heap(blocking=False)
        return True

    def _record_seen_locked(self, key: K) -> bool:
        if not self.enabled or self.admission != ADMIT_ON_REUSE:
            return False
        if key in self._seen:
            self._seen.move_to_end(key)
            return True
        self._seen[key] = None
        if len(self._seen) > self.max_entries:
            self._seen.popitem(last=False)
        return False

    def note_seen(self, key: K, *, generation: Optional[int] = None) -> bool:
        """Record a key computed by a request; return whether it was seen before.

        When ``generation`` is provided and predates ``clear()``, the stale
        probe leaves ``_seen`` untouched and returns ``False``.
        """
        if not self.enabled or self.admission != ADMIT_ON_REUSE:
            return False
        with self._lock:
            if generation is not None and generation != self._generation:
                return False
            return self._record_seen_locked(key)

    def admits(self, *, seen_before: bool, request_seen_any: bool) -> bool:
        """Whether to retain a computed value, under the admission policy.

        ``request_seen_any``: another input of the same request hit the cache or
        was seen before.
        """
        if not self.enabled:
            return False
        admitted = self.admission == ADMIT_ALL or seen_before or request_seen_any
        if not admitted:
            with self._lock:
                self.declined += 1
        return admitted

    def pop(self, key: K) -> Optional[V]:
        """Remove and return one entry without changing hit/miss counters."""
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return None
            self._unindex_feature_tensor_locked(key, entry.value)
            self.current_size_bytes -= entry.size_bytes
            return entry.value

    def clear(self) -> None:
        """Drop values and prevent older in-flight work from repopulating them."""
        with self._lock:
            cleared_bytes = self.current_size_bytes
            self._entries.clear()
            self._seen.clear()
            self._tensor_keys.clear()
            self.current_size_bytes = 0
            self._bytes_since_trim = 0
            # Let active requests finish, but prevent work started before this
            # flush from repopulating the cache afterwards.
            self._generation += 1
            clear_hooks = list(self._clear_hooks)
        for hook in clear_hooks:
            hook()
        if cleared_bytes > 0:
            _trim_host_heap(blocking=True)

    async def get_or_compute(
        self,
        key: K,
        compute: Callable[[], Awaitable[V]],
        *,
        size_bytes: Optional[Callable[[V], Optional[int]]] = None,
    ) -> CacheLookup[V]:
        """Return a cached value or share one async computation for ``key``.

        Cancellation affects only the caller that is awaiting the result. The
        shared computation remains alive for other callers.
        """
        if not self.enabled:
            return CacheLookup(await compute(), hit=False)

        cached = self.get(key)
        if cached is not None:
            return CacheLookup(cached, hit=True)

        with self._lock:
            inflight = self._inflight.get(key)
            if inflight is None or inflight[1] != self._generation:
                future = concurrent.futures.Future()
                generation = self._generation
                self._inflight[key] = (future, generation)
                should_compute = True
            else:
                future, generation = inflight
                self.singleflight_joins += 1
                should_compute = False

        if should_compute:
            self.create_background_task(
                self._compute_shared_value(
                    key, future, generation, compute, size_bytes=size_bytes
                )
            )

        # The cache owns the shared computation. Cancelling either its first
        # computing caller or a later waiter ends only that caller's local await.
        value = await asyncio.shield(asyncio.wrap_future(future))
        return CacheLookup(value, hit=False, joined=not should_compute)

    async def _compute_shared_value(
        self,
        key: K,
        future: concurrent.futures.Future[V],
        generation: int,
        compute: Callable[[], Awaitable[V]],
        *,
        size_bytes: Optional[Callable[[V], Optional[int]]],
    ) -> None:
        """Compute once, cache the result, and wake every caller for this key."""
        try:
            value = await compute()
            measured = size_bytes(value) if size_bytes is not None else None
            self.put(key, value, measured, _generation=generation)
            future.set_result(value)
        except BaseException as exc:
            future.set_exception(exc)
            # Retrieve the exception locally when no waiter joined, avoiding a
            # noisy "Future exception was never retrieved" warning.
            future.exception()
        finally:
            with self._lock:
                if self._inflight.get(key) == (future, generation):
                    self._inflight.pop(key, None)

    def _background_task_done(self, task: asyncio.Task) -> None:
        with self._lock:
            self._background_tasks.discard(task)
        try:
            task.exception()
        except asyncio.CancelledError:
            pass

    def create_background_task(self, awaitable: Awaitable[Any]) -> asyncio.Task:
        """Keep shared cache work alive independently of one caller task."""
        task = asyncio.create_task(awaitable)
        with self._lock:
            self._background_tasks.add(task)
        task.add_done_callback(self._background_task_done)
        return task

    def lookup_or_claim_many(
        self,
        keys: list[K],
        *,
        predicate: Optional[Callable[[K, V], bool]] = None,
        abandoned_generation: Optional[int] = None,
        join: bool = True,
        record_seen: bool = False,
    ) -> list[CacheLookup[V] | CacheMiss[K, V]]:
        """Return hits and single-flight miss handles in input-key order.

        For each missing key, one result has ``should_compute=True``. Repeated
        keys or concurrent callers receive handles with ``should_compute=False``
        and should call ``wait_for_miss`` instead of recomputing the value.

        A caller claiming keys again after their owner abandoned them passes the
        generation of those claims as ``abandoned_generation``. Once ``clear()``
        has moved past it, every key is returned as a private miss of that
        generation, so the result is not cached. With ``join=False``, a key
        that another caller is computing is returned as a private miss instead
        of a handle to wait on.
        """
        results: list[CacheLookup[V] | CacheMiss[K, V]] = []
        with self._lock:
            if (
                abandoned_generation is not None
                and abandoned_generation != self._generation
            ):
                return [
                    CacheMiss(
                        key,
                        concurrent.futures.Future(),
                        abandoned_generation,
                        should_compute=True,
                    )
                    for key in keys
                ]
            for key in keys:
                if not self.enabled:
                    future: concurrent.futures.Future[V] = concurrent.futures.Future()
                    results.append(
                        CacheMiss(key, future, self._generation, should_compute=True)
                    )
                    continue

                rejected = None
                entry = self._entries.get(key)
                if entry is not None and (
                    predicate is None or predicate(key, entry.value)
                ):
                    self._entries.move_to_end(key)
                    self.hits += 1
                    results.append(CacheLookup(entry.value, hit=True))
                    continue
                if entry is not None:
                    self._entries.pop(key)
                    self._unindex_feature_tensor_locked(key, entry.value)
                    self.current_size_bytes -= entry.size_bytes
                    rejected = entry.value

                self.misses += 1
                seen_before = self._record_seen_locked(key) if record_seen else False
                inflight = self._inflight.get(key)
                if inflight is None or inflight[1] != self._generation:
                    future: concurrent.futures.Future[V] = concurrent.futures.Future()
                    generation = self._generation
                    self._inflight[key] = (future, generation)
                    results.append(
                        CacheMiss(
                            key,
                            future,
                            generation,
                            should_compute=True,
                            evicted=rejected,
                            seen_before=seen_before,
                        )
                    )
                elif not join:
                    future: concurrent.futures.Future[V] = concurrent.futures.Future()
                    results.append(
                        CacheMiss(
                            key,
                            future,
                            self._generation,
                            should_compute=True,
                            evicted=rejected,
                            seen_before=seen_before,
                        )
                    )
                else:
                    future, generation = inflight
                    self.singleflight_joins += 1
                    results.append(
                        CacheMiss(
                            key,
                            future,
                            generation,
                            should_compute=False,
                            seen_before=seen_before,
                        )
                    )
        return results

    def complete_miss(
        self,
        miss: CacheMiss[K, V],
        value: V,
        *,
        cache_value: V | object = _USE_RESULT,
        size_bytes: Optional[int] = None,
        retain: bool = True,
        max_entry_bytes: Optional[int] = None,
    ) -> None:
        """Publish a computed miss to waiters and optionally retain a copy.

        ``value`` is returned to current waiters. ``cache_value`` may be a
        smaller representation retained for future requests.
        """
        if not miss.should_compute:
            raise ValueError("Only the caller computing a cache miss can complete it")
        if retain:
            self.put(
                miss.key,
                value if cache_value is _USE_RESULT else cache_value,
                size_bytes,
                _generation=miss.generation,
                max_entry_bytes=max_entry_bytes,
            )
        miss.future.set_result(value)
        with self._lock:
            if self._inflight.get(miss.key) == (
                miss.future,
                miss.generation,
            ):
                self._inflight.pop(miss.key, None)

    def fail_miss(self, miss: CacheMiss[K, V], error: BaseException) -> None:
        """Publish a computation failure to every waiter for this miss."""
        if not miss.should_compute:
            raise ValueError("Only the caller computing a cache miss can fail it")
        miss.future.set_exception(error)
        miss.future.exception()
        with self._lock:
            if self._inflight.get(miss.key) == (
                miss.future,
                miss.generation,
            ):
                self._inflight.pop(miss.key, None)

    def abandon_miss(self, miss: CacheMiss[K, V]) -> None:
        """Release a claim whose computation stopped because another key failed."""
        self.fail_miss(
            miss, MissAbandoned("Preprocessing stopped because another input failed")
        )

    async def wait_for_miss(self, miss: CacheMiss[K, V]) -> V:
        """Wait for another caller's computation without cancelling it.

        Raises ``MissAbandoned`` when that caller gave up because another key
        failed; the key is no longer in flight and can be claimed again.
        """
        return await asyncio.shield(asyncio.wrap_future(miss.future))

    def stats(self) -> dict[str, int]:
        """Return a lock-consistent snapshot of cache and single-flight state."""
        with self._lock:
            return {
                "entries": len(self._entries),
                "size_bytes": self.current_size_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "singleflight_joins": self.singleflight_joins,
                "declined": self.declined,
                "seen": len(self._seen),
                "inflight": len(self._inflight),
            }

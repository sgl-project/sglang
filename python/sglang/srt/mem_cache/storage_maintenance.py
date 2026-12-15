"""Background maintenance of pages in the HiCache storage tier (L3).

``StorageMaintenance`` touches stored pages off the scheduler thread: one
daemon thread per cache drains a bounded queue and calls the backend's
``batch_touch_v2``. A full queue drops the touch and counts it; a dropped touch
leaves the pages' lease as it was, so it changes what a lookup returns only by
a later miss.

``StorageTouchOnHit`` (SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL) touches the
stored copy of a prefix the device tier serves. A device hit never reaches storage,
so a backend that evicts by last access (Mooncake leases) would otherwise age
a live prefix's stored copy like dead data and evict it first once its pool
is full. Each tree node is touched at most once per interval.

Decisions read only tree state and the clock; the touch is per rank (every
rank touches its own rank-suffixed objects), so ranks need not agree on it.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        NodeId,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


class StorageMaintenance:
    """Asynchronous page touch against the attached storage backend."""

    QUEUE_LIMIT = 4096
    # Same bound as the stop of the HiCache storage workers.
    PAUSE_TIMEOUT_S = 60.0
    LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        backend_fn: Callable[[], Optional[HiCacheStorage]],
        *,
        synchronous: bool = False,
    ):
        # The backend is resolved per operation: storage can be attached and
        # detached at runtime.
        self._backend_fn = backend_fn
        self._synchronous = synchronous
        self._queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_LIMIT)
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()
        # Held while an operation runs, so pause() can wait for it; an operation
        # queued before the last pause() is skipped.
        self._apply_lock = threading.Lock()
        self._generation = 0
        self._paused = False
        self._warned = False
        self._last_log = time.monotonic()
        self.stats = {
            "touch_ops": 0,
            "touch_pages": 0,
            "touch_misses": 0,
            "dropped": 0,
            "errors": 0,
        }
        # (op, pool) -> [ops, submitted pages, misses]
        self.pool_stats: dict[tuple[str, str], list[int]] = {}

    def supports_touch(self) -> bool:
        """Whether the attached backend can touch pages; warns once when not."""
        backend = self._backend_fn()
        if backend is None:
            return False
        supported = backend.supports_batch_touch()
        if not supported and not self._warned:
            self._warned = True
            logger.warning(
                "HiCache storage backend %s cannot touch pages; skipping it.",
                type(backend).__name__,
            )
        return supported

    def touch(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        pages = list(page_hashes)
        if not pages or self._paused or not self.supports_touch():
            return
        if self._synchronous:
            self._apply(pool, pages)
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait((self._generation, pool, pages))
        except queue.Full:
            self.stats["dropped"] += 1

    def _ensure_thread(self) -> None:
        if self._thread is not None:
            return
        with self._thread_lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="hicache-storage-maintenance", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            generation, pool, pages = self._queue.get()
            with self._apply_lock:
                if generation == self._generation:
                    self._apply(pool, pages)
            self._maybe_log()

    def pause(self) -> bool:
        """Before the backend is closed or replaced: stop taking operations,
        then drop_pending()."""
        self._paused = True
        return self.drop_pending()

    def drop_pending(self) -> bool:
        """Drop the queued operations and wait for the running one. False when
        it is still running after PAUSE_TIMEOUT_S."""
        self._generation += 1
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if not self._apply_lock.acquire(timeout=self.PAUSE_TIMEOUT_S):
            logger.warning(
                "HiCache storage maintenance: a backend call is still running "
                "after %.0f s",
                self.PAUSE_TIMEOUT_S,
            )
            return False
        self._apply_lock.release()
        return True

    def resume(self) -> None:
        self._paused = False

    def _apply(self, pool: PoolName, pages: list[str]) -> None:
        backend = self._backend_fn()
        if backend is None:
            return
        if pool == PoolName.KV:
            transfers, include_kv = None, True
        else:
            transfers, include_kv = [PoolTransfer(name=pool)], False
        try:
            misses = backend.batch_touch_v2(pages, transfers, include_kv=include_kv)
        except Exception:  # a lost touch only costs retention
            self.stats["errors"] += 1
            logger.exception("HiCache storage touch of pool %s failed", pool)
            return
        self.stats["touch_ops"] += 1
        self.stats["touch_pages"] += len(pages)
        self.stats["touch_misses"] += int(misses)
        self._count_pool("touch", pool, len(pages), int(misses))

    def _count_pool(self, op: str, pool: PoolName, pages: int, misses: int) -> None:
        # Pools arrive as PoolName or as their plain name.
        name = pool.value if isinstance(pool, PoolName) else pool
        counts = self.pool_stats.setdefault((op, name), [0, 0, 0])
        counts[0] += 1
        counts[1] += pages
        counts[2] += misses

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        self._last_log = now
        logger.info(
            "HiCache storage maintenance: %s qsize=%d by_pool(ops/pages/misses): %s",
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
            self._queue.qsize(),
            " ".join(
                f"{op}:{pool}={n}/{p}/{m}"
                for (op, pool), (n, p, m) in self.pool_stats.items()
            ),
        )


class StorageTouchOnHit:
    """SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL: touch the stored pages of a device hit."""

    # Node stamps kept at most; a forgotten node is touched again at its next hit.
    MAX_TRACKED_NODES = 1_000_000
    LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        cache: UnifiedRadixCache,
        interval_s: float,
        maintenance: StorageMaintenance,
    ):
        self._cache = cache
        self.interval_s = interval_s
        self._maintenance = maintenance
        self._touched_at: OrderedDict[NodeId, float] = OrderedDict()
        self._last_log = time.monotonic()
        self.touches = 0
        self.pages = 0

    def _window_pools(self) -> list[tuple[PoolName, int]]:
        cache = self._cache
        pools = []
        for slot in cache.window_slots():
            component = cache.components[slot]
            pools.append((component.pool_name, component.full_window_pages))
        return pools

    def on_device_hit(self, node_id: NodeId) -> None:
        """Touch, in storage, the pages of every node on the root path of
        ``node_id`` not touched within the interval: the Full KV pages and the
        pages of each KV-indexed sidecar; when the deepest node is among them,
        also the window ending there in every window pool and its sidecars."""
        if not self._maintenance.supports_touch():
            return
        tree_core = self._cache.tree_core
        now = time.monotonic()
        windows = self._window_pools()
        tail_need = max((pages for _, pages in windows), default=0)
        stale_pages: list[str] = []
        tail: list[str] = []  # the path's last pages, deepest first
        deepest_stale: Optional[bool] = None
        touched_at = self._touched_at
        (path,) = tree_core.collect_path_info([node_id])
        for info in reversed(path):
            hash_values = tree_core.get_hash_values(info.node_id)
            if not hash_values:
                continue
            if len(tail) < tail_need:
                tail.extend(reversed(hash_values[-(tail_need - len(tail)) :]))
            last = touched_at.get(info.node_id)
            if last is None or now - last >= self.interval_s:
                touched_at[info.node_id] = now
                touched_at.move_to_end(info.node_id)
                stale_pages.extend(hash_values)
                if deepest_stale is None:
                    deepest_stale = True
            elif deepest_stale is None:
                deepest_stale = False
        # Stamps are in touch order; one a full interval old means the same as
        # none, so only nodes touched within the interval stay tracked.
        while touched_at and (
            len(touched_at) > self.MAX_TRACKED_NODES
            or now - next(iter(touched_at.values())) >= self.interval_s
        ):
            touched_at.popitem(last=False)
        if not stale_pages:
            return
        specs = list(self._cache.sidecar_pool_specs)
        maintenance = self._maintenance
        maintenance.touch(PoolName.KV, stale_pages)
        for spec in specs:
            if spec.indices_from_pool == PoolName.KV:
                maintenance.touch(spec.pool_name, stale_pages)
        if deepest_stale:
            tail.reverse()
            for pool, window_pages in windows:
                pages = tail[-window_pages:]
                maintenance.touch(pool, pages)
                for spec in specs:
                    if spec.indices_from_pool == pool:
                        maintenance.touch(spec.pool_name, pages)
        self.touches += 1
        self.pages += len(stale_pages)
        if now - self._last_log >= self.LOG_INTERVAL_S:
            self._last_log = now
            logger.info(
                "HiCache storage touch on hit: touches=%d pages=%d tracked_nodes=%d",
                self.touches,
                self.pages,
                len(touched_at),
            )

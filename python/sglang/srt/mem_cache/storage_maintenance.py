"""Background maintenance of pages in the HiCache storage tier (L3).

``StorageMaintenance`` removes or touches stored pages off the scheduler
thread: one daemon thread per cache drains a bounded queue and calls the
backend's ``batch_remove_v2`` / ``batch_touch_v2``. A full queue drops the
operation and counts it; a dropped removal leaves the pages to the backend's
own eviction, and a dropped touch leaves their lease as it was, so neither
changes what a lookup returns beyond a later miss.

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

REMOVE = "remove"
TOUCH = "touch"


class StorageMaintenance:
    """Asynchronous page removal and touch against the attached storage backend."""

    QUEUE_LIMIT = 4096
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
        self._warned: set[str] = set()
        self._last_log = time.monotonic()
        self.stats = {
            "remove_ops": 0,
            "remove_pages": 0,
            "remove_misses": 0,
            "touch_ops": 0,
            "touch_pages": 0,
            "touch_misses": 0,
            "dropped": 0,
            "errors": 0,
        }

    def supports(self, op: str) -> bool:
        """Whether the attached backend can run ``op``; warns once when not."""
        backend = self._backend_fn()
        if backend is None:
            return False
        supported = (
            backend.supports_batch_remove()
            if op == REMOVE
            else backend.supports_batch_touch()
        )
        if not supported and op not in self._warned:
            self._warned.add(op)
            logger.warning(
                "HiCache storage backend %s cannot %s pages; skipping it.",
                type(backend).__name__,
                op,
            )
        return supported

    def remove(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        self._submit(REMOVE, pool, page_hashes)

    def touch(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        self._submit(TOUCH, pool, page_hashes)

    def _submit(self, op: str, pool: PoolName, page_hashes: Iterable[str]) -> None:
        pages = list(page_hashes)
        if not pages or not self.supports(op):
            return
        if self._synchronous:
            self._apply(op, pool, pages)
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait((op, pool, pages))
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
            op, pool, pages = self._queue.get()
            self._apply(op, pool, pages)
            self._maybe_log()

    def _apply(self, op: str, pool: PoolName, pages: list[str]) -> None:
        backend = self._backend_fn()
        if backend is None:
            return
        if pool == PoolName.KV:
            transfers, include_kv = None, True
        else:
            transfers, include_kv = [PoolTransfer(name=pool)], False
        try:
            if op == REMOVE:
                misses = backend.batch_remove_v2(
                    pages, transfers, include_kv=include_kv
                )
            else:
                misses = backend.batch_touch_v2(pages, transfers, include_kv=include_kv)
        except Exception:  # a lost removal or touch only costs retention
            self.stats["errors"] += 1
            logger.exception("HiCache storage %s of pool %s failed", op, pool)
            return
        self.stats[f"{op}_ops"] += 1
        self.stats[f"{op}_pages"] += len(pages)
        self.stats[f"{op}_misses"] += int(misses)

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        self._last_log = now
        logger.info(
            "HiCache storage maintenance: %s qsize=%d",
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
            self._queue.qsize(),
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
        if not self._maintenance.supports("touch"):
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

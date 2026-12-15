"""SWA window retention in the HiCache storage tier
(SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH, buffer_only host memory).

Every turn of a growing conversation writes a new SWA window to storage at
its new end; the windows of earlier turns on the same path are rarely read
again (a match uses the window at its end) but stay until the backend evicts
them, which it does by age, not by use. On each window write ack this policy
records the window and removes from storage the windows recorded at the ends
of the node's ancestors beyond the newest K on that root-to-node path
(the new one included; one per written node, so a turn the tree splits
counts more than once), minus pages that a kept window still holds. A window
that is among the newest K of another branch's path stays (fork guard). When
the node is gone before its ack, nothing is removed.

A removed page is remembered (``RemovedWindowPages``) so backup admission
treats it as covered: a later hit through the still device-resident node
would otherwise write the removed window straight back. Lookups still see
the page as absent, and a match ending at a removed window misses it and
falls back to a shallower or deeper one, as any storage miss does. So a
request that later branches off at a turn whose window was removed recomputes
from there; that is the trade for not keeping every turn's window.

Decisions read only the rank-synchronized storage acks and tree state, so
every rank decides the same removals. Only a rank that writes a pool's
objects removes them: where TP ranks share an object, its one writer does,
so the writer's own ordering against a rewrite covers every removal this
server makes. Decisions are per server (per attention-DP group): another
server or group sharing the storage can still lose a window this one
removed, or rewrite it while the removal runs. To it that is the same as
the backend evicting the page, which every lookup already handles (a page
with an object missing is a miss), so it costs a recompute, never a wrong
read. Cache placement only: removal never changes stored bytes.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Optional, Sequence

from sglang.srt.mem_cache.hicache_storage import PoolName

if TYPE_CHECKING:
    from sglang.srt.mem_cache.storage_maintenance import StorageMaintenance
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        BufferBackupSnapshot,
        UnifiedTreeCoreInterface,
    )

logger = logging.getLogger(__name__)

# Recorded windows kept; the oldest record is forgotten (its window then ages
# out in the backend).
MAX_RECORDED_WINDOWS = 60_000
# Removed pages remembered for backup admission.
MAX_REMOVED_PAGES = 1_000_000
# Ancestor pages one ack walks before it stops looking for older windows.
MAX_SCAN_PAGES = 65_536
LOG_INTERVAL_S = 60.0


def window_pages(component: SWAComponent, page_size: int) -> int:
    """Pages a window ending at a page boundary spans in storage."""
    return -(-int(component.sliding_window_size) // page_size) + 1


class RemovedWindowPages:
    """Window pages this rank removed from storage; backup admission treats
    them as covered so the removal is not undone by a re-write."""

    def __init__(self, max_pages: int = MAX_REMOVED_PAGES):
        self._pages: OrderedDict[tuple[PoolName, str], None] = OrderedDict()
        self._max_pages = max_pages
        self.covered_hits = 0

    def __len__(self) -> int:
        return len(self._pages)

    def clear(self) -> None:
        self._pages.clear()

    def discard(self, pool: PoolName, page_hashes: Sequence[str]) -> None:
        pages = self._pages
        if pages:
            for page_hash in page_hashes:
                pages.pop((pool, page_hash), None)

    def add(self, pool: PoolName, page_hashes: Sequence[str]) -> None:
        pages = self._pages
        for page_hash in page_hashes:
            pages[(pool, page_hash)] = None
        while len(pages) > self._max_pages:
            pages.popitem(last=False)

    def covers(self, pool: PoolName, keys: Sequence[str], beliefs) -> bool:
        """Whether ``keys`` of ``pool`` are each removed here or believed
        stored; False when none was removed (the stock beliefs decide)."""
        if not self._pages or pool == PoolName.KV:
            return False
        missing = [key for key in keys if (pool, key) not in self._pages]
        if len(missing) == len(keys):
            return False
        self.covered_hits += 1
        return not missing or beliefs.covered(missing)


class SwaStorageWindowRetention:
    """Keep the newest ``windows_per_path`` SWA windows per root-to-node path
    in storage."""

    def __init__(
        self,
        windows_per_path: int,
        maintenance: StorageMaintenance,
        removed: RemovedWindowPages,
        removes_pool: Callable[[PoolName], bool] = lambda pool: True,
    ):
        if windows_per_path < 1:
            raise ValueError(f"windows_per_path must be >= 1, got {windows_per_path}")
        self.windows_per_path = windows_per_path
        self._maintenance = maintenance
        self.removed = removed
        # Whether this rank removes (= writes) a pool's objects.
        self._removes_pool = removes_pool
        # (pool, window end page hash) -> (window pages, parent's record key)
        self._windows: OrderedDict = OrderedDict()
        # record key -> end keys of windows on other paths that kept it
        self._keepers: dict = {}
        self._last_log = time.monotonic()
        self.stats = {
            "windows": 0,
            "pages_removed": 0,
            "records_dropped": 0,
            "path_walks": 0,
            "node_gone": 0,
            "windows_found": 0,
            "windows_removed": 0,
            "scan_pages": 0,
            "fork_kept": 0,
        }
        self._walk_ms_max = 0.0
        self._walk_ms_total = 0.0

    def __len__(self) -> int:
        return len(self._windows)

    def on_window_written(
        self,
        pool: PoolName,
        snapshot: BufferBackupSnapshot,
        written: Sequence[str],
        window_page_count: int,
        tree_core: UnifiedTreeCoreInterface,
        beliefs,
    ) -> None:
        """A storage ack wrote ``written`` pages of window pool ``pool`` for the
        node ``snapshot`` describes; record its window and remove the windows
        it supersedes."""
        if not written or not snapshot.hash_values:
            return
        windows = self._windows
        parent_key = (
            (pool, snapshot.parent_last_hash) if snapshot.parent_last_hash else None
        )
        parent = windows.get(parent_key) if parent_key is not None else None
        parent_pages = parent[0] if parent is not None else []
        # The window ending at this node, over pages known to be stored.
        known = set(written)
        known.update(parent_pages)
        path_tail = list(parent_pages) + list(snapshot.hash_values)
        window = [h for h in path_tail[-window_page_count:] if h in known]
        mine = list(dict.fromkeys(list(written) + window))
        end_key = (pool, snapshot.hash_values[-1])
        windows[end_key] = (mine, parent_key)
        windows.move_to_end(end_key)
        self.stats["windows"] += 1
        dead: list[str] = []
        self._remove_older_windows_on_path(
            pool, snapshot.node_id, end_key, mine, dead, tree_core
        )
        while len(windows) > MAX_RECORDED_WINDOWS:
            windows.popitem(last=False)
            self.stats["records_dropped"] += 1
        if dead and self._maintenance.supports_remove():
            beliefs.pool(pool).invalidate_beyond(dead, 0)
            if self._removes_pool(pool):
                self._maintenance.remove(pool, dead)
            self.removed.add(pool, dead)
            self.stats["pages_removed"] += len(dead)
        self._maybe_log()

    def _remove_older_windows_on_path(
        self, pool, node_id, end_key, mine, dead: list, tree_core
    ) -> None:
        """Append to ``dead`` the pages of the windows on this node's root path
        beyond the newest ``windows_per_path`` (minus pages in kept windows) and
        forget their records."""
        stats = self.stats
        started = time.perf_counter()
        stats["path_walks"] += 1
        try:
            ancestors = tree_core.get_prefix_hash_values(node_id)
        except Exception:  # evicted or split away before the ack; remove nothing
            stats["node_gone"] += 1
            return
        windows = self._windows
        found = []
        scanned = 0
        for page_hash in reversed(ancestors):  # nearest ancestor first
            scanned += 1
            if scanned > MAX_SCAN_PAGES:
                break
            key = (pool, page_hash)
            if key != end_key and key in windows:
                found.append(key)
        stats["windows_found"] += len(found)
        stats["scan_pages"] += scanned
        keep_count = self.windows_per_path - 1
        keepers = self._keepers
        for key in found[:keep_count]:
            keepers.setdefault(key, set()).add(end_key)
        drop = found[keep_count:]
        if drop:
            on_path = set(found)
            on_path.add(end_key)
            keep = set(mine)
            for key in found[:keep_count]:
                keep.update(windows[key][0])
            gone = []
            for key in drop:
                others = keepers.get(key)
                if others and any(x in windows and x not in on_path for x in others):
                    keep.update(windows[key][0])
                    stats["fork_kept"] += 1
                    continue
                gone.append(key)
            seen = set()
            for key in gone:
                keepers.pop(key, None)
                for page_hash in windows.pop(key)[0]:
                    if page_hash not in keep and page_hash not in seen:
                        seen.add(page_hash)
                        dead.append(page_hash)
            stats["windows_removed"] += len(gone)
        if len(keepers) > 2 * len(windows) + 4096:
            self._keepers = {k: v for k, v in keepers.items() if k in windows}
        elapsed_ms = (time.perf_counter() - started) * 1e3
        self._walk_ms_max = max(self._walk_ms_max, elapsed_ms)
        self._walk_ms_total += elapsed_ms

    def on_rewrite(self, pool: PoolName, keys: Sequence[str]) -> None:
        """``keys`` of ``pool`` are being written to storage again: they are no
        longer removed, and no removal decided before may delete them."""
        if pool == PoolName.KV:
            return
        self.removed.discard(pool, keys)
        self._maintenance.cancel_removals(pool, keys)

    def clear(self) -> None:
        """Forget every recorded window and removed page: the storage tier they
        describe was cleared or detached."""
        self._windows.clear()
        self._keepers.clear()
        self.removed.clear()

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < LOG_INTERVAL_S:
            return
        self._last_log = now
        logger.info(
            "HiCache SWA storage window retention: k=%d %s recorded=%d "
            "removed_set=%d covered_hits=%d walk_max_ms=%.2f walk_total_ms=%.1f",
            self.windows_per_path,
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
            len(self._windows),
            len(self.removed),
            self.removed.covered_hits,
            self._walk_ms_max,
            self._walk_ms_total,
        )


def build_swa_storage_window_retention(
    windows_per_path: int,
    maintenance: StorageMaintenance,
    removed: RemovedWindowPages,
    has_window_component: bool,
    removes_pool: Callable[[PoolName], bool] = lambda pool: True,
) -> Optional[SwaStorageWindowRetention]:
    """The policy for a positive ``windows_per_path``; None when it is 0, or
    with a warning when the model has no SWA window to keep."""
    if windows_per_path <= 0:
        return None
    if not has_window_component:
        logger.warning(
            "SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH has no effect: the model "
            "has no sliding-window (SWA) cache component."
        )
        return None
    return SwaStorageWindowRetention(
        windows_per_path, maintenance, removed, removes_pool
    )

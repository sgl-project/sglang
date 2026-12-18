"""Local resident pages in front of buffer-mode storage I/O.

Native hybrid pools retain reference-counted transfer pages without CPU copies.
Other layouts use an independent slab. Both keep data alive through the
operation's DMA/RDMA lifetime, independently of LRU eviction.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import replace

import torch

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    l3_page_span,
)
from sglang.srt.mem_cache.pool_host.hybrid import (
    HybridHostPool,
    SharedResidentPageCache,
)

logger = logging.getLogger(__name__)


class ResidentPageCache:
    """A fixed-capacity slab; its lock covers both LRU changes and CPU copies."""

    def __init__(self, capacity: int, template: torch.Tensor):
        if capacity < 1 or template.device.type != "cpu":
            raise ValueError("The resident cache needs CPU pages and positive capacity")
        # Touch the slab at construction: explicit sizing has no shared budget
        # scope, so later pools must see these bytes in the OS memory snapshot.
        self.pages = torch.zeros(
            (capacity, template.numel()), dtype=template.dtype, device="cpu"
        )
        self.capacity = capacity
        self.page_bytes = template.numel() * template.element_size()
        self.entries: OrderedDict[str, int] = OrderedDict()
        self.free_slots = list(range(capacity - 1, -1, -1))
        self.lock = threading.RLock()
        self.hits = self.misses = self.evictions = 0

    def contains(self, key: str) -> bool:
        with self.lock:
            return key in self.entries

    def copy_into(self, key: str, pool, offset: int) -> bool:
        with self.lock:
            slot = self.entries.get(key)
            if slot is None:
                self.misses += 1
                return False
            # Do not expose a slab view past the lock: another thread may evict it.
            pool.set_from_flat_data_page(offset, self.pages[slot])
            self.entries.move_to_end(key)
            self.hits += 1
            return True

    def insert_from(self, key: str, pool, offset: int) -> None:
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return
            page = pool.get_data_page(offset, flat=True)
            if page.numel() != self.pages.shape[1] or page.dtype != self.pages.dtype:
                raise ValueError("Host page geometry changed after cache registration")
            if not self.free_slots:
                _, slot = self.entries.popitem(last=False)
                self.evictions += 1
            else:
                slot = self.free_slots.pop()
            try:
                self.pages[slot].copy_(page)
            except Exception:
                # Failed copies must neither publish a partial page nor lose
                # a free slot (which could alias another key on the next fill).
                self.free_slots.append(slot)
                raise
            self.entries[key] = slot

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()
            self.free_slots = list(range(self.capacity - 1, -1, -1))

    def stats(self, pool: str) -> dict:
        with self.lock:
            stats = dict(
                pool=str(pool),
                capacity_bytes=self.capacity * self.page_bytes,
                used_bytes=len(self.entries) * self.page_bytes,
                hit_pages=self.hits,
                miss_pages=self.misses,
                evicted_pages=self.evictions,
            )
            self.hits = self.misses = self.evictions = 0
            return stats


class HostCacheStorage(HiCacheStorage):
    """Resident ALL_PAGES bundles followed by the configured remote backend.

    Queries conservatively require each page's full bundle in one tier.
    A partially resident bundle can still accelerate the subsequent get,
    but never claims a restorable boundary that the backend cannot supply.
    Existing prefetch counters describe this combined path in hybrid mode;
    local-cache counters separately measure the reads that bypass remote I/O.
    """

    def __init__(self, backend: HiCacheStorage, cache_to_buffer_ratio: float):
        self._backend = backend
        self._ratio = cache_to_buffer_ratio
        self.registered_pools = {}
        self.caches: dict[str, ResidentPageCache | SharedResidentPageCache] = {}

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def consumes_kv_hints(self) -> bool:
        return self._backend.consumes_kv_hints()

    @property
    def requires_rank_local_backup(self) -> bool:
        return self._backend.requires_rank_local_backup

    @property
    def rank_keyed_mha_drafts(self) -> bool:
        return self._backend.rank_keyed_mha_drafts

    @property
    def publishes_kv_events(self) -> bool:
        return self._backend.publishes_kv_events

    @property
    def kv_event_shard(self) -> int:
        return self._backend.kv_event_shard

    @property
    def kv_event_shard_count(self) -> int:
        return self._backend.kv_event_shard_count

    def pending_kv_events(self) -> int:
        return self._backend.pending_kv_events()

    def take_kv_events(self) -> list:
        return self._backend.take_kv_events()

    def get_kv_hint_source(self) -> dict | None:
        return self._backend.get_kv_hint_source()

    def register_mem_pool_host(self, mem_pool_host):
        self._backend.register_mem_pool_host(self._physical_pool(mem_pool_host))
        self.mem_pool_host = mem_pool_host
        self._register_cache(mem_pool_host, PoolName.KV)

    def register_mem_host_pool_v2(self, host_pool, host_pool_name):
        self._backend.register_mem_host_pool_v2(
            self._physical_pool(host_pool), host_pool_name
        )
        self._register_cache(host_pool, host_pool_name)

    def _register_cache(self, pool, name):
        name = str(name)
        if name in self.caches:
            if self.registered_pools[name] is not pool:
                raise ValueError(
                    f"Cannot replace the registered hybrid host pool {name}"
                )
            return
        if isinstance(pool, HybridHostPool):
            self.caches[name] = pool.resident_cache
            self.registered_pools[name] = pool
            logger.info(
                "HiCache hybrid pool %s: %d staging tokens, %d resident pages; "
                "shared registered pages, no cache-fill or cache-hit CPU copy",
                name,
                pool.size,
                pool.resident_cache.capacity,
            )
            return
        from sglang.srt.mem_cache.pool_host.base import host_memory_preflight

        span = l3_page_span(pool)
        template = pool.get_data_page(0, flat=True)
        capacity = int(pool.logical_size / span * self._ratio)
        if capacity < 1 or template.numel() == 0:
            raise ValueError(
                f"Hybrid host cache {name} must hold at least one data page"
            )
        requested = capacity * template.numel() * template.element_size()
        allocation, available = host_memory_preflight([requested])
        if allocation > available:
            raise ValueError(
                f"Not enough host memory for hybrid resident pool {name}: "
                f"need {allocation} bytes, available {available}"
            )
        self.caches[name] = ResidentPageCache(capacity, template)
        self.registered_pools[name] = pool
        logger.info(
            "HiCache hybrid resident pool %s: %d pages, %.2f GiB; staging %d tokens",
            name,
            capacity,
            requested / 1024**3,
            pool.logical_size,
        )

    def on_host_pools_registered(self):
        self._backend.on_host_pools_registered()

    @staticmethod
    def _physical_pool(pool):
        return pool.backing_pool if isinstance(pool, HybridHostPool) else pool

    def _physical_indices(self, name, indices, *, writable=False):
        pool = self.registered_pools[name]
        if indices is not None and isinstance(pool, HybridHostPool):
            return pool.physical_indices(indices, writable=writable)
        return indices

    @staticmethod
    def _extra(extra_info, preceding):
        if extra_info is None or extra_info.prefix_keys is None:
            return extra_info
        return replace(extra_info, prefix_keys=extra_info.prefix_keys + list(preceding))

    def _local_prefix(self, keys, names):
        for i, key in enumerate(keys):
            if not all(
                name in self.caches and self.caches[name].contains(key)
                for name in names
            ):
                return i
        return len(keys)

    def batch_exists(self, keys, extra_info=None):
        offset = 0
        while offset < len(keys):
            local = self._local_prefix(keys[offset:], [PoolName.KV])
            if local:
                offset += local
                continue
            remote = self._backend.batch_exists(
                keys[offset:], self._extra(extra_info, keys[:offset])
            )
            if not remote:
                break
            offset += remote
        return offset

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        transfers = pool_transfers or []
        if any(t.hit_policy != PoolHitPolicy.ALL_PAGES for t in transfers):
            raise ValueError("Hybrid host cache currently requires ALL_PAGES sidecars")
        names = [PoolName.KV, *(t.name for t in transfers)]
        offset = 0
        while offset < len(keys):
            local = self._local_prefix(keys[offset:], names)
            if local:
                offset += local
                continue
            remote = self._backend.batch_exists_v2(
                keys[offset:],
                [replace(t, keys=keys[offset:]) for t in transfers],
                self._extra(extra_info, keys[:offset]),
            )
            if not remote.kv_hit_pages:
                break
            offset += remote.kv_hit_pages
        return PoolTransferResult(
            offset, {name: offset for name in names}, list(range(1, offset + 1))
        )

    def _get(self, name, keys, indices, extra_info, fetch):
        pool, cache = self.registered_pools[name], self.caches[name]
        span = l3_page_span(pool)
        if indices is None or indices.numel() != len(keys) * span:
            return [False] * len(keys)
        offsets = indices[::span].tolist()
        results = [cache.copy_into(k, pool, o) for k, o in zip(keys, offsets)]
        start = 0
        while start < len(keys):
            if results[start]:
                start += 1
                continue
            end = start + 1
            while end < len(keys) and not results[end]:
                end += 1
            got = fetch(
                keys[start:end],
                self._physical_indices(
                    name, indices[start * span : end * span], writable=True
                ),
                self._extra(extra_info, keys[:start]),
            )
            if len(got) != end - start:
                raise RuntimeError("Storage returned an invalid page result length")
            for i, ok in enumerate(got, start):
                results[i] = bool(ok)
                if ok:
                    cache.insert_from(keys[i], pool, offsets[i])
            start = end
        return results

    def _retain_written(self, name, keys, indices, results):
        pool, cache = self.registered_pools[name], self.caches[name]
        span = l3_page_span(pool)
        if indices is None or indices.numel() != len(keys) * span:
            return
        for key, offset, ok in zip(keys, indices[::span].tolist(), results):
            if ok:
                cache.insert_from(key, pool, offset)

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        fetch = self._backend.batch_get_v1
        if type(self._backend).batch_get_v1 is HiCacheStorage.batch_get_v1:
            # File storage uses v2 for indexed I/O; the legacy v1 base method
            # is an empty stub, not a usable fallback.
            def fetch(keys, indices, info):
                return self._backend.batch_get_v2(
                    [PoolTransfer(PoolName.KV, host_indices=indices, keys=keys)], info
                )[PoolName.KV]

        return self._get(PoolName.KV, keys, host_indices, extra_info, fetch)

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        physical_indices = self._physical_indices(PoolName.KV, host_indices)
        if type(self._backend).batch_set_v1 is HiCacheStorage.batch_set_v1:
            results = self._backend.batch_set_v2(
                [PoolTransfer(PoolName.KV, host_indices=physical_indices, keys=keys)],
                extra_info,
            )[PoolName.KV]
        else:
            results = self._backend.batch_set_v1(keys, physical_indices, extra_info)
        self._retain_written(PoolName.KV, keys, host_indices, results)
        return results

    def batch_get_v2(self, transfers, extra_info=None):
        result = {}
        for transfer in transfers:

            def fetch(keys, indices, info):
                part = replace(transfer, keys=keys, host_indices=indices)
                return self._backend.batch_get_v2([part], info)[transfer.name]

            result[transfer.name] = self._get(
                transfer.name,
                transfer.keys or [],
                transfer.host_indices,
                extra_info,
                fetch,
            )
        return result

    def batch_set_v2(self, transfers, extra_info=None):
        physical_transfers = [
            replace(t, host_indices=self._physical_indices(t.name, t.host_indices))
            for t in transfers
        ]
        results = self._backend.batch_set_v2(physical_transfers, extra_info)
        for t in transfers:
            self._retain_written(
                t.name, t.keys or [], t.host_indices, results.get(t.name, [])
            )
        return results

    # Legacy pointer APIs remain owned by the storage backend.
    def get(self, *args, **kwargs):
        return self._backend.get(*args, **kwargs)

    def set(self, *args, **kwargs):
        return self._backend.set(*args, **kwargs)

    def batch_get(self, *args, **kwargs):
        return self._backend.batch_get(*args, **kwargs)

    def batch_set(self, *args, **kwargs):
        return self._backend.batch_set(*args, **kwargs)

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def clear_local(self):
        for cache in self.caches.values():
            cache.clear()

    def clear(self):
        self.clear_local()
        return self._backend.clear()

    def close(self):
        self.clear_local()
        self.caches.clear()
        close = getattr(self._backend, "close", None)
        if close is not None:
            close()

    def get_stats(self):
        from sglang.srt.observability.metrics_collector import StorageMetrics

        stats = self._backend.get_stats()
        if stats is None:
            stats = StorageMetrics()
        stats.host_cache = [cache.stats(name) for name, cache in self.caches.items()]
        return stats

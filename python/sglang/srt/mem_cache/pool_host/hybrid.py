"""Separate staging/cache quotas over reference-counted transfer pages.

Logical staging IDs remain rank-deterministic. Their physical pages can be
retained by the local cache or shared with another read without copying KV.
Only the controller's completed-transfer/free path releases an operation's
reference; LRU eviction releases the cache reference, never the operation's.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import torch


class HybridHostPool:
    def __init__(self, backing_pool, buffer_tokens: int):
        self.backing_pool = backing_pool
        self.page_size = backing_pool.page_size
        if (
            buffer_tokens <= 0
            or buffer_tokens % self.page_size
            or backing_pool.logical_size <= buffer_tokens
            or getattr(backing_pool, "dcp_size", 1) != 1
        ):
            raise ValueError(
                "Hybrid pages require aligned buffer/cache quotas and no DCP"
            )
        self.size = self.logical_size = buffer_tokens
        self.page_num = buffer_tokens // self.page_size
        self.lock = threading.RLock()
        self.followers: list[HybridHostPool] = []
        self.source: HybridHostPool | None = None
        self.resident_cache = SharedResidentPageCache(self)
        self.clear()

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "backing_pool"), name)

    def follow(self, source: HybridHostPool) -> None:
        """A derived sidecar borrows the source's logical allocation lifetime."""
        if (self.size, self.page_size) != (source.size, source.page_size):
            raise ValueError("Derived hybrid pools must share logical page geometry")
        with source.lock, self.lock:
            if self in source.followers:
                return
            if self.source is not None:
                raise ValueError("A derived hybrid pool already has an index source")
            if (self.mapping >= 0).any():
                raise ValueError("Cannot bind an already allocated hybrid sidecar")
            pages = torch.nonzero(source.mapping >= 0).flatten().tolist()
            self._allocate_pages(pages)
            self.source = source
            source.followers.append(self)

    def clear(self):
        # The controller quiesces I/O before a pool reset. clear_local() only
        # clears the cache and, unlike this reset, is safe with active leases.
        with self.lock:
            self.mapping = torch.full((self.page_num,), -1, dtype=torch.int64)
            self.free_logical = list(range(self.page_num - 1, -1, -1))
            physical_pages = self.backing_pool.logical_size // self.page_size
            self.free_physical = list(range(physical_pages - 1, -1, -1))
            self.references = [0] * physical_pages
            self.active_pages = 0
            self.resident_cache.entries.clear()
            for follower in self.followers:
                follower.clear()

    def available_size(self):
        with self.lock:
            return (self.page_num - self.active_pages) * self.page_size

    def _allocate_pages(self, pages):
        # B logical leases plus C resident entries can hold at most B+C
        # distinct pages. Every new lease therefore has a physical slot even
        # when all C cached pages are pinned by other operations.
        for logical in pages:
            if self.mapping[logical] != -1:
                raise RuntimeError("Hybrid staging page is already allocated")
            physical = self.free_physical.pop()
            self.references[physical] = 1
            self.mapping[logical] = physical
        self.active_pages += len(pages)
        for follower in self.followers:
            with follower.lock:
                follower._allocate_pages(pages)

    def alloc(self, need_size):
        if self.source is not None:
            raise RuntimeError("Allocate a derived hybrid pool through its source")
        if need_size < 0 or need_size % self.page_size:
            raise ValueError("Hybrid allocations must contain whole pages")
        with self.lock:
            count = need_size // self.page_size
            if count > len(self.free_logical):
                return None
            pages = [self.free_logical.pop() for _ in range(count)]
            self._allocate_pages(pages)
            return (
                torch.tensor(pages, dtype=torch.int64)[:, None] * self.page_size
                + torch.arange(self.page_size)
            ).flatten()

    def _drop_reference(self, physical):
        if self.references[physical] <= 0:
            raise RuntimeError("Hybrid physical page has no reference to release")
        self.references[physical] -= 1
        if self.references[physical] == 0:
            self.free_physical.append(physical)

    def _free_pages(self, pages):
        for logical in pages:
            physical = int(self.mapping[logical])
            if physical < 0:
                raise RuntimeError("Hybrid staging page was already released")
            self.mapping[logical] = -1
            self._drop_reference(physical)
        self.active_pages -= len(pages)
        for follower in self.followers:
            with follower.lock:
                follower._free_pages(pages)

    def free(self, indices):
        if self.source is not None:
            raise RuntimeError("Release a derived hybrid pool through its source")
        ids = indices.to(device="cpu", dtype=torch.int64).flatten()
        if ids.numel() == 0:
            return 0
        rows = ids.reshape(-1, self.page_size)
        if (
            not torch.equal(rows, rows[:, :1] + torch.arange(self.page_size))
            or (rows[:, 0] % self.page_size).any()
        ):
            raise ValueError("Hybrid releases must contain whole aligned pages")
        pages = (rows[:, 0] // self.page_size).tolist()
        with self.lock:
            if len(set(pages)) != len(pages) or any(
                p < 0 or p >= self.page_num or self.mapping[p] < 0 for p in pages
            ):
                raise RuntimeError("Invalid or duplicate hybrid staging release")
            self._free_pages(pages)
            self.free_logical.extend(pages)
        return ids.numel()

    def physical_indices(self, indices, *, writable=False):
        if indices.device.type != "cpu":
            raise ValueError("Resolve hybrid host indices before uploading them")
        with self.lock:
            logical = indices // self.page_size
            pages = self.mapping[logical]
            if (pages < 0).any():
                raise RuntimeError("Transfer references released hybrid staging")
            if writable:
                # A retried read must not overwrite a page retained by the
                # cache or leased to another request, even after LRU eviction.
                for page in torch.unique(logical).tolist():
                    old = int(self.mapping[page])
                    if self.references[old] > 1:
                        new = self.free_physical.pop()
                        self.references[new] = 1
                        self.mapping[page] = new
                        self._drop_reference(old)
                pages = self.mapping[logical]
            return pages * self.page_size + indices % self.page_size

    def _physical_offset(self, index, *, writable=False):
        return int(
            self.physical_indices(torch.tensor([int(index)]), writable=writable)[0]
        )

    def get_data_page(self, index, flat=True):
        return self.backing_pool.get_data_page(self._physical_offset(index), flat)

    def set_from_flat_data_page(self, index, value):
        self.backing_pool.set_from_flat_data_page(
            self._physical_offset(index, writable=True), value
        )


class SharedResidentPageCache:
    """The resident quota owns references into the same registered host arena."""

    def __init__(self, pool: HybridHostPool):
        self.pool = pool
        self.lock = pool.lock
        self.capacity = pool.backing_pool.logical_size // pool.page_size - pool.page_num
        self.page_bytes = pool.page_size * pool.backing_pool.size_per_token
        self.entries: OrderedDict[str, int] = OrderedDict()
        self.hits = self.misses = self.evictions = 0

    def contains(self, key):
        with self.lock:
            return key in self.entries

    def copy_into(self, key, pool, offset):
        # Keep the storage-cache interface; this implementation changes only
        # the mapping, and never copies payload bytes.
        assert pool is self.pool
        with self.lock:
            physical = self.entries.get(key)
            if physical is None:
                self.misses += 1
                return False
            logical = offset // pool.page_size
            previous = int(pool.mapping[logical])
            if previous < 0:
                raise RuntimeError("A cache hit needs a live staging lease")
            pool.references[physical] += 1
            pool.mapping[logical] = physical
            pool._drop_reference(previous)
            self.entries.move_to_end(key)
            self.hits += 1
            return True

    def insert_from(self, key, pool, offset):
        assert pool is self.pool
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return
            physical = int(pool.mapping[offset // pool.page_size])
            if physical < 0:
                raise RuntimeError("Cannot retain a released staging page")
            if len(self.entries) == self.capacity:
                _, evicted = self.entries.popitem(last=False)
                pool._drop_reference(evicted)
                self.evictions += 1
            pool.references[physical] += 1
            self.entries[key] = physical

    def clear(self):
        with self.lock:
            for physical in self.entries.values():
                self.pool._drop_reference(physical)
            self.entries.clear()

    def stats(self, pool):
        with self.lock:
            result = dict(
                pool=str(pool),
                capacity_bytes=self.capacity * self.page_bytes,
                used_bytes=len(self.entries) * self.page_bytes,
                hit_pages=self.hits,
                miss_pages=self.misses,
                evicted_pages=self.evictions,
            )
            self.hits = self.misses = self.evictions = 0
            return result


def hybrid_physical_tokens(buffer_tokens: int, page_size: int) -> int:
    from sglang.srt.runtime_context import get_memory

    memory = get_memory()
    cache_pages = int(
        buffer_tokens / page_size * memory.hicache_cache_ratio / memory.hicache_ratio
    )
    if cache_pages < 1:
        raise ValueError("Hybrid resident cache must hold at least one page")
    return buffer_tokens + cache_pages * page_size

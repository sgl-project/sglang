"""HostPoolGroup write-staging reserve: write staging admits against a fixed
share whose usage only write staging changes, and other allocations (PP
prefetch tickets, off the scheduler thread) cannot take that share."""

import threading
import unittest

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup, PoolEntry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FreeListPool:
    """Token-granular host pool: a free list of slot indices."""

    layout = "page_first_direct"
    device = "cpu"
    can_use_write_back_jit = False

    def __init__(self, size: int, page_size: int = 1):
        self.size = size
        self.logical_size = size
        self.page_size = page_size
        self.free_slots = list(range(size))

    def available_size(self) -> int:
        return len(self.free_slots)

    def alloc(self, need_size: int):
        if need_size > len(self.free_slots):
            return None
        taken = self.free_slots[:need_size]
        del self.free_slots[:need_size]
        return torch.tensor(taken, dtype=torch.int64)

    def free(self, indices) -> int:
        self.free_slots.extend(indices.tolist())
        return len(indices)

    def clear(self) -> None:
        self.free_slots = list(range(self.size))


def _group(kv_size=100, mamba_size=10, *, alias=False):
    kv = _FreeListPool(kv_size, page_size=4)
    entries = [
        PoolEntry(
            name=PoolName.KV,
            host_pool=kv,
            device_pool=None,
            layer_mapper=lambda layer_id: layer_id,
            is_primary_index_anchor=True,
        ),
        PoolEntry(
            name=PoolName.MAMBA,
            host_pool=_FreeListPool(mamba_size),
            device_pool=None,
            layer_mapper=lambda layer_id: layer_id,
        ),
    ]
    if alias:
        entries.append(
            PoolEntry(
                name=PoolName.INDEXER,
                host_pool=kv,
                device_pool=None,
                layer_mapper=lambda layer_id: layer_id,
            )
        )
    return HostPoolGroup(entries)


class TestHostPoolWriteStagingReserve(CustomTestCase):
    def test_off_by_default(self):
        group = _group()
        self.assertIsNone(group.write_staging_reserve())
        self.assertIsNone(group.write_staging_headroom(PoolName.MAMBA))
        self.assertEqual(len(group.alloc(100)), 100)

    def test_reserve_is_page_aligned_per_pool(self):
        group = _group(kv_size=100, mamba_size=10)
        group.reserve_write_staging(0.25)
        self.assertEqual(group.write_staging_reserve(), 24)  # 25 down to page 4
        self.assertEqual(group.write_staging_reserve(PoolName.MAMBA), 2)

    def test_other_allocations_leave_the_unused_share(self):
        group = _group()
        group.reserve_write_staging(0.2)
        self.assertEqual(group.prefetch_available_size(), 80)
        self.assertIsNone(group.alloc(81))
        prefetch = group.alloc(80)
        self.assertEqual(len(prefetch), 80)
        self.assertEqual(group.prefetch_available_size(), 0)
        # Prefetch holding everything else cannot fail a write that fits.
        with group.write_staging():
            self.assertEqual(len(group.alloc(20)), 20)

    def test_write_staging_admits_against_its_share_only(self):
        group = _group()
        group.reserve_write_staging(0.2)
        with group.write_staging():
            first = group.alloc(12)
            self.assertIsNone(group.alloc(9))  # 12 + 9 > 20 though 88 are free
            self.assertEqual(group.write_staging_headroom(), 8)
            group.free(first)
        self.assertEqual(group.write_staging_headroom(), 20)

    def test_only_write_staging_frees_return_the_share(self):
        group = _group()
        group.reserve_write_staging(0.2)
        prefetch = group.alloc(40)
        with group.write_staging():
            group.alloc(20)
        group.free(prefetch)
        self.assertEqual(group.write_staging_headroom(), 0)
        # A used share no longer holds back other allocations.
        self.assertEqual(group.prefetch_available_size(), 80)

    def test_headroom_does_not_depend_on_other_allocations(self):
        group = _group()
        group.reserve_write_staging(0.2)
        with group.write_staging():
            group.alloc(8)
        before = group.write_staging_headroom()
        held = group.alloc(60)
        self.assertEqual(group.write_staging_headroom(), before)
        group.free(held)
        self.assertEqual(group.write_staging_headroom(), before)

    def test_aliased_entries_share_one_reserve(self):
        group = _group(alias=True)
        group.reserve_write_staging(0.2)
        with group.write_staging():
            group.alloc(12, pool=PoolName.INDEXER)
        self.assertEqual(group.write_staging_headroom(), 8)
        self.assertEqual(group.write_staging_headroom(PoolName.INDEXER), 8)

    def test_side_pool_added_later_is_reserved(self):
        group = _group()
        group.reserve_write_staging(0.5)
        group.add_entry(
            PoolEntry(
                name=PoolName.SWA,
                host_pool=_FreeListPool(8),
                device_pool=None,
                layer_mapper=lambda layer_id: layer_id,
            )
        )
        self.assertEqual(group.write_staging_reserve(PoolName.SWA), 4)
        self.assertIsNone(group.alloc(5, pool=PoolName.SWA))

    def test_clear_and_release(self):
        group = _group()
        group.reserve_write_staging(0.2)
        with group.write_staging():
            group.alloc(20)
        group.clear()
        self.assertEqual(group.write_staging_headroom(), 20)
        group.release_write_staging_reserve()
        self.assertIsNone(group.write_staging_reserve())
        self.assertEqual(len(group.alloc(100)), 100)

    def test_write_context_is_per_thread(self):
        group = _group()
        group.reserve_write_staging(0.2)
        other = {}

        def prefetch_thread():
            other["indices"] = group.alloc(81)
            other["prefetch"] = group.alloc(80)

        with group.write_staging():
            thread = threading.Thread(target=prefetch_thread)
            thread.start()
            thread.join()
            self.assertEqual(len(group.alloc(20)), 20)
        self.assertIsNone(other["indices"])
        self.assertEqual(len(other["prefetch"]), 80)
        self.assertEqual(group.write_staging_headroom(), 0)


if __name__ == "__main__":
    unittest.main()

"""Independent resident/staging ownership and composite storage round trips.

Uses real CPU tensors and the file backend; no accelerator or Mooncake service.
"""

import argparse
import unittest
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.hicache_hook import validate_hicache_host_memory_mode
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.pool_host import base
from sglang.srt.mem_cache.pool_host.hybrid import HybridHostPool
from sglang.srt.mem_cache.storage.host_cache import HostCacheStorage, ResidentPageCache
from sglang.srt.runtime_context import get_context, get_memory, publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _Pages:
    """Indexed CPU page I/O, with noncontiguous staging indices in the tests."""

    def __init__(self, pages=4, span=2, width=3):
        self.page_size = span
        self.logical_size = pages * span
        self.data = torch.zeros((pages, span * width), dtype=torch.float32)
        self.size_per_token = width * self.data.element_size()

    def get_data_page(self, index, flat=True):
        return self.data[index // self.page_size]

    def set_from_flat_data_page(self, index, value):
        self.data[index // self.page_size].copy_(value)

    def get_dummy_flat_data_page(self):
        return torch.zeros_like(self.data[0])


class TestHostCacheStorage(CustomTestCase):
    def setUp(self):
        self.scope = self.enterContext(get_context().override_server_args())
        self.enterContext(
            patch.object(base, "available_host_memory_bytes", return_value=64 * 1024**3)
        )
        self.directory = self.enterContext(TemporaryDirectory())
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="test",
            extra_config={"enable_metadata_cache": False},
        )
        self.remote = HiCacheFile(config, file_path=self.directory)
        self.store = HostCacheStorage(self.remote, cache_to_buffer_ratio=0.5)
        self.kv, self.index = _Pages(), _Pages(width=1)
        self.store.register_mem_pool_host(self.kv)
        self.store.register_mem_host_pool_v2(self.kv, PoolName.KV)
        self.store.register_mem_host_pool_v2(self.index, PoolName.INDEXER)
        self.store.on_host_pools_registered()
        self.addCleanup(self.store.close)
        self.indices = torch.tensor([4, 5, 0, 1])
        self.transfers = [
            PoolTransfer(name, keys=["a", "b"], host_indices=self.indices)
            for name in (PoolName.KV, PoolName.INDEXER)
        ]
        self.kv.data[2].fill_(11)
        self.kv.data[0].fill_(22)
        self.index.data[2].fill_(33)
        self.index.data[0].fill_(44)

    def test_composite_roundtrip_survives_remote_eviction_and_buffer_reuse(self):
        expected = (self.kv.data.clone(), self.index.data.clone())
        self.store.batch_set_v2(self.transfers)
        # Disk eviction and staging reuse cannot change the independent copies.
        self.remote.clear()
        self.kv.data.zero_()
        self.index.data.zero_()
        query = self.store.batch_exists_v2(["a", "b", "missing"], self.transfers[1:])
        self.assertEqual(query.kv_hit_pages, 2)
        self.assertEqual(query.restorable_prefix_pages, [1, 2])
        self.assertEqual(
            self.store.batch_get_v2(self.transfers),
            {"kv": [True, True], "indexer": [True, True]},
        )
        torch.testing.assert_close(self.kv.data, expected[0])
        torch.testing.assert_close(self.index.data, expected[1])
        # Clear only resident state: no stale hit survives a controller reset.
        self.store.clear_local()
        self.assertEqual(
            self.store.batch_exists_v2(["a"], self.transfers[1:]).kv_hit_pages, 0
        )

    def test_local_and_remote_prefix_and_partial_fetch(self):
        self.store.batch_set_v1(["a", "b"], self.indices)
        self.store.clear_local()
        # Populate only a locally. b must still use the remote backend.
        self.store.batch_get_v1(["a"], self.indices[:2])
        self.assertEqual(self.store.batch_exists(["a", "b", "missing"]), 2)
        self.kv.data.zero_()
        result = self.store.batch_get_v1(
            ["a", "b", "missing"], torch.tensor([4, 5, 0, 1, 6, 7])
        )
        self.assertEqual(result, [True, True, False])
        self.assertTrue(torch.all(self.kv.data[2] == 11))
        self.assertTrue(torch.all(self.kv.data[0] == 22))
        self.assertFalse(self.store.caches["kv"].contains("missing"))
        stats = self.store.get_stats().host_cache
        kv = next(s for s in stats if s["pool"] == "kv")
        self.assertEqual((kv["hit_pages"], kv["miss_pages"]), (1, 3))
        self.assertEqual(kv["used_bytes"], kv["capacity_bytes"])
        self.assertTrue(
            all(s["hit_pages"] == 0 for s in self.store.get_stats().host_cache)
        )

    def test_missing_sidecar_never_advertises_complete_kv(self):
        self.store.batch_set_v1(["a", "b"], self.indices)
        self.remote.clear()
        self.assertEqual(self.store.batch_exists(["a", "b"]), 2)
        result = self.store.batch_exists_v2(["a", "b"], self.transfers[1:])
        self.assertEqual(result.kv_hit_pages, 0)
        with self.assertRaisesRegex(ValueError, "ALL_PAGES"):
            self.store.batch_exists_v2(
                ["a"], [PoolTransfer("swa", hit_policy=PoolHitPolicy.TRAILING_PAGES)]
            )

    def test_resident_metrics_preserve_pool_labels_without_double_counting(self):
        from functools import partial

        from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

        from sglang.srt.observability.metrics_collector import StorageMetricsCollector

        registry = CollectorRegistry()

        class Collector(StorageMetricsCollector):
            _counter_cls = staticmethod(partial(Counter, registry=registry))
            _gauge_cls = staticmethod(partial(Gauge, registry=registry))
            _histogram_cls = staticmethod(partial(Histogram, registry=registry))

        collector = Collector(labels={"model_name": "test"})
        self.store.batch_set_v2(self.transfers)
        self.store.batch_get_v2(self.transfers)
        for _ in range(2):
            collector.log_storage_metrics(self.store.get_stats())
        for name in ("kv", "indexer"):
            self.assertEqual(
                registry.get_sample_value(
                    "sglang:hicache_resident_pages_total",
                    {"model_name": "test", "pool": name, "result": "hit"},
                ),
                2,
            )
        self.assertEqual(
            registry.get_sample_value(
                "sglang:hicache_resident_used_bytes",
                {"model_name": "test", "pool": "indexer"},
            ),
            16,
        )

    def test_remote_failure_does_not_publish_page(self):
        with patch.object(
            self.remote, "batch_set_v2", return_value={"kv": [False, True]}
        ):
            self.assertEqual(
                self.store.batch_set_v1(["a", "b"], self.indices), [False, True]
            )
        self.assertFalse(self.store.caches["kv"].contains("a"))
        self.assertTrue(self.store.caches["kv"].contains("b"))
        # A query is advisory: local eviction before get falls back to storage.
        self.assertEqual(self.store.batch_exists(["b"]), 1)
        self.store.clear_local()
        self.assertEqual(self.store.batch_get_v1(["b"], self.indices[:2]), [False])

    def test_backend_capabilities_follow_the_attached_backend(self):
        with (
            patch.object(self.remote, "consumes_kv_hints", return_value=True),
            patch.object(self.remote, "pending_kv_events", return_value=3),
        ):
            self.assertTrue(self.store.consumes_kv_hints())
            self.assertEqual(self.store.pending_kv_events(), 3)

    def test_miss_runs_keep_prefix_context(self):
        self.store.batch_set_v1(["a"], self.indices[:2])
        metadata = {"kv_hints": object(), "storage_key_to_event_hash": {"missing": 7}}
        extra = HiCacheStorageExtraInfo(prefix_keys=["parent"], extra_info=metadata)
        observed = []
        original = self.remote.batch_get_v2

        def fetch(transfers, info):
            self.assertIs(info.extra_info, metadata)
            observed.append(list(info.prefix_keys))
            return original(transfers, info)

        with patch.object(self.remote, "batch_get_v2", side_effect=fetch):
            self.store.batch_get_v1(["a", "missing"], self.indices, extra)
        self.assertEqual(observed, [["parent", "a"]])
        self.assertEqual(extra.prefix_keys, ["parent"])

    def test_resident_allocation_shares_the_host_budget(self):
        # Staging and resident caches book the same scope; a second slab
        # cannot independently reuse the original free-memory snapshot.
        small = _Pages(pages=4)
        page_bytes = small.data[0].numel() * small.data.element_size()
        store = HostCacheStorage(self.remote, cache_to_buffer_ratio=0.5)
        with base.host_memory_budget_scope((page_bytes * 2, 0)):
            store.register_mem_pool_host(small)
            with self.assertRaisesRegex(ValueError, "Not enough host memory"):
                store.register_mem_host_pool_v2(_Pages(), "draft")
        self.assertEqual(store.caches["kv"].capacity, 2)

    def test_packed_dsa_page_layouts_roundtrip_without_storage(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                info = IndexKeyBufferInfo(
                    page_size=2,
                    compress_ratio=1,
                    key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
                    buffers=tuple(
                        torch.zeros((4, 264), dtype=torch.uint8) for _ in range(2)
                    ),
                )
                host = DSAIndexerPoolHost(
                    info,
                    layer_mapping={0: 0, 1: 1},
                    target_device_layer_num=1,
                    num_host_pages=4,
                    transfer_page_size=2,
                    layout=layout,
                    buffer_device="cpu",
                    dtype=torch.float8_e4m3fn,
                    pin_memory=False,
                )
                try:
                    page = torch.arange(528, dtype=torch.int64).to(torch.uint8)
                    host.set_from_flat_data_page(4, page)
                    cache = ResidentPageCache(2, host.get_data_page(0))
                    cache.insert_from("packed-target-draft", host, 4)
                    host.index_k_with_scale_buffer.zero_()
                    self.assertTrue(cache.copy_into("packed-target-draft", host, 0))
                    torch.testing.assert_close(host.get_data_page(0), page)
                finally:
                    host.destroy()


class TestResidentOwnership(CustomTestCase):
    def test_lru_and_copy_hold_prevent_overwriting_an_inflight_read(self):
        source, dest = _Pages(), _Pages()
        source.data[0].fill_(1)
        source.data[1].fill_(2)
        cache = ResidentPageCache(1, source.data[0])
        cache.insert_from("a", source, 0)
        started, release, writer_ready = Event(), Event(), Event()
        original = dest.set_from_flat_data_page

        def blocked_copy(offset, page):
            started.set()
            if not release.wait(5):
                raise TimeoutError("Test failed to release the read")
            original(offset, page)

        dest.set_from_flat_data_page = blocked_copy

        def evict():
            unlocked = cache.lock.acquire(blocking=False)
            if unlocked:
                cache.lock.release()
            writer_ready.set()
            if unlocked:
                raise AssertionError(
                    "A resident read must hold the lock through its copy"
                )
            cache.insert_from("b", source, 2)

        with ThreadPoolExecutor(max_workers=2) as executor:
            reader = executor.submit(cache.copy_into, "a", dest, 0)
            try:
                self.assertTrue(started.wait(5))
                writer = executor.submit(evict)
                self.assertTrue(writer_ready.wait(5))
                self.assertFalse(writer.done())
            finally:
                release.set()
            self.assertTrue(reader.result(timeout=5))
            writer.result(timeout=5)
        self.assertTrue(torch.all(dest.data[0] == 1))
        self.assertFalse(cache.contains("a"))
        self.assertTrue(cache.contains("b"))
        # Modifying the reused source cannot change the resident page.
        source.data.fill_(9)
        dest.set_from_flat_data_page = original
        cache.copy_into("b", dest, 0)
        self.assertTrue(torch.all(dest.data[0] == 2))

    def test_lru_promotes_read_and_reuses_evicted_slot(self):
        pool = _Pages()
        cache = ResidentPageCache(2, pool.data[0])
        for key, value in (("a", 1), ("b", 2)):
            pool.data[0].fill_(value)
            cache.insert_from(key, pool, 0)
        cache.copy_into("a", pool, 2)
        pool.data[0].fill_(3)
        cache.insert_from("c", pool, 0)
        self.assertFalse(cache.contains("b"))
        cache.copy_into("a", pool, 2)
        self.assertTrue(torch.all(pool.data[1] == 1))
        self.assertEqual(cache.stats("kv")["evicted_pages"], 1)


class TestSharedHybridPages(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())
        self.directory = self.enterContext(TemporaryDirectory())
        self.remote = HiCacheFile(
            HiCacheStorageConfig(
                tp_rank=0,
                tp_size=1,
                pp_rank=0,
                pp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                is_mla_model=False,
                enable_storage_metrics=False,
                is_page_first_layout=True,
                model_name="shared-pages",
                extra_config={"enable_metadata_cache": False},
            ),
            file_path=self.directory,
        )
        # Three operation pages plus one resident page, with real CPU bytes.
        self.pool = HybridHostPool(_Pages(), buffer_tokens=6)
        self.index = HybridHostPool(_Pages(width=1), buffer_tokens=6)
        self.index.follow(self.pool)
        self.store = HostCacheStorage(self.remote, cache_to_buffer_ratio=1 / 3)
        self.store.register_mem_pool_host(self.pool)
        self.store.register_mem_host_pool_v2(self.pool, PoolName.KV)
        self.store.register_mem_host_pool_v2(self.index, PoolName.INDEXER)
        self.addCleanup(self.store.close)

    def transfers(self, key, indices):
        return [
            PoolTransfer(name, keys=[key], host_indices=indices)
            for name in (PoolName.KV, PoolName.INDEXER)
        ]

    def seed(self, key="a", value=11):
        ids = self.pool.alloc(2)
        self.pool.get_data_page(ids[0]).fill_(value)
        self.index.get_data_page(ids[0]).fill_(value + 1)
        self.store.batch_set_v2(self.transfers(key, ids))
        self.pool.free(ids)

    def test_hot_hit_aliases_pages_and_survives_eviction_until_ack(self):
        self.seed()
        self.remote.clear()
        first, second = self.pool.alloc(2), self.pool.alloc(2)
        for ids in (first, second):
            result = self.store.batch_get_v2(self.transfers("a", ids))
            self.assertEqual(result, {"kv": [True], "indexer": [True]})
        pointers = [
            self.pool.get_data_page(ids[0]).data_ptr() for ids in (first, second)
        ]
        self.assertEqual(pointers[0], pointers[1])
        self.assertEqual(self.pool.available_size(), 2)
        # Publishing b evicts a while two asynchronous consumers still own a.
        self.seed("b", 22)
        self.assertFalse(self.store.caches["kv"].contains("a"))
        self.pool.free(first)
        reused = self.pool.alloc(2)
        self.pool.get_data_page(reused[0]).fill_(99)
        self.index.get_data_page(reused[0]).fill_(99)
        self.assertTrue(torch.all(self.pool.get_data_page(second[0]) == 11))
        self.assertTrue(torch.all(self.index.get_data_page(second[0]) == 12))
        self.pool.free(reused)
        self.pool.free(second)
        self.store.clear_local()
        self.assertEqual(self.pool.available_size(), 6)
        self.assertEqual(len(self.pool.free_physical), 4)
        self.assertEqual(len(self.index.free_physical), 4)

    def test_cold_read_retains_received_page_without_copy(self):
        self.seed()
        self.store.clear_local()
        ids = self.pool.alloc(2)
        pointers = [p.get_data_page(ids[0]).data_ptr() for p in (self.pool, self.index)]
        self.assertEqual(
            self.store.batch_get_v2(self.transfers("a", ids)),
            {"kv": [True], "indexer": [True]},
        )
        self.pool.free(ids)
        self.remote.clear()
        new_ids = self.pool.alloc(2)
        self.store.batch_get_v2(self.transfers("a", new_ids))
        self.assertEqual(
            [p.get_data_page(new_ids[0]).data_ptr() for p in (self.pool, self.index)],
            pointers,
        )
        self.assertTrue(torch.all(self.pool.get_data_page(new_ids[0]) == 11))
        self.pool.free(new_ids)

    def test_controller_resolves_each_pool_before_h2d_and_preserves_logical_ids(self):
        from types import SimpleNamespace

        from sglang.srt.managers.cache_controller import CacheOperation
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            HybridCacheController,
        )

        self.seed()
        # Change only indexer's LRU, so its physical mapping differs from KV.
        ids = self.pool.alloc(2)
        self.store.caches["indexer"].clear()
        self.store.batch_get_v2(self.transfers("a", ids))

        class DirectController:
            is_kv_sharded = False
            io_backend = "direct"
            move_indices = HybridCacheController.move_indices
            _move_pool_indices = HybridCacheController._move_pool_indices
            move_hybrid_indices = HybridCacheController.move_hybrid_indices

        controller = DirectController()
        controller.mem_pool_host = SimpleNamespace(
            layout="page_first_direct",
            anchor_entry=SimpleNamespace(host_pool=self.pool),
            entry_map={"indexer": SimpleNamespace(host_pool=self.index)},
        )
        op = CacheOperation(ids, torch.tensor([6, 7]), node_id=1)
        op.pool_transfers = [
            PoolTransfer("indexer", host_indices=ids, device_indices=op.device_indices)
        ]
        original = ids.clone()
        kv_ids, _, transfers = controller.move_hybrid_indices(op)
        index_ids = transfers[0].host_indices
        self.assertNotEqual(int(kv_ids[0]), int(index_ids[0]))
        self.assertTrue(
            torch.all(self.pool.backing_pool.get_data_page(kv_ids[0]) == 11)
        )
        self.assertTrue(
            torch.all(self.index.backing_pool.get_data_page(index_ids[0]) == 12)
        )
        torch.testing.assert_close(op.host_indices, original)
        torch.testing.assert_close(op.pool_transfers[0].host_indices, original)
        self.pool.free(ids)

    def test_clearing_cache_or_retrying_io_cannot_overwrite_another_reader(self):
        self.seed()
        first, second = self.pool.alloc(2), self.pool.alloc(2)
        for ids in (first, second):
            self.store.batch_get_v1(["a"], ids)
        self.store.clear_local()
        # A remote read retry uses a fresh physical destination if a peer is
        # still consuming the old page, even though the cache no longer owns it.
        old = int(self.pool.physical_indices(second)[0])
        writable = self.pool.physical_indices(first, writable=True)
        self.assertNotEqual(int(writable[0]), old)
        self.pool.backing_pool.get_data_page(writable[0]).fill_(77)
        self.assertTrue(torch.all(self.pool.get_data_page(second[0]) == 11))
        self.pool.free(first)
        self.pool.free(second)
        self.assertEqual(len(self.pool.free_physical), 4)

    def test_flat_write_preserves_shared_readers_and_resident_page(self):
        """An indexed overwrite of a hit must not mutate other readers or the key."""
        self.seed()
        writer, reader = self.pool.alloc(2), self.pool.alloc(2)
        for ids in (writer, reader):
            self.assertEqual(self.store.batch_get_v1(["a"], ids), [True])
        replacement = torch.full_like(self.pool.get_data_page(writer[0]), 77)
        self.pool.set_from_flat_data_page(writer[0], replacement)
        torch.testing.assert_close(self.pool.get_data_page(writer[0]), replacement)
        self.assertTrue(torch.all(self.pool.get_data_page(reader[0]) == 11))
        self.pool.free(writer)
        self.pool.free(reader)

        self.remote.clear()
        hit = self.pool.alloc(2)
        self.assertEqual(self.store.batch_get_v1(["a"], hit), [True])
        self.assertTrue(torch.all(self.pool.get_data_page(hit[0]) == 11))
        self.pool.free(hit)
        self.store.clear_local()
        self.assertEqual(len(self.pool.free_physical), 4)

    def test_buffer_quota_and_logical_ids_do_not_depend_on_cache_hits(self):
        other = HybridHostPool(_Pages(), buffer_tokens=6)
        cached = self.pool.alloc(2)
        peer = other.alloc(2)
        self.pool.resident_cache.insert_from("a", self.pool, int(cached[0]))
        self.pool.free(cached)
        other.free(peer)
        first, peer_first = self.pool.alloc(2), other.alloc(2)
        self.pool.resident_cache.copy_into("a", self.pool, int(first[0]))
        remaining, peer_remaining = self.pool.alloc(4), other.alloc(4)
        torch.testing.assert_close(first, peer_first)
        torch.testing.assert_close(remaining, peer_remaining)
        self.assertIsNone(self.pool.alloc(2))
        # Cancellation frees operation leases, not the cache's reference.
        self.pool.free(first)
        self.pool.free(remaining)
        self.assertEqual(len(self.pool.free_physical), 3)
        self.store.clear_local()
        self.assertEqual(len(self.pool.free_physical), 4)

    def test_failed_read_and_write_never_publish_partial_pages(self):
        ids = self.pool.alloc(2)
        self.pool.get_data_page(ids[0]).fill_(55)
        with patch.object(self.remote, "batch_set_v2", return_value={"kv": [False]}):
            self.assertEqual(self.store.batch_set_v1(["failed"], ids), [False])
        self.assertFalse(self.store.caches["kv"].contains("failed"))
        self.assertEqual(self.store.batch_get_v1(["missing"], ids), [False])
        self.pool.free(ids)
        self.assertEqual(len(self.pool.free_physical), 4)
        self.assertEqual(len(self.index.free_physical), 4)

    def test_late_sidecar_follows_active_and_future_leases(self):
        ids = self.pool.alloc(2)
        draft = HybridHostPool(_Pages(width=2), buffer_tokens=6)
        draft.follow(self.pool)
        draft.get_data_page(ids[0]).fill_(31)
        draft.resident_cache.insert_from("a", draft, int(ids[0]))
        self.pool.free(ids)
        new_ids = self.pool.alloc(2)
        self.assertTrue(draft.resident_cache.copy_into("a", draft, int(new_ids[0])))
        self.assertTrue(torch.all(draft.get_data_page(new_ids[0]) == 31))
        self.pool.free(new_ids)
        self.pool.clear()
        self.assertEqual(draft.available_size(), 6)
        self.assertEqual(len(draft.free_physical), 4)

    def test_native_mla_and_dsa_layouts_keep_registered_addresses_on_hits(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
            MLABufferInfo,
        )
        from sglang.srt.mem_cache.kv import HostPoolOptions
        from sglang.srt.mem_cache.kv.layout.mla import MLAHostLayout
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

        self.enterContext(
            patch.object(base, "available_host_memory_bytes", return_value=64 * 1024**3)
        )
        for layout in ("layer_first", "page_first", "page_first_direct"):
            with self.subTest(layout=layout):
                info = MLABufferInfo(
                    buffers=(torch.zeros((8, 1, 4)),),
                    data_ptrs=None,
                    layer_indices=(0,),
                    device_layer_num=1,
                    page_size=2,
                    kv_lora_rank=2,
                    qk_rope_head_dim=2,
                    kv_cache_dim=4,
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                )
                physical = MLAHostLayout(
                    buffer_info=info, capacity=8, start_layer=0, end_layer=1
                ).build(
                    HostPoolOptions(
                        ratio=0.75,
                        size=0,
                        page_size=2,
                        layout=layout,
                        allocator_type="default",
                        pool_label="kv",
                        pin_memory=False,
                        host_token_capacity=8,
                    )
                )
                self.addCleanup(physical.destroy)
                pool = HybridHostPool(physical, buffer_tokens=6)
                index_physical = DSAIndexerPoolHost(
                    IndexKeyBufferInfo(
                        page_size=2,
                        compress_ratio=1,
                        key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
                        buffers=(torch.zeros((4, 264), dtype=torch.uint8),),
                    ),
                    layer_mapping={0: 0},
                    target_device_layer_num=1,
                    num_host_pages=physical.page_num,
                    transfer_page_size=2,
                    layout=layout,
                    buffer_device="cpu",
                    dtype=torch.float32,
                    pin_memory=False,
                )
                self.addCleanup(index_physical.destroy)
                index = HybridHostPool(index_physical, buffer_tokens=6)
                index.follow(pool)
                ids = pool.alloc(2)
                pool.set_from_flat_data_page(ids[0], torch.arange(8).float())
                index.set_from_flat_data_page(ids[0], torch.arange(264).to(torch.uint8))
                original = [p.physical_indices(ids) for p in (pool, index)]
                for p in (pool, index):
                    p.resident_cache.insert_from("a", p, int(ids[0]))
                pool.free(ids)
                ids = pool.alloc(2)
                for p, expected in zip((pool, index), original):
                    p.resident_cache.copy_into("a", p, int(ids[0]))
                    torch.testing.assert_close(p.physical_indices(ids), expected)
                torch.testing.assert_close(
                    pool.get_data_page(ids[0]), torch.arange(8).float()
                )
                torch.testing.assert_close(
                    index.get_data_page(ids[0]), torch.arange(264).to(torch.uint8)
                )
                pool.free(ids)
                pool.clear()


class TestHostCacheArguments(CustomTestCase):
    def test_cli_alias_and_two_independent_ratios(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = ServerArgs.from_cli_args(
            parser.parse_args(
                [
                    "--model-path",
                    "dummy",
                    "--enable-hierarchical-cache",
                    "--hicache-storage-backend",
                    "mooncake",
                    "--hicache-host-memory-mode",
                    "hybrid",
                    "--hicache-buffer-ratio",
                    "0.5",
                    "--hicache-cache-ratio",
                    "2.0",
                ]
            )
        )
        args.resolve_once()
        with get_context().override_server_args():
            publish(args, role="scheduler")
            self.assertEqual(get_memory().hicache_ratio, 0.5)
            self.assertEqual(get_memory().hicache_cache_ratio, 2.0)
            self.assertIsNone(get_memory().hicache_host_memory_fraction)
        for mode, buffer, resident in (
            ("cache", 2.0, None),
            ("buffer_only", 1.2, None),
            ("hybrid", 1.2, 1.0),
        ):
            args = ServerArgs(model_path="dummy", hicache_host_memory_mode=mode)
            args.resolve_once()
            with get_context().override_server_args():
                publish(args, role="scheduler")
                self.assertEqual(get_memory().hicache_ratio, buffer)
                self.assertEqual(get_memory().hicache_cache_ratio, resident)

    def test_invalid_sizes_and_unsupported_modes_fail_before_allocation(self):
        for fields in (
            {"hicache_cache_ratio": 1.0},
            {"hicache_ratio": float("nan")},
            {"hicache_host_memory_mode": "hybrid", "hicache_cache_ratio": 0},
            {"hicache_host_memory_mode": "hybrid", "hicache_size": 4},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                ServerArgs(model_path="dummy", **fields).resolve_once()
        for backend, mode in (
            (None, "null"),
            ("hf3fs", "null"),
            ("mooncake", "decode"),
        ):
            args = ServerArgs(
                model_path="dummy",
                hicache_host_memory_mode="hybrid",
                hicache_storage_backend=backend,
                disaggregation_mode=mode,
            )
            args.resolve_once()
            with (
                self.subTest(backend=backend, mode=mode),
                self.assertRaises(ValueError),
            ):
                validate_hicache_host_memory_mode(args)
        args = ServerArgs(
            model_path="dummy",
            hicache_host_memory_mode="hybrid",
            hicache_storage_backend="mooncake",
            hicache_write_policy="write_back",
        )
        args.resolve_once()
        validate_hicache_host_memory_mode(args)
        self.assertEqual(
            resolution_result(args, "hicache_write_policy"), "write_through"
        )


if __name__ == "__main__":
    unittest.main()

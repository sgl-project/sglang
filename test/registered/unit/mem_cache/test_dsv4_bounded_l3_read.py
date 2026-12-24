"""Bounded FULL-only Mooncake prefetch, with simulated storage and peer ranks."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.dsv4_swa_recompute import (
    MODE_BOUNDED,
    SwaRecomputeConfig,
    effective_request_cache_salt,
)
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.mem_cache.unified_radix_cache import ComponentType, UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBoundedL3Read(CustomTestCase):
    def query(self, windows, index, enabled=True):
        swa = PoolTransfer(
            PoolName.SWA, keys=["tail"], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        state = PoolTransfer(
            PoolName.DEEPSEEK_V4_C4_STATE,
            keys=["tail"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
            indices_from_pool=PoolName.SWA,
        )
        full = [
            PoolTransfer(name, indices_from_pool=PoolName.KV)
            for name in (PoolName.DEEPSEEK_V4_C4, PoolName.DEEPSEEK_V4_C4_INDEXER)
        ]
        op = PrefetchOperation(
            CacheRequestHandle("bounded", 0),
            list(range(128 * 6)),
            pool_transfers=[swa, state, *full],
        )
        op.query_full_prefix = enabled
        store = MooncakeStore.__new__(MooncakeStore)
        store.mem_pool_host = SimpleNamespace(kv_buffer=None)
        store._get_hybrid_page_component_keys = lambda keys, t: (keys, 1)
        store._tag_keys = lambda keys: keys
        store._batch_exist = lambda keys: windows + windows + [1] * 6 + index
        cc = SimpleNamespace(page_size=128, storage_backend=store)
        hashes, tokens = HybridCacheController._storage_hit_query(cc, op)
        op.hash_value = hashes
        op.storage_hit_count = tokens
        return op

    def select(self, op, peer, pd_min_suffix=0):
        packed = []
        cc = SimpleNamespace(
            page_size=128,
            prefetch_hits_sync_groups=[],
            _all_reduce=lambda values, *_: packed.append(values),
        )
        sync = HybridCacheController._sync_prefetch_hit_query
        sync(cc, peer, peer.storage_hit_count)
        cc._all_reduce = lambda values, *_: values.copy_(torch.minimum(values, packed[0]))
        op.storage_hit_count = sync(cc, op, op.storage_hit_count)
        op.hash_value = op.hash_value[: op.storage_hit_count // 128]
        cache = SimpleNamespace(
            page_size=128,
            swa_recompute_config=SwaRecomputeConfig(
                128, 0, 128, 128, mode=MODE_BOUNDED, publish_bounded_full=True,
                pd_min_suffix=pd_min_suffix,
            ),
        )
        info = SimpleNamespace(
            comp_xfers={ComponentType.SWA: op.pool_transfers[:1]},
            prefetch_key=range(6 * 128),
        )
        UnifiedRadixCache._select_bounded_prefetch(cache, op, info)
        return info

    def test_pd_keeps_hybrid_when_suffix_reservation_eliminates_gain(self):
        op = self.query([1, 1, 1, 0, 0, 0], [1] * 6)
        peer = self.query([1] * 6, [1] * 6)
        info = self.select(op, peer, pd_min_suffix=256)
        self.assertIn(ComponentType.SWA, info.comp_xfers)
        self.assertEqual(op.storage_hit_count, 384)

    def test_no_window_and_remote_index_hole(self):
        op = self.query([0] * 6, [1] * 6)
        peer = self.query([1] * 6, [1, 1, 1, 0, 1, 1])
        info = self.select(op, peer)
        self.assertEqual(op.storage_hit_count, 384)
        self.assertEqual(op.hash_value, op.all_hash_values[:3])
        self.assertFalse(info.comp_xfers)
        self.assertEqual(
            [t.name for t in op.pool_transfers],
            [PoolName.DEEPSEEK_V4_C4, PoolName.DEEPSEEK_V4_C4_INDEXER],
        )

    def test_sparse_intersection_and_replay_tie(self):
        for pages, expected in ((4, 3), (5, 5)):
            with self.subTest(pages=pages):
                index = [1] * pages + [0] * (6 - pages)
                op = self.query([0, 0, 1, 1, 0, 0], index)
                peer = self.query([0, 0, 1, 0, 1, 0], index)
                info = self.select(op, peer)
                self.assertEqual(op.storage_hit_count, expected * 128)
                self.assertEqual(ComponentType.SWA in info.comp_xfers, expected == 3)
                self.assertEqual(len(op.pool_transfers), 4 if expected == 3 else 2)

    def test_disabled_or_missing_evidence(self):
        legacy = self.query([0] * 6, [1] * 6, enabled=False)
        self.assertEqual(legacy.query_pool_hit_pages, {PoolName.KV: 6})
        op = self.query([0] * 6, [1] * 6)
        peer = self.query([0] * 6, [0] + [1] * 5)
        self.select(op, peer)
        self.assertEqual(op.storage_hit_count, 0)

    def test_decoupled_namespace_and_full_only_transfer_shape(self):
        cfg = SwaRecomputeConfig(
            128,
            0,
            128,
            128,
            mode=MODE_BOUNDED,
            publish_bounded_full=True,
            decouple=True,
        )
        cache = SimpleNamespace(swa_recompute_config=cfg)
        salt = effective_request_cache_salt("shared", cache)
        self.assertNotEqual(salt, "shared")

        full_only = PoolTransfer(
            PoolName.DEEPSEEK_V4_C4,
            keys=["full-page"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
            indices_from_pool=PoolName.KV,
        )
        self.assertEqual(full_only.indices_from_pool, PoolName.KV)
        self.assertEqual(full_only.hit_policy, PoolHitPolicy.ALL_PAGES)


if __name__ == "__main__":
    unittest.main()

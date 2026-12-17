"""L3 storage, buffer-only host memory and prefetch tests for UnifiedRadixCache."""

import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    _OngoingPrefetch,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaPrefixIdentity,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    node_device_lock_ref,
    write_backup,
)
from sglang.test.kits.unified_radix_cache.kv_events import (
    UnifiedRadixCacheKVEventsFixtures,
)
from sglang.test.kits.unified_radix_cache.storage import (
    UnifiedRadixCacheStorageFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=28, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=28, suite="extra-a-test-1-gpu-small-amd")


class TestUnifiedRadixCacheEagleHiCacheStorageKey(
    UnifiedRadixCacheStorageFixtures, CustomTestCase
):
    cfg = CacheConfig(
        page_size=4,
        components=(ComponentType.FULL,),
        is_eagle=True,
        kv_size=64,
        max_context_len=64,
    )

    def test_l3_prefetch_uses_bigram_radix_key(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            PrefetchSubmission,
        )
        from sglang.srt.mem_cache.utils import get_hash_str

        cache, allocator, _ = build_fixture(self.cfg)
        cache.enable_storage = True
        cache.prefetch_threshold = 1
        tokens = array("q", [1, 2, 3, 4, 5, 6, 7, 8, 9])

        value = allocator.alloc(len(tokens) - 1)
        self.assertIsNotNone(value)
        cache.insert(InsertParams(key=RadixKey(tokens), value=value))
        match = cache.match_prefix(MatchPrefixParams(key=RadixKey(tokens)))
        leaf = match.last_device_node
        self.assertTrue(cache.tree_core.is_node_key_bigram(leaf))
        self.assertEqual(cache.tree_core.get_node_token_ids(leaf), list(tokens))
        self.assertEqual(len(cache.tree_core.get_hash_values(leaf)), 2)

        class FakeHostPool:
            def alloc(self, num_tokens):
                return torch.arange(num_tokens, dtype=torch.int64)

        class FakeCacheController:
            def __init__(self):
                self.mem_pool_host = FakeHostPool()
                self.prefetch_tokens_occupied = 0
                self.prefetch_args = None
                self.write_policy = "write_through"

            def prefetch_rate_limited(self):
                return False

            def get_prefetch_submission(self, rid):
                return None

            def submit_prefetch(
                self,
                handle,
                prefetch_key,
                last_hash,
                prefix_keys,
                matched_prefix_tokens,
                pool_transfers,
                assume_stored=False,
                *,
                media_identity=MediaPrefixIdentity(),
                storage_read_metadata=None,
            ):
                self.prefetch_args = (
                    handle,
                    prefetch_key,
                    last_hash,
                    prefix_keys,
                    matched_prefix_tokens,
                    pool_transfers,
                )
                return PrefetchSubmission(
                    operation=mock.Mock(assume_stored=assume_stored)
                )

        controller = FakeCacheController()
        cache.cache_controller = controller
        cache.prefetch_from_storage(
            CacheRequestHandle("req", 0), cache.root_node_handle(), tokens
        )

        _, storage_key, _, _, _, _ = controller.prefetch_args
        self.assertIsInstance(storage_key, RadixKey)
        self.assertTrue(storage_key.is_bigram)
        self.assertEqual(len(storage_key), len(tokens) - 1)

        queried_hashes = []
        running_hash = None
        for start in range(0, len(storage_key), cache.page_size):
            running_hash = get_hash_str(
                storage_key[start : start + cache.page_size], running_hash
            )
            queried_hashes.append(running_hash)
        self.assertEqual(queried_hashes, cache.tree_core.get_hash_values(leaf))

        canonical_hashes = []
        running_hash = None
        for start in range(0, len(tokens) - 1, cache.page_size):
            running_hash = get_hash_str(
                tokens[start : start + cache.page_size], running_hash
            )
            canonical_hashes.append(running_hash)
        self.assertNotEqual(canonical_hashes, cache.tree_core.get_hash_values(leaf))

    def test_decode_restore_rematch_covers_bigram_prefix(self):
        from sglang.srt.disaggregation.decode_hicache_mixin import (
            DecodeHiCacheTransferMixin,
            DecodePrefixMatch,
            HiCacheRestoreResult,
        )
        from sglang.srt.mem_cache.common import match_kv_cache

        cache, allocator, pool = build_fixture(self.cfg)
        UnifiedRadixCacheKVEventsFixtures._init_hicache(self, cache)
        stored = array("q", range(1, 18))
        value = allocator.alloc(len(stored) - 1)
        cache.insert(InsertParams(key=RadixKey(stored), value=value))
        leaf = cache.match_prefix(MatchPrefixParams(key=RadixKey(stored)))
        UnifiedRadixCacheKVEventsFixtures._backup_node(
            self, cache, leaf.last_device_node
        )
        cache.evict(EvictParams(num_tokens=len(stored) - 1))

        req = Req(
            rid="decode-eagle-restore",
            origin_input_text="",
            origin_input_ids=stored + array("q", range(100, 104)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        acquire_rows(pool, pool.state, [req])
        first = match_kv_cache(req, cache, req.origin_input_ids, cow_mamba=False)
        self.assertEqual((first.device_prefix_len, first.host_hit_length), (0, 16))
        req.lock = cache.lock(first.last_device_node)
        decode_req = SimpleNamespace(
            req=req,
            prefix_match=DecodePrefixMatch(
                prefix_indices=cache.prefix_device_indices(req),
                l2_host_hit_length=first.host_hit_length,
                l3_storage_hit_length=0,
                last_device_node=first.last_device_node,
            ),
            hicache_restore_status=HiCacheRestoreResult.PENDING,
            hicache_restore_lock=None,
        )

        queued = DecodeHiCacheTransferMixin._try_hicache_queue_load_back(
            SimpleNamespace(tree_cache=cache), decode_req
        )

        self.assertTrue(queued)
        self.assertEqual(
            decode_req.hicache_restore_status, HiCacheRestoreResult.PENDING
        )
        self.assertEqual(len(decode_req.hicache_restored_kv_indices), 16)
        cache.ready_to_load_host_cache()
        cache.cache_controller.finish_load_submissions()
        for ack in list(cache.cache_controller.ack_load_queue):
            ack.finish_event.synchronize()
        cache.loading_check()
        cache.unlock(decode_req.hicache_restore_lock)
        cache.unlock(req.lock)
        cache.sanity_check()

    def test_buffer_anchor_rematch_preserves_bigram_boundary(self):
        cache, allocator, _ = self._build_buffer_hicache_fixture(
            self._make_storage_dir()
        )
        pipeline = cache.buffer_pipeline
        extra_key = "adapter-a"
        cache_salt = "tenant-a"
        prefix_tokens = array("q", [1, 2, 3, 4, 5])
        value = allocator.alloc(len(prefix_tokens) - 1)
        self.assertIsNotNone(value)
        key = RadixKey(prefix_tokens, extra_key=extra_key, cache_salt=cache_salt)
        cache.insert(InsertParams(key=key, value=value))
        match = cache.match_prefix(MatchPrefixParams(key=key))
        self.assertEqual(match.device_prefix_len, len(prefix_tokens) - 1)
        req_id = CacheRequestHandle("bigram-anchor", 0)
        # What prefetch_from_storage registers for a bigram request anchored
        # at the matched node: the suffix key starts at the boundary token.
        cache.ongoing_prefetch[req_id] = _OngoingPrefetch(
            anchor_node_id=match.last_device_node,
            prefetch_key=RadixKey(
                array("q", [prefix_tokens[-1], 6, 7, 8, 9]),
                extra_key=extra_key,
                is_bigram=True,
                cache_salt=cache_salt,
            ),
            host_indices=None,
            operation=None,
            anchor_lock_params=None,
            comp_xfers={},
        )
        pipeline.set_prefix_ctx(
            req_id, list(prefix_tokens[:-1]), extra_key=extra_key, cache_salt=cache_salt
        )
        lock_ref = node_device_lock_ref(
            cache, match.last_device_node, ComponentType.FULL
        )
        self.assertEqual(
            pipeline.try_lock_anchor(req_id, remaining_full_tokens=1), ("locked", 4)
        )
        self.assertEqual(pipeline.anchor_locks[req_id].node_id, match.last_device_node)
        self.assertEqual(
            node_device_lock_ref(cache, match.last_device_node, ComponentType.FULL),
            lock_ref + 1,
        )
        pipeline.release_anchor_lock(req_id)
        pipeline.pop_prefix_ctx(req_id)
        cache.ongoing_prefetch.pop(req_id)
        self.assertEqual(
            node_device_lock_ref(cache, match.last_device_node, ComponentType.FULL),
            lock_ref,
        )
        cache.sanity_check()

    def test_buffer_backup_snapshot_preserves_raw_bigram_key_and_namespace(self):
        """The raw N+1 bigram tokens, the bigram flag and the (extra_key,
        cache_salt) namespace all feed the storage hash, so a snapshot that
        drops any of them backs the node up under a key no prefetch will find.
        The snapshot also owns its copy of the key: the backup runs detached
        from the tree, so a caller mutating it must not reach a later one."""
        cache, allocator, _ = build_fixture(self.cfg)
        cache.enable_storage = True
        tokens = array("q", [1, 2, 3, 4, 5, 6, 7, 8, 9])
        expected_tokens = tuple(tokens)
        key = RadixKey(tokens, extra_key="adapter-a", cache_salt="tenant-a")
        value = allocator.alloc(len(tokens) - 1)
        self.assertIsNotNone(value)
        cache.insert(InsertParams(key=key, value=value))
        leaf_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node

        snapshot = cache.tree_core.snapshot_buffer_backup(
            leaf_id, pass_prefix_keys=True
        )
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.key.token_ids, tokens)
        self.assertTrue(snapshot.key.is_bigram)
        self.assertEqual(snapshot.key.extra_key, "adapter-a")
        self.assertEqual(snapshot.key.cache_salt, "tenant-a")
        self.assertEqual(snapshot.prefix_keys, [])

        snapshot.key.token_ids[0] = -1
        fresh_snapshot = cache.tree_core.snapshot_buffer_backup(
            leaf_id, pass_prefix_keys=True
        )
        self.assertEqual(tuple(fresh_snapshot.key.token_ids), expected_tokens)

    def test_sanity_check_reads_buffer_backup_node_id_from_snapshot(self):
        """A buffer-mode backup entry keeps its node id inside the detached
        snapshot; sanity_check must read it from there while the write is in
        flight."""
        cache, allocator, _ = self._build_buffer_hicache_fixture(
            self._make_storage_dir()
        )
        tokens = array("q", [1, 2, 3, 4, 5, 6, 7, 8, 9])
        value = allocator.alloc(len(tokens) - 1)
        self.assertIsNotNone(value)
        cache.insert(InsertParams(key=RadixKey(tokens), value=value))
        leaf = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(tokens))
        ).last_device_node
        write_backup(cache, leaf)
        cache.buffer_pipeline.flush_pending_writes()
        self.assertTrue(cache.buffer_pipeline.ongoing_write_through)
        cache.sanity_check()
        self._drain_buffer_writes(cache)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()

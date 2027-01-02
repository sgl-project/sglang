"""Tests for session references on UnifiedRadixCache."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.hicache_write_back_fixtures import (
    PAGE,
    insert_seq,
    match_seq,
    write_back_cache,
)
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of


def make_params(enable_session: bool) -> CacheInitParams:
    dtype = torch.float16
    kv_pool = MHATokenToKVPool(
        size=64,
        page_size=1,
        dtype=dtype,
        head_num=2,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = TokenToKVPoolAllocator(
        size=64,
        dtype=dtype,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    req_pool = ReqToTokenPool(
        size=8,
        row_width=128,
        device="cpu",
        enable_memory_saver=False,
    )
    return CacheInitParams(
        disable=False,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        eviction_policy="lru",
        enable_session_radix_cache=enable_session,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )


def insert(cache, token_ids):
    """Insert and return the tail node; the cache boundary hands back a NodeId."""
    indices = cache.token_to_kv_pool_allocator.alloc(len(token_ids))
    node_id = cache.insert(
        InsertParams(
            key=RadixKey(array("q", token_ids)),
            value=indices.to(torch.int64),
        )
    ).last_device_node
    return cache.tree_core.node_by_id(node_id)


def match_len(cache, token_ids) -> int:
    return cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", token_ids)))
    ).device_prefix_len


def register(cache, token_ids, session_id, generation=None):
    if generation is None:
        generation = cache.ensure_session_generation(session_id)
    leaf = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", token_ids)))
    ).last_device_node
    cache.session_refs.register_session_ref(
        SimpleNamespace(
            session_id=session_id,
            session_generation=generation,
            session=None,
            origin_input_ids=array("q", token_ids),
            output_ids=array("q"),
            extra_key=None,
        ),
        leaf=leaf,
    )


class TestSessionUnifiedRadixCache(CustomTestCase):
    def setUp(self):
        self.cache = UnifiedRadixCache(make_params(enable_session=True))
        self.full = self.cache.components[ComponentType.FULL]

    def test_reopen_rejects_stale_generation(self):
        leaf = insert(self.cache, [1, 2, 3, 4])
        old_generation = self.cache.open_radix_session("s1")
        self.cache.release_radix_session("s1")
        self.cache.open_radix_session("s1")

        register(self.cache, [1, 2, 3, 4], "s1", old_generation)

        self.assertEqual(self.full.session_ref(leaf), 0)

    def test_eviction_prefers_unreferenced_full_kv(self):
        referenced = insert(self.cache, [1, 2, 3, 4])
        insert(self.cache, [7, 8, 9])
        register(self.cache, [1, 2, 3, 4], "s1")

        self.cache.evict(EvictParams(num_tokens=3))

        self.assertEqual(match_len(self.cache, [7, 8, 9]), 0)
        self.assertEqual(match_len(self.cache, [1, 2, 3, 4]), 4)
        self.assertEqual(self.full.session_ref(referenced), 1)


class TestUnifiedChildCounters(CustomTestCase):
    def test_child_counters_across_split_demote_load_back_and_drop(self):
        cache, alloc, _ = write_back_cache(
            "python", device_tokens=16 * PAGE, host_tokens=16 * PAGE
        )
        cache.load_back_threshold = 1
        tc = cache.tree_core

        # Insert shared prefix + 3 branches; split occurs on second insert.
        seq1 = [10, 11, 12, 13, 20, 21, 22, 23]
        seq2 = [10, 11, 12, 13, 30, 31, 32, 33]
        seq3 = [10, 11, 12, 13, 40, 41, 42, 43]
        insert_seq(cache, alloc, seq1)
        insert_seq(cache, alloc, seq2)
        insert_seq(cache, alloc, seq3)

        prefix_node = tc.node_by_id(match_seq(cache, [10, 11, 12, 13]).last_device_node)
        self.assertEqual(prefix_node.device_child_count, 3)
        self.assertEqual(prefix_node.queued_device_child_count, 0)
        cache.sanity_check()

        # Partial-match split on a 3-page node keeps parent counts intact
        # and initializes the split prefix node with device_child_count == 1.
        child3_id = match_seq(cache, seq3).last_device_node
        seq4 = [50, 51, 52, 53, 60, 61, 62, 63, 70, 71, 72, 73]
        insert_seq(cache, alloc, seq4)
        split_prefix = match_seq(cache, seq4[:8])
        split_node = tc.node_by_id(split_prefix.last_device_node)
        self.assertEqual(split_node.device_child_count, 1)
        cache.sanity_check()

        # Exercise mark_write_back_queued -> demote -> load_back on child3.
        child3_node = tc.node_by_id(child3_id)
        self.assertTrue(cache.backup_node_for_write_back(child3_id))
        tc.mark_write_back_queued(child3_id)
        self.assertEqual(prefix_node.queued_device_child_count, 1)
        cache._apply_eviction_result(tc.demote(child3_id))
        self.assertEqual(prefix_node.queued_device_child_count, 0)
        self.assertEqual(prefix_node.device_child_count, 2)
        self.assertFalse(child3_node.write_back_queued)
        cache.sanity_check()

        # Load-back restores child3 onto device and increments parent counter.
        self.assertTrue(cache.load_back(child3_id))
        cache.ready_to_load_host_cache()
        cache.check_hicache_events()
        self.assertEqual(prefix_node.device_child_count, 3)
        self.assertNotIn(prefix_node, tc.evictable_device_leaves)
        cache.sanity_check()

        # Exercise drop_subtree_no_host declined (host-locked child) then accepted.
        p_seq = [200, 201, 202, 203]
        c_seq = [200, 201, 202, 203, 210, 211, 212, 213]
        insert_seq(cache, alloc, p_seq)
        insert_seq(cache, alloc, c_seq)
        c_id = match_seq(cache, c_seq).last_device_node
        p_id = match_seq(cache, p_seq).last_device_node
        p_node = tc.node_by_id(p_id)
        c_node = tc.node_by_id(c_id)
        self.assertTrue(cache.backup_node_for_write_back(c_id))
        cache._apply_eviction_result(tc.demote(c_id))
        self.assertEqual(p_node.device_child_count, 0)
        self.assertIn(p_node, tc.evictable_device_leaves)

        host_lock = cache.inc_host_lock_ref(c_id).to_dec_params()
        drop_res = tc.drop_subtree_no_host(p_id)
        self.assertFalse(drop_res.is_dropped)
        self.assertIn(p_node, tc.evictable_device_leaves)
        self.assertTrue(c_node.backuped)
        cache.dec_host_lock_ref(c_id, host_lock)
        drop_res_ok = tc.drop_subtree_no_host(p_id)
        cache._apply_eviction_result(drop_res_ok)
        self.assertTrue(drop_res_ok.is_dropped)
        cache.sanity_check()

    def test_high_fanout_parent_leaf_qualification(self):
        num_children = 8
        cache, alloc, _ = write_back_cache(
            "python",
            device_tokens=(num_children + 2) * PAGE,
            host_tokens=(num_children + 2) * PAGE,
        )
        tc = cache.tree_core
        prefix = [100, 101, 102, 103]
        child_ids = []
        for i in range(num_children):
            seq = prefix + [1000 + i * PAGE + j for j in range(PAGE)]
            insert_seq(cache, alloc, seq)
            child_ids.append(match_seq(cache, seq).last_device_node)

        parent = tc.node_by_id(match_seq(cache, prefix).last_device_node)
        self.assertEqual(parent.device_child_count, num_children)
        self.assertNotIn(parent, tc.evictable_device_leaves)

        for idx, cid in enumerate(child_ids):
            self.assertTrue(cache.backup_node_for_write_back(cid))
            cache._apply_eviction_result(tc.demote(cid))
            remaining = num_children - idx - 1
            self.assertEqual(parent.device_child_count, remaining)
            if remaining > 0:
                self.assertNotIn(parent, tc.evictable_device_leaves)
            else:
                self.assertIn(parent, tc.evictable_device_leaves)
            cache.sanity_check()


if __name__ == "__main__":
    unittest.main()

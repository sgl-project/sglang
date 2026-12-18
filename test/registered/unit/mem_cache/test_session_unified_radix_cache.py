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
from sglang.srt.mem_cache.evict_policy import (
    EvictionStrategy,
    FIFOStrategy,
    FILOStrategy,
    LFUStrategy,
    LRUStrategy,
    MRUStrategy,
    PriorityStrategy,
    SLRUStrategy,
    StateCostStrategy,
    TLRUStrategy,
)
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


def make_params(
    enable_session: bool,
    eviction_policy: str = "lru",
    eviction_policy_config=None,
) -> CacheInitParams:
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
        eviction_policy=eviction_policy,
        eviction_policy_config=eviction_policy_config,
        enable_session_radix_cache=enable_session,
        tree_slots=tree_slots_of((ComponentType.FULL,)),
    )


def insert(cache, token_ids, priority: int = 0):
    """Insert and return the tail node; the cache boundary hands back a NodeId."""
    indices = cache.token_to_kv_pool_allocator.alloc(len(token_ids))
    node_id = cache.insert(
        InsertParams(
            key=RadixKey(array("q", token_ids)),
            value=indices.to(torch.int64),
            priority=priority,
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


class TestUnifiedEvictionHeapAndCounters(CustomTestCase):
    def test_persistent_heap_reorders_after_session_release(self):
        cache = UnifiedRadixCache(make_params(enable_session=True))
        full = cache.components[ComponentType.FULL]
        cache.open_radix_session("s1")
        insert(cache, [9, 10])
        insert(cache, [1, 2, 3, 4])
        # Register before inserting [5..8] so [1..4] stays older than [5..8].
        register(cache, [1, 2, 3, 4], "s1")
        insert(cache, [5, 6, 7, 8])

        # Prime the persistent heap by evicting the oldest unreferenced leaf [9, 10].
        cache.evict(EvictParams(num_tokens=2))
        self.assertIsNotNone(full._device_eviction_heap)
        self.assertEqual(match_len(cache, [9, 10]), 0)

        # Releasing s1 drops [1..4]'s priority below [5..8]; _on_session_ref_decreased
        # must re-push it so [1..4] is evicted first.
        cache.release_radix_session("s1")
        cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(match_len(cache, [1, 2, 3, 4]), 0)
        self.assertEqual(match_len(cache, [5, 6, 7, 8]), 4)
        cache.sanity_check()

        cache.reset()
        self.assertIsNone(full._device_eviction_heap)
        self.assertIsNone(full._host_eviction_heap)

    def test_non_monotonic_policies_fallback_and_host_parent_collapse(self):
        class _CustomStrategy(EvictionStrategy):
            def get_priority(self, node):
                return -node.last_access_time

        for policy, cfg in (
            ("mru", None),
            ("tlru", {"threshold": 8, "next_prompt_estimate": 4}),
            ("priority", None),
        ):
            cache = UnifiedRadixCache(
                make_params(
                    enable_session=False,
                    eviction_policy=policy,
                    eviction_policy_config=cfg,
                )
            )
            full = cache.components[ComponentType.FULL]
            self.assertFalse(full._supports_persistent_heap())
            insert(cache, [1, 2, 3, 4])
            insert(cache, [5, 6, 7, 8])
            cache.evict(EvictParams(num_tokens=4))
            self.assertIsNone(full._device_eviction_heap)
            self.assertIsNone(full._host_eviction_heap)

        # Custom strategy falls back safely without persistent heaps.
        custom_cache = UnifiedRadixCache(make_params(enable_session=False))
        custom_cache.tree_core.eviction_strategy = _CustomStrategy()
        custom_full = custom_cache.components[ComponentType.FULL]
        self.assertFalse(custom_full._supports_persistent_heap())
        insert(custom_cache, [1, 2, 3, 4])
        insert(custom_cache, [5, 6, 7, 8])
        match_len(custom_cache, [1, 2, 3, 4])
        custom_cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(match_len(custom_cache, [1, 2, 3, 4]), 0)
        self.assertEqual(match_len(custom_cache, [5, 6, 7, 8]), 4)
        self.assertIsNone(custom_full._device_eviction_heap)

        # MRU: touching older leaf A makes A most recently used -> evicts A.
        mru_cache = UnifiedRadixCache(
            make_params(enable_session=False, eviction_policy="mru")
        )
        insert(mru_cache, [1, 2, 3, 4])
        insert(mru_cache, [5, 6, 7, 8])
        mru_cache.evict(EvictParams(num_tokens=0))
        self.assertEqual(match_len(mru_cache, [1, 2, 3, 4]), 4)
        mru_cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(match_len(mru_cache, [1, 2, 3, 4]), 0)
        self.assertEqual(match_len(mru_cache, [5, 6, 7, 8]), 4)

        # Priority: lower numeric priority is evicted before older higher priority.
        prio_cache = UnifiedRadixCache(
            make_params(enable_session=False, eviction_policy="priority")
        )
        insert(prio_cache, [1, 2, 3, 4], priority=5)
        insert(prio_cache, [5, 6, 7, 8], priority=1)
        prio_cache.evict(EvictParams(num_tokens=4))
        self.assertEqual(match_len(prio_cache, [5, 6, 7, 8]), 0)
        self.assertEqual(match_len(prio_cache, [1, 2, 3, 4]), 4)

        # Mid-loop host leaf parent collapse under non-monotonic MRU:
        # Build prefix [1..4] + child [5..8] (both demoted to host) and sibling
        # branch [101..104], then make child [5..8] and prefix [1..4] the newest
        # accesses; evict_host(2*PAGE) must evict child first and then its
        # newly-exposed parent (not older [101..104]).
        hc, halloc, _ = write_back_cache(
            "python", device_tokens=8 * PAGE, host_tokens=8 * PAGE
        )
        hc.tree_core.eviction_strategy = MRUStrategy()
        hc_full = hc.components[ComponentType.FULL]
        self.assertFalse(hc_full._supports_persistent_heap())
        seq_parent = [1, 2, 3, 4]
        seq_child = [1, 2, 3, 4, 5, 6, 7, 8]
        seq_other = [101, 102, 103, 104]
        insert_seq(hc, halloc, seq_parent)
        insert_seq(hc, halloc, seq_child)
        insert_seq(hc, halloc, seq_other)
        # Demote all three nodes to host while preserving tree hierarchy.
        hc.evict(EvictParams(num_tokens=3 * PAGE))
        # Touch seq_other first, then seq_child last so child + parent are MRU.
        match_seq(hc, seq_other)
        match_seq(hc, seq_child)
        hc.evict_host(2 * PAGE)
        self.assertEqual(match_seq(hc, seq_child).host_hit_length, 0)
        self.assertEqual(match_seq(hc, seq_parent).host_hit_length, 0)
        self.assertEqual(match_seq(hc, seq_other).host_hit_length, PAGE)
        self.assertIsNone(hc_full._host_eviction_heap)
        hc.sanity_check()

    def test_device_and_queued_child_counters_across_lifecycle(self):
        cache, alloc, _ = write_back_cache(
            "python", device_tokens=16 * PAGE, host_tokens=16 * PAGE
        )
        cache.load_back_threshold = 1
        tc = cache.tree_core

        # Insert shared prefix + 2 branches; split occurs on second insert.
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

        # Exercise drop_subtree_no_host declined path:
        # Build parent P (unbacked device-only) -> host-only child C (host-locked),
        # decline drop_subtree_no_host(P), unlock C, then verify subsequent evict works.
        p_seq = [200, 201, 202, 203]
        c_seq = [200, 201, 202, 203, 210, 211, 212, 213]
        insert_seq(cache, alloc, p_seq)
        insert_seq(cache, alloc, c_seq)
        c_id = match_seq(cache, c_seq).last_device_node
        p_id = match_seq(cache, p_seq).last_device_node
        p_node = tc.node_by_id(p_id)
        c_node = tc.node_by_id(c_id)
        # Back up and demote C only, leaving P device-resident and unbacked.
        self.assertTrue(cache.backup_node_for_write_back(c_id))
        demote_res = tc.demote(c_id)
        cache._apply_eviction_result(demote_res)
        self.assertEqual(p_node.device_child_count, 0)
        self.assertIn(p_node, tc.evictable_device_leaves)

        # Prime persistent heap, then pin host-only C and decline drop on P.
        full = cache.components[ComponentType.FULL]
        cache.evict(EvictParams(num_tokens=PAGE))
        self.assertIsNotNone(full._device_eviction_heap)
        host_lock = cache.inc_host_lock_ref(c_id).to_dec_params()
        drop_res = tc.drop_subtree_no_host(p_id)
        self.assertFalse(drop_res.is_dropped)
        # Simulate declined leaf re-admission at end of walk or directly.
        self.assertIn(p_node, tc.evictable_device_leaves)
        self.assertFalse(c_node.backuped is False)
        cache.dec_host_lock_ref(c_id, host_lock)
        drop_res_ok = tc.drop_subtree_no_host(p_id)
        cache._apply_eviction_result(drop_res_ok)
        self.assertTrue(drop_res_ok.is_dropped)
        cache.sanity_check()


class TestMonotonicPriorityContract(unittest.TestCase):
    def test_monotonic_priority_flags(self):
        for cls in (
            LRUStrategy,
            LFUStrategy,
            FIFOStrategy,
            FILOStrategy,
            StateCostStrategy,
            SLRUStrategy,
        ):
            self.assertTrue(cls.monotonic_priority, f"{cls.__name__} must be monotonic")

        for cls in (EvictionStrategy, MRUStrategy, TLRUStrategy, PriorityStrategy):
            self.assertFalse(
                cls.monotonic_priority, f"{cls.__name__} must not be monotonic"
            )

    def test_custom_strategy_defaults_to_non_monotonic(self):
        class _CustomStrategy(EvictionStrategy):
            def get_priority(self, node):
                return -node.last_access_time

        self.assertFalse(_CustomStrategy.monotonic_priority)
        self.assertFalse(_CustomStrategy().monotonic_priority)


if __name__ == "__main__":
    unittest.main()

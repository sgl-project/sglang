"""Tests for session references on UnifiedRadixCache."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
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
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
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

    def test_explicit_rust_selection_uses_python_session_semantics(self):
        with envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override("rust"):
            cache = UnifiedRadixCache(make_params(enable_session=True))
        self.assertEqual(cache._tree_core_backend, "python")
        self.assertIsInstance(cache.tree_core, UnifiedTreeCore)
        leaf = insert(cache, [1, 2, 3, 4])
        generation = cache.open_radix_session("fallback")
        register(cache, [1, 2, 3, 4], "fallback", generation)
        full = cache.components[ComponentType.FULL]
        self.assertEqual(full.session_ref(leaf), 1)
        cache.release_radix_session("fallback")
        self.assertEqual(full.session_ref(leaf), 0)
        cache.sanity_check()

    def test_register_and_release_update_full_component_reference(self):
        leaf = insert(self.cache, [1, 2, 3, 4])
        generation = self.cache.open_radix_session("s1")

        register(self.cache, [1, 2, 3, 4], "s1", generation)
        self.assertEqual(self.full.session_ref(leaf), 1)

        self.cache.release_radix_session("s1")
        self.assertEqual(self.full.session_ref(leaf), 0)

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

    def test_swa_find_reusable_session_leaf_walks_top_down(self):
        """SWAComponent.create_match_validator is stateful (top-down); walking
        bottom-up produced both false positives after a gap and false negatives
        for short root-adjacent prefixes."""
        from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent

        root = SimpleNamespace(parent=None, key=RadixKey(array("q")), component_data={})
        swa = SWAComponent.__new__(SWAComponent)
        swa.component_type = ComponentType.SWA
        swa.sliding_window_size = 16
        swa.gates_prefix_match = True
        swa.tree_core = SimpleNamespace(root_node=root)

        def _make_node(nid, parent, length, *, swa_live):
            return SimpleNamespace(
                id=nid,
                parent=parent,
                key=RadixKey(array("q", range(nid * 100, nid * 100 + length))),
                evicted=False,
                backuped=False,
                component_data={
                    ComponentType.FULL: SimpleNamespace(
                        value=torch.arange(length, dtype=torch.int64), host_value=None
                    ),
                    ComponentType.SWA: SimpleNamespace(
                        value=(
                            torch.arange(length, dtype=torch.int64)
                            if swa_live
                            else None
                        ),
                        host_value=None,
                    ),
                },
            )

        # Case 1 (false positive before fix): C only has 4 SWA tokens after gap B,
        # so C is NOT a valid match boundary; must fall back to A.
        node_a = _make_node(1, root, 20, swa_live=True)
        node_b = _make_node(2, node_a, 20, swa_live=False)
        node_c = _make_node(3, node_b, 4, swa_live=True)
        self.assertIs(swa._find_reusable_session_leaf(node_c), node_a)

        # Case 2 (false negative before fix): A2 is directly under root (no gap),
        # so A2 IS a valid match boundary despite len=8 < window=16.
        node_a2 = _make_node(4, root, 8, swa_live=True)
        node_b2 = _make_node(5, node_a2, 20, swa_live=False)
        self.assertIs(swa._find_reusable_session_leaf(node_b2), node_a2)

        # Case 3 (recovery after gap): C3 (len=10) is rejected after gap B3,
        # but continuing to D3 (len=8) reaches 18 >= window=16 and recovers D3.
        node_a3 = _make_node(6, root, 20, swa_live=True)
        node_b3 = _make_node(7, node_a3, 20, swa_live=False)
        node_c3 = _make_node(8, node_b3, 10, swa_live=True)
        node_d3 = _make_node(9, node_c3, 8, swa_live=True)
        self.assertIs(swa._find_reusable_session_leaf(node_d3), node_d3)


if __name__ == "__main__":
    unittest.main()

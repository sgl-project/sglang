"""CPU-only tests for allocation-aware UnifiedRadixCache eviction."""

import unittest
from unittest.mock import MagicMock

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import index_slots

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestUnifiedRadixAllocationEviction(CustomTestCase):
    @staticmethod
    def _build_cache(*, collateral_capacity_gain: int):
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.tree_components = (ComponentType.FULL, ComponentType.MAMBA)
        index_slots(cache, cache.tree_components)
        cache.is_swa_enabled = False
        cache.evicts_by_joint_lru = False
        cache.cache_controller = None
        cache.metrics_collector = None
        cache.tree_core = MagicMock()
        cache.tree_core.full_evictable_size.return_value = 80
        cache.tree_core.component_evictable_size.side_effect = lambda ct: (
            cache.tree_core.full_evictable_size.return_value
        )

        capacity = {"available": 30}
        allocator = MagicMock()
        allocator.available_size.side_effect = lambda: capacity["available"]
        allocator.owner_available_size.side_effect = lambda: capacity["available"]
        # Pools that share no memory: the tree walks each target itself.
        allocator.pools_share_memory = False
        cache.token_to_kv_pool_allocator = allocator
        cache.req_to_token_pool = MagicMock()

        leaf_count = {"value": 0}

        def next_node(component_type, tracker):
            if tracker[component_type] >= 70:
                return None, False
            return leaf_count["value"] + 1, True

        def evict_leaf(_node_id, tracker):
            leaf_count["value"] += 1
            tracker[ComponentType.FULL] += 20
            tracker[ComponentType.MAMBA] += 1
            capacity["available"] += (
                collateral_capacity_gain if leaf_count["value"] == 1 else 20
            )
            return None

        cache._evict_device_next_node = MagicMock(side_effect=next_node)
        cache._evict_device_leaf = MagicMock(side_effect=evict_leaf)
        return cache, capacity, leaf_count

    def test_allocation_eviction_stops_when_shared_capacity_is_sufficient(self):
        cache, capacity, leaf_count = self._build_cache(collateral_capacity_gain=70)

        # 30 available: a 100-token demand is 70 short.
        result = cache.evict_for_alloc(KVDemand(full_tokens=100))

        self.assertEqual(capacity["available"], 100)
        self.assertEqual(leaf_count["value"], 1)
        self.assertEqual(result.num_tokens_evicted, 20)
        self.assertEqual(result.mamba_num_evicted, 1)

    def test_allocation_eviction_runs_to_the_target_when_frees_stay_hidden(self):
        """An allocator can hide freed pages behind a clamp or page rounding, so
        freeing exactly the shortfall may leave the demand unmet; an
        allocation-driven FULL walk must keep going until the demand fits."""
        cache, capacity, leaf_count = self._build_cache(collateral_capacity_gain=0)
        cache.tree_core.full_evictable_size.return_value = 60
        quota = {}
        cache.tree_core.evict_device_start.side_effect = quota.__setitem__

        def next_node(component_type, tracker):
            # The tree yields victims only up to the quota the walk opened with.
            if tracker[component_type] >= quota[component_type]:
                return None, False
            return leaf_count["value"] + 1, True

        cache._evict_device_next_node.side_effect = next_node

        # 30 available: a 50-token demand is 20 short.
        result = cache.evict_for_alloc(KVDemand(full_tokens=50))

        self.assertEqual(leaf_count["value"], 2)
        self.assertEqual(capacity["available"], 50)
        self.assertEqual(result.num_tokens_evicted, 40)
        cache.tree_core.evict_device_start.assert_called_once_with(
            ComponentType.FULL, 60
        )

    def test_explicit_evict_preserves_component_count_semantics(self):
        cache, _, leaf_count = self._build_cache(collateral_capacity_gain=70)

        result = cache.evict(EvictParams(num_tokens=70))

        self.assertEqual(leaf_count["value"], 4)
        self.assertEqual(result.num_tokens_evicted, 80)
        self.assertEqual(result.mamba_num_evicted, 4)

    def test_mamba_allocation_counts_collateral_full_capacity(self):
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.tree_components = (ComponentType.FULL, ComponentType.MAMBA)
        index_slots(cache, cache.tree_components)
        cache.is_swa_enabled = False
        cache.cache_controller = None
        cache.metrics_collector = None
        cache.tree_core = MagicMock()
        cache.tree_core.component_evictable_size.return_value = 3
        cache.token_to_kv_pool_allocator = MagicMock()
        cache.token_to_kv_pool_allocator.pools_share_memory = False

        capacity = {"available": 0}
        mamba_allocator = MagicMock()
        mamba_allocator.schedulable_available_size.side_effect = lambda: capacity[
            "available"
        ]
        cache.token_to_kv_pool_allocator.state_slots = mamba_allocator
        cache.req_to_token_pool = MagicMock()

        def next_node(component_type, tracker):
            return (None, False) if tracker[component_type] >= 3 else (1, True)

        def evict_leaf(_node_id, tracker):
            tracker[ComponentType.FULL] += 20
            tracker[ComponentType.MAMBA] += 1
            capacity["available"] += 3
            return None

        cache._evict_device_next_node = MagicMock(side_effect=next_node)
        cache._evict_device_leaf = MagicMock(side_effect=evict_leaf)

        result = cache.evict_for_alloc(KVDemand(state_slots=3))

        self.assertEqual(capacity["available"], 3)
        self.assertEqual(result.num_tokens_evicted, 20)
        self.assertEqual(result.mamba_num_evicted, 1)

    def test_state_allocation_eviction_runs_to_target_when_pinned_slots_delay_reuse(
        self,
    ):
        """A pinned state slot frees no pool slot immediately; when an external
        linker can pin device slots, allocation-driven TREE_STATE eviction must
        walk past the request quota until the demanded slot fits."""
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.tree_components = (ComponentType.FULL, ComponentType.MAMBA)
        index_slots(cache, cache.tree_components)
        cache.is_swa_enabled = False
        cache.cache_controller = None
        cache.metrics_collector = None
        cache.linker = MagicMock(cache_linker=MagicMock(publishes_inserted_kv=True))
        cache.tree_core = MagicMock()
        cache.tree_core.component_evictable_size.return_value = 4
        quota = {}
        cache.tree_core.evict_device_start.side_effect = quota.__setitem__

        capacity = {"available": 0}
        mamba_allocator = MagicMock()
        mamba_allocator.schedulable_available_size.side_effect = lambda: capacity[
            "available"
        ]
        cache.token_to_kv_pool_allocator = MagicMock()
        cache.token_to_kv_pool_allocator.pools_share_memory = False
        cache.token_to_kv_pool_allocator.state_slots = mamba_allocator
        cache.req_to_token_pool = MagicMock()

        evicted_leaves = {"count": 0}

        def next_node(component_type, tracker):
            if tracker[component_type] >= quota[component_type]:
                return None, False
            return evicted_leaves["count"] + 1, True

        def evict_leaf(_node_id, tracker):
            evicted_leaves["count"] += 1
            tracker[ComponentType.MAMBA] += 1
            # First victim is peer-pinned (0 slots immediately freed); second frees 1.
            if evicted_leaves["count"] >= 2:
                capacity["available"] += 1
            return None

        cache._evict_device_next_node = MagicMock(side_effect=next_node)
        cache._evict_device_leaf = MagicMock(side_effect=evict_leaf)

        # Demand of 1 would stop at 0 available slots under quota=1 without to_target.
        result = cache.evict_for_alloc(KVDemand(state_slots=1))

        self.assertEqual(evicted_leaves["count"], 2)
        self.assertEqual(capacity["available"], 1)
        self.assertEqual(result.mamba_num_evicted, 2)
        cache.tree_core.evict_device_start.assert_called_once_with(
            ComponentType.MAMBA, 4
        )

    def test_state_allocation_eviction_stops_at_request_quota_without_pinned_slots(
        self,
    ):
        """Without a peer-pinning linker (e.g. int8 Mamba checkpoints whose
        eviction returns slots to a separate checkpoint pool rather than the
        active pool), TREE_STATE eviction must not sweep every evictable leaf."""
        cache = object.__new__(UnifiedRadixCache)
        cache.disable = False
        cache.tree_components = (ComponentType.FULL, ComponentType.MAMBA)
        index_slots(cache, cache.tree_components)
        cache.is_swa_enabled = False
        cache.cache_controller = None
        cache.metrics_collector = None
        cache.linker = None
        cache.tree_core = MagicMock()
        cache.tree_core.component_evictable_size.return_value = 4
        quota = {}
        cache.tree_core.evict_device_start.side_effect = quota.__setitem__

        mamba_allocator = MagicMock()
        # Active pool stays empty when checkpoint eviction frees only ckpt slots.
        mamba_allocator.schedulable_available_size.return_value = 0
        cache.token_to_kv_pool_allocator = MagicMock()
        cache.token_to_kv_pool_allocator.pools_share_memory = False
        cache.token_to_kv_pool_allocator.state_slots = mamba_allocator
        cache.req_to_token_pool = MagicMock()

        evicted_leaves = {"count": 0}

        def next_node(component_type, tracker):
            if tracker[component_type] >= quota[component_type]:
                return None, False
            return evicted_leaves["count"] + 1, True

        def evict_leaf(_node_id, tracker):
            evicted_leaves["count"] += 1
            tracker[ComponentType.MAMBA] += 1
            return None

        cache._evict_device_next_node = MagicMock(side_effect=next_node)
        cache._evict_device_leaf = MagicMock(side_effect=evict_leaf)

        result = cache.evict_for_alloc(KVDemand(state_slots=1))

        self.assertEqual(evicted_leaves["count"], 1)
        self.assertEqual(result.mamba_num_evicted, 1)
        cache.tree_core.evict_device_start.assert_called_once_with(
            ComponentType.MAMBA, 1
        )

    def test_has_pinned_device_slots_and_mamba_evictable_size_excludes_pinned(self):
        cache = object.__new__(UnifiedRadixCache)
        cache.tree_core = MagicMock()
        cache.tree_core.mamba_evictable_size.return_value = 5
        cache.linker = None
        self.assertFalse(cache.has_pinned_device_slots)
        self.assertEqual(cache.mamba_evictable_size(include_pinned=False), 5)

        class DefaultLinker(UnifiedCacheLinker):
            def lookup(self, rid, transfers, key=None, device_hit_len=None):
                return []

            def load(self, rid, transfers):
                return False

            def start_layer_wise_loading(self):
                return 0

            def finish_layer_wise_loading(self, counter_index):
                return True

            def cancel_queued_load(self, rid):
                return False

            def offload(self, node_id, transfers, session_id=None):
                return False

            def num_completed_offloads(self):
                return 0

            def pop_completed_offload(self):
                return True

            def reset(self):
                pass

            def close(self):
                pass

        default_linker = DefaultLinker()
        cache.linker = MagicMock(cache_linker=default_linker)
        self.assertFalse(cache.has_pinned_device_slots)
        self.assertEqual(default_linker.pinned_slots(PoolName.MAMBA), 0)
        self.assertEqual(cache.mamba_evictable_size(include_pinned=False), 5)

        class PinnedLinker(DefaultLinker):
            publishes_inserted_kv = True

            def __init__(self, pinned):
                self._pinned = pinned

            def pinned_slots(self, pool):
                return self._pinned if pool == PoolName.MAMBA else 0

        cache.linker = MagicMock(cache_linker=PinnedLinker(3))
        self.assertTrue(cache.has_pinned_device_slots)
        self.assertEqual(cache.mamba_evictable_size(include_pinned=True), 5)
        self.assertEqual(cache.mamba_evictable_size(include_pinned=False), 2)

        cache.linker = MagicMock(cache_linker=PinnedLinker(9))
        self.assertEqual(cache.mamba_evictable_size(include_pinned=False), 0)


if __name__ == "__main__":
    unittest.main()

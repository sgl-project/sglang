"""CPU-only unit tests for host Mamba LRU refresh and state_cost eviction on Python and Rust cores."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import CacheTransferPhase
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
    resolve_tree_core_backend,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import slot_of, tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _key(tokens: list[int]) -> RadixKey:
    return RadixKey(array("q", tokens))


def _pump_insert(core, params: InsertParams):
    step = core.begin_insert(params)
    while step.result is None:
        step = core.resume_insert()
    return step.result


def _make_tree_core(
    backend: str,
    *,
    use_state_cost: bool,
    host_only: bool = True,
    cost_config: dict | None = None,
):
    allocator = Mock()
    allocator.device = torch.device("cpu")
    allocator.hands_out_virtual_ids = False
    rtp = Mock(spec=HybridReqToTokenPool)
    rtp.holds_state_slots = True

    params = CacheInitParams(
        disable=False,
        req_to_token_pool=rtp,
        token_to_kv_pool_allocator=allocator,
        page_size=1,
        enable_mamba_extra_buffer=True,
        eviction_policy="state_cost" if use_state_cost else "lru",
        eviction_policy_config=(
            {"d": 1.0, "e": 0.0} if cost_config is None else cost_config
        )
        if use_state_cost
        else None,
        tree_slots=tree_slots_of(
            (ComponentType.FULL, ComponentType.MAMBA),
            checkpoint_interval=256,
        ),
    )

    with (
        get_context().override_server_args(
            enable_hierarchical_cache=True,
            _mamba_cache_chunk_size=256,
            mamba_max_states_per_path=-1,
        ),
        envs.SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT.override(host_only),
    ):
        if backend == "rust":
            if resolve_tree_core_backend("rust", params) != "rust":
                return None
            core = RustUnifiedTreeCore(params)
        else:
            cache = SimpleNamespace(
                token_to_kv_pool_allocator=allocator,
                enable_session_radix_cache=False,
                tree_components=(ComponentType.FULL, ComponentType.MAMBA),
            )
            components = {
                ComponentType.FULL: FullComponent(
                    cache, params, slot_of(params, ComponentType.FULL)
                ),
                ComponentType.MAMBA: MambaComponent(
                    cache, params, slot_of(params, ComponentType.MAMBA)
                ),
            }
            core = UnifiedTreeCore(params, components)
            cache.tree_core = core
    core.set_hicache_enabled()
    return core


class TestMambaHostEviction(CustomTestCase):
    tree_core_backend = "python"

    def _make_core(
        self,
        *,
        use_state_cost: bool,
        host_only: bool = True,
        cost_config: dict | None = None,
    ):
        core = _make_tree_core(
            self.tree_core_backend,
            use_state_cost=use_state_cost,
            host_only=host_only,
            cost_config=cost_config,
        )
        if core is None:
            self.skipTest("Rust TreeCore backend unavailable in this environment")
        return core

    def _insert_host_checkpoint(self, core, tokens: list[int], slot_id: int):
        kv = torch.arange(
            slot_id * 1000, slot_id * 1000 + len(tokens), dtype=torch.int64
        )
        res = _pump_insert(
            core,
            InsertParams(
                key=_key(tokens),
                value=kv,
                mamba_host_value=torch.tensor([slot_id], dtype=torch.int64),
            ),
        )
        return res

    def _insert_device_checkpoint(self, core, tokens: list[int], slot_id: int):
        kv = torch.arange(
            slot_id * 1000, slot_id * 1000 + len(tokens), dtype=torch.int64
        )
        return _pump_insert(
            core,
            InsertParams(
                key=_key(tokens),
                value=kv,
                mamba_value=torch.tensor([slot_id], dtype=torch.int64),
            ),
        )

    def _resumes_at_end(self, core, tokens: list[int]) -> bool:
        res = core.match_prefix(MatchPrefixParams(key=_key(tokens)))
        return res.device_prefix_len + res.host_hit_length == len(tokens)

    def _drain_eviction(self, res):
        res.device_frees.clear()
        res.host_frees.clear()
        res.cache_actions.clear()
        return res

    def _evict_host(self, core, count: int) -> int:
        res = self._drain_eviction(core.drive_host_eviction(ComponentType.MAMBA, count))
        return res.tracker[ComponentType.MAMBA]

    def test_match_end_refreshes_host_lru_and_handles_host_locked_node(self):
        """A cache hit on a host-only Mamba checkpoint must move it to MRU in
        host_lru so hot prefixes are not evicted in FIFO order, and matching a
        currently host-locked node (removed from host_lru) must not crash."""
        core = self._make_core(use_state_cost=False)
        hot_key = list(range(100, 120))
        cold_key = list(range(200, 220))
        hot_node = self._insert_host_checkpoint(
            core, hot_key, slot_id=1
        ).last_device_node
        cold_node = self._insert_host_checkpoint(
            core, cold_key, slot_id=2
        ).last_device_node

        self.assertTrue(self._resumes_at_end(core, hot_key))
        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertTrue(
            core.component_has_host_value_only(hot_node, ComponentType.MAMBA)
        )
        self.assertFalse(
            core.component_has_host_value_only(cold_node, ComponentType.MAMBA)
        )

        # Host-locking detaches `hot_node` from host_lru; MATCH_END must be safe.
        lock = core.inc_host_lock_ref(hot_node)
        self.assertTrue(self._resumes_at_end(core, hot_key))
        core.dec_host_lock_ref(hot_node, lock.to_dec_params())
        core.sanity_check([], [])

    def test_reinsert_existing_host_checkpoint_refreshes_host_lru(self):
        """Re-inserting an already-present host checkpoint must refresh host_lru."""
        core = self._make_core(use_state_cost=False)
        first_key = list(range(100, 110))
        second_key = list(range(200, 210))
        first = self._insert_host_checkpoint(
            core, first_key, slot_id=1
        ).last_device_node
        second = self._insert_host_checkpoint(
            core, second_key, slot_id=2
        ).last_device_node

        dup = self._insert_host_checkpoint(core, first_key, slot_id=99)
        self.assertTrue(dup.mamba_exist)

        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertTrue(core.component_has_host_value_only(first, ComponentType.MAMBA))
        self.assertFalse(
            core.component_has_host_value_only(second, ComponentType.MAMBA)
        )
        core.sanity_check([], [])

    def test_host_state_cost_evicts_shallow_before_older_deep(self):
        """Under state_cost, host Mamba eviction sacrifices a newer shallow
        checkpoint before an older deep checkpoint that costs far more to rebuild."""
        core = self._make_core(use_state_cost=True)
        deep_key = list(range(1000, 1400))
        shallow_key = list(range(100))
        deep = self._insert_host_checkpoint(core, deep_key, slot_id=1).last_device_node
        shallow = self._insert_host_checkpoint(
            core, shallow_key, slot_id=2
        ).last_device_node

        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertFalse(
            core.component_has_host_value_only(shallow, ComponentType.MAMBA)
        )
        self.assertTrue(core.component_has_host_value_only(deep, ComponentType.MAMBA))
        core.sanity_check([], [])

    def test_host_state_cost_recomputes_gain_when_parent_evicted_mid_walk(self):
        """Evicting a shallower ancestor raises its descendant's rebuild cost
        from token 0, so the descendant must outrank an unrelated mid-depth state."""
        core = self._make_core(use_state_cost=True)
        parent_key = list(range(100))
        child_key = list(range(200))
        lone_key = list(range(1000, 1150))
        parent = self._insert_host_checkpoint(
            core, parent_key, slot_id=1
        ).last_device_node
        child = self._insert_host_checkpoint(
            core, child_key, slot_id=2
        ).last_device_node
        lone = self._insert_host_checkpoint(core, lone_key, slot_id=3).last_device_node

        # Gains start as parent=100, child=100, lone=150. Evicting parent raises child to 200.
        self.assertEqual(self._evict_host(core, 2), 2)
        self.assertFalse(
            core.component_has_host_value_only(parent, ComponentType.MAMBA)
        )
        self.assertFalse(core.component_has_host_value_only(lone, ComponentType.MAMBA))
        self.assertTrue(core.component_has_host_value_only(child, ComponentType.MAMBA))
        core.sanity_check([], [])

    def test_host_state_cost_shallower_checkpoint_lowers_descendant_gain(self):
        """Caching a shallower checkpoint (host or device) above a deeper host
        checkpoint lowers its rebuild cost, so cached gains and the persistent
        heap must invalidate and evict the descendant before a costlier lone state."""
        for ancestor_is_device in (False, True):
            with self.subTest(ancestor_is_device=ancestor_is_device):
                core = self._make_core(use_state_cost=True)
                parent_key = list(range(150))
                child_key = list(range(200))
                lone_key = list(range(1000, 1120))
                victim_key = list(range(2000, 2030))

                child = self._insert_host_checkpoint(
                    core, child_key, slot_id=1
                ).last_device_node
                lone = self._insert_host_checkpoint(
                    core, lone_key, slot_id=2
                ).last_device_node
                self._insert_host_checkpoint(core, victim_key, slot_id=3)
                # Evict victim (gain=30) so child (gain=200) and lone (gain=120) cache gains.
                self.assertEqual(self._evict_host(core, 1), 1)

                # Adding a shallower checkpoint at 150 drops child's rebuild gap to 50 < lone(120).
                if ancestor_is_device:
                    self._insert_device_checkpoint(core, parent_key, slot_id=10)
                else:
                    self._insert_host_checkpoint(core, parent_key, slot_id=10)

                self.assertEqual(self._evict_host(core, 1), 1)
                self.assertFalse(
                    core.component_has_host_value_only(child, ComponentType.MAMBA)
                )
                self.assertTrue(
                    core.component_has_host_value_only(lone, ComponentType.MAMBA)
                )
                core.sanity_check([], [])

    def test_host_state_cost_watermark_aging_and_restamp(self):
        """Matching, unlocking, or re-inserting a host checkpoint restamps it at
        the current host watermark so active sessions outlive older unused ones."""
        for how in ("match", "release", "reinsert"):
            with self.subTest(how=how):
                core = self._make_core(use_state_cost=True)
                unused_key = list(range(1000, 1150))
                used_key = list(range(2000, 2120))
                victim_key = list(range(3000, 3100))

                unused = self._insert_host_checkpoint(
                    core, unused_key, slot_id=1
                ).last_device_node
                used = self._insert_host_checkpoint(
                    core, used_key, slot_id=2
                ).last_device_node
                self._insert_host_checkpoint(core, victim_key, slot_id=3)
                # Advance host watermark to 100.
                self.assertEqual(self._evict_host(core, 1), 1)

                if how == "match":
                    self.assertTrue(self._resumes_at_end(core, used_key))
                elif how == "release":
                    lock = core.inc_host_lock_ref(used)
                    core.dec_host_lock_ref(used, lock.to_dec_params())
                else:
                    dup = self._insert_host_checkpoint(core, used_key, slot_id=99)
                    self.assertTrue(dup.mamba_exist)

                # `used` now has priority 100 + 120 = 220 > `unused` (0 + 150 = 150).
                self.assertEqual(self._evict_host(core, 1), 1)
                self.assertFalse(
                    core.component_has_host_value_only(unused, ComponentType.MAMBA)
                )
                self.assertTrue(
                    core.component_has_host_value_only(used, ComponentType.MAMBA)
                )
                core.sanity_check([], [])

    def test_host_state_cost_demotion_prefetch_atomic_host_leaf_and_reset(self):
        """Regular HiCache GPU->host demotion and storage prefetch enter host
        state_cost eviction, evict host leaves atomically, and reset cleanly."""
        core = self._make_core(use_state_cost=True, host_only=False)
        deep_key = list(range(100, 120))
        deep = self._insert_device_checkpoint(
            core, deep_key, slot_id=1
        ).last_device_node
        core.commit_backup(
            deep,
            torch.arange(500, 520, dtype=torch.int64),
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([51], dtype=torch.int64),
                    )
                ]
            },
        )
        self._drain_eviction(core.demote(deep))

        root = core.root_node_handle()
        shallow_key = list(range(200, 205))
        insert_res = core.insert_host(
            root,
            _key(shallow_key),
            torch.arange(600, 605, dtype=torch.int64),
            [f"h{i}" for i in range(5)],
        )
        cache_actions = []
        core.commit_hicache_transfers(
            root,
            CacheTransferPhase.PREFETCH,
            {
                ComponentType.MAMBA: [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([52], dtype=torch.int64),
                    )
                ]
            },
            cache_actions=cache_actions,
            insert_result=insert_res,
            pool_storage_result=PoolTransferResult(
                kv_hit_pages=5,
                extra_pool_hit_pages={PoolName.MAMBA: 1},
            ),
        )

        # Shallow host leaf (gain=5) must evict atomically before demoted deep leaf (gain=20).
        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertFalse(self._resumes_at_end(core, shallow_key))
        self.assertTrue(core.component_has_host_value_only(deep, ComponentType.MAMBA))
        core.sanity_check([], [])

        # Reset must clear host watermark and heap so fresh host leaves evict cleanly.
        core.reset()
        if self.tree_core_backend == "python":
            mamba = core.components_by_type[ComponentType.MAMBA]
            self.assertEqual(mamba._device_cost.watermark, 0.0)
            self.assertEqual(mamba._host_cost.watermark, 0.0)
            self.assertEqual(mamba._host_cost.heap, [])

        root = core.root_node_handle()
        for prefix_base, length, slot in ((300, 15, 61), (400, 5, 62)):
            key = list(range(prefix_base, prefix_base + length))
            ins = core.insert_host(
                root,
                _key(key),
                torch.arange(
                    prefix_base * 10, prefix_base * 10 + length, dtype=torch.int64
                ),
                [f"r{prefix_base}_{i}" for i in range(length)],
            )
            core.commit_hicache_transfers(
                root,
                CacheTransferPhase.PREFETCH,
                {
                    ComponentType.MAMBA: [
                        PoolTransfer(
                            name=PoolName.MAMBA,
                            host_indices=torch.tensor([slot], dtype=torch.int64),
                        )
                    ]
                },
                cache_actions=[],
                insert_result=ins,
                pool_storage_result=PoolTransferResult(
                    kv_hit_pages=length,
                    extra_pool_hit_pages={PoolName.MAMBA: 1},
                ),
            )
        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertFalse(self._resumes_at_end(core, list(range(400, 405))))
        self.assertTrue(self._resumes_at_end(core, list(range(300, 315))))
        core.sanity_check([], [])

    def test_host_state_cost_persistent_heap_compacts_under_churn(self):
        """Repeated lock/unlock churn triggers compaction and preserves exact
        cost-ordered eviction."""
        core = self._make_core(use_state_cost=True)
        nodes = []
        for depth in range(1, 101):
            key = [depth * 1000 + j for j in range(depth)]
            nid = self._insert_host_checkpoint(
                core, key, slot_id=depth
            ).last_device_node
            for _ in range(2):
                lock = core.inc_host_lock_ref(nid)
                core.dec_host_lock_ref(nid, lock.to_dec_params())
            nodes.append((depth, nid))

        self.assertEqual(self._evict_host(core, 10), 10)
        for depth, nid in nodes:
            present = core.component_has_host_value_only(nid, ComponentType.MAMBA)
            if depth <= 10:
                self.assertFalse(present, f"depth={depth} should have been evicted")
            else:
                self.assertTrue(present, f"depth={depth} should have survived")
        core.sanity_check([], [])

    def test_host_state_cost_heap_stores_node_ids_and_skips_deleted_leaves(self):
        """Python host heap stores node IDs rather than node objects so Full KV
        host-leaf eviction does not pin deleted nodes in the heap."""
        if self.tree_core_backend != "python":
            return
        core = self._make_core(use_state_cost=True, host_only=False)
        root = core.root_node_handle()
        for prefix_base, length, slot in ((100, 5, 1), (200, 15, 2)):
            key = list(range(prefix_base, prefix_base + length))
            ins = core.insert_host(
                root,
                _key(key),
                torch.arange(
                    prefix_base * 10, prefix_base * 10 + length, dtype=torch.int64
                ),
                [f"id{prefix_base}_{i}" for i in range(length)],
            )
            core.commit_hicache_transfers(
                root,
                CacheTransferPhase.PREFETCH,
                {
                    ComponentType.MAMBA: [
                        PoolTransfer(
                            name=PoolName.MAMBA,
                            host_indices=torch.tensor([slot], dtype=torch.int64),
                        )
                    ]
                },
                cache_actions=[],
                insert_result=ins,
                pool_storage_result=PoolTransferResult(
                    kv_hit_pages=length,
                    extra_pool_hit_pages={PoolName.MAMBA: 1},
                ),
            )

        mamba = core.components_by_type[ComponentType.MAMBA]
        self.assertTrue(mamba._host_cost.heap)
        for entry in mamba._host_cost.heap:
            self.assertEqual(len(entry), 3)
            self.assertIsInstance(entry[1], int)

        # Evict the shallow host leaf via Full KV, then pop host Mamba.
        self._drain_eviction(core.drive_host_eviction(ComponentType.FULL, 5))
        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertFalse(self._resumes_at_end(core, list(range(200, 215))))
        core.sanity_check([], [])

    def test_window_gated_tree_keeps_host_lru_under_state_cost(self):
        """Full+SWA+Mamba disables host state_cost and keeps host LRU."""
        if self.tree_core_backend != "python":
            return
        allocator = Mock()
        allocator.device = torch.device("cpu")
        allocator.hands_out_virtual_ids = False
        rtp = Mock(spec=HybridReqToTokenPool)
        rtp.holds_state_slots = True
        params = CacheInitParams(
            disable=False,
            req_to_token_pool=rtp,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            enable_mamba_extra_buffer=True,
            eviction_policy="state_cost",
            eviction_policy_config={"d": 1.0, "e": 0.0},
            tree_slots=tree_slots_of(
                (ComponentType.FULL, ComponentType.SWA, ComponentType.MAMBA),
                checkpoint_interval=256,
            ),
        )
        cache = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            enable_session_radix_cache=False,
            tree_components=(
                ComponentType.FULL,
                ComponentType.SWA,
                ComponentType.MAMBA,
            ),
        )
        with get_context().override_server_args(
            enable_hierarchical_cache=True,
            _mamba_cache_chunk_size=256,
            mamba_max_states_per_path=-1,
        ):
            mamba = MambaComponent(cache, params, slot_of(params, ComponentType.MAMBA))
        self.assertIsNotNone(mamba._device_cost)
        self.assertIsNone(mamba._host_cost)

    def test_hicache_off_skips_host_gain_invalidation_walk(self):
        """Restoring an internal device checkpoint with HiCache off must not
        walk descendants for host gains."""
        if self.tree_core_backend != "python":
            return
        core = self._make_core(use_state_cost=True, host_only=False)
        core.enable_hicache = False
        parent_key = list(range(4))
        child_key = list(range(12))
        self._insert_device_checkpoint(core, parent_key, slot_id=1)
        self._insert_device_checkpoint(core, child_key, slot_id=2)

        # Evict the internal parent state (gain=4 < child gain=8) on device.
        core.evict_device_start(ComponentType.MAMBA, 1)
        tracker = {ComponentType.MAMBA: 0}
        while tracker[ComponentType.MAMBA] < 1:
            step = self._drain_eviction(
                core.evict_device_next_node(ComponentType.MAMBA, tracker)
            )
            tracker[ComponentType.MAMBA] += step.tracker.get(ComponentType.MAMBA, 0)
            if not step.made_progress:
                break
        core.evict_device_end(ComponentType.MAMBA)
        self.assertEqual(tracker[ComponentType.MAMBA], 1)

        mamba = core.components_by_type[ComponentType.MAMBA]
        mamba._host_cost.forget_gains = Mock(wraps=mamba._host_cost.forget_gains)
        self._insert_device_checkpoint(core, parent_key, slot_id=3)
        mamba._host_cost.forget_gains.assert_not_called()

    def test_host_state_cost_one_slot_eviction_does_not_walk_fresh_checkpoints(self):
        """Fresh host checkpoints enter the persistent heap with their computed
        gain, so evicting 1 slot pops 1 victim instead of refreshing all entries."""
        if self.tree_core_backend != "python":
            return
        core = self._make_core(use_state_cost=True, host_only=True)
        for i in range(32):
            key = [1000 + i, 2000 + i, 3000 + i, 4000 + i]
            self._insert_host_only_checkpoint(core, key, slot_id=i + 1)

        mamba = core.components_by_type[ComponentType.MAMBA]
        self.assertEqual(len(mamba._host_cost.heap), 32)
        self.assertEqual(mamba._host_cost.heap[0][0], 4.0)

        mamba._host_cost.refresh_gain = Mock(wraps=mamba._host_cost.refresh_gain)
        self.assertEqual(self._evict_host(core, 1), 1)
        self.assertEqual(mamba._host_cost.refresh_gain.call_count, 1)
        core.sanity_check([], [])


class TestMambaHostEvictionRustCore(TestMambaHostEviction):
    """Parity suite against the compiled Rust TreeCore (default on Linux)."""

    tree_core_backend = "rust"


if __name__ == "__main__":
    unittest.main()

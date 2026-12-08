"""CPU-only unit tests for the per-path Mamba checkpoint cap."""

from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

import unittest
from collections import defaultdict
from unittest import mock

import torch

from sglang.srt.mem_cache.unified_cache.cache_action import MambaEvictExcessPathStates
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import (
    MambaComponent,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedLRUList,
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.test.kits.unified_radix_cache.config import (
    CacheConfig,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase


class _FakeTreeCore:
    tree_components = (ComponentType.FULL, ComponentType.MAMBA)

    def __init__(self):
        self.root_node = UnifiedTreeNode(self.tree_components)
        self.evictable_device_leaves = set()
        self.component_evictable_size_ = {ComponentType.MAMBA: 0}
        self.component_protected_size_ = {ComponentType.MAMBA: 0}
        self.lru_lists = {
            ComponentType.MAMBA: UnifiedLRUList(
                ComponentType.MAMBA, self.tree_components
            )
        }
        self.host_lru_lists = {
            ComponentType.MAMBA: UnifiedLRUList(
                ComponentType.MAMBA, self.tree_components, use_host_ptr=True
            )
        }
        self.mamba_path_cap_counts_host = False
        self.evicted = []
        self.cascaded = []
        # No joint token/window LRU: this tree keeps no window.
        self.joint_lru = None
        self.joint_window_type = None
        # The real eviction helper reports unbacked FULL evictions to the
        # write-through drop counter; this fake never tracks a walk.
        self._is_tracking_unbacked_tokens = False
        self._tracked_unbacked_tokens = 0

    def _evict_component_and_detach_lru(self, node, component, *args, **kwargs):
        self.evicted.append(node)
        return UnifiedTreeCore._evict_component_and_detach_lru(
            self, node, component, *args, **kwargs
        )

    def _cascade_evict(
        self, node, component, tracker, device_frees, host_frees, cache_actions, target
    ):
        self.cascaded.append(node)


class _FakeUnifiedCache:
    tree_components = _FakeTreeCore.tree_components


def _build_unified_chain(cap, length=3):
    cache = _FakeUnifiedCache()
    core = _FakeTreeCore()
    component = object.__new__(MambaComponent)
    component.cache = cache
    component.tree_core = core
    component.host_only_checkpoint = False
    component.mamba_max_states_per_path = cap

    nodes = []
    parent = core.root_node
    for index in range(length):
        node = UnifiedTreeNode(core.tree_components)
        node.parent = parent
        node.component_data[ComponentType.FULL].value = torch.tensor([100 + index])
        node.component_data[ComponentType.MAMBA].value = torch.tensor([index])
        parent.children[index] = node
        core.component_evictable_size_[ComponentType.MAMBA] += 1
        core.lru_lists[ComponentType.MAMBA].insert_mru(node)
        nodes.append(node)
        parent = node
    return component, nodes, core, cache


class TestMambaPathStateCap(unittest.TestCase):
    def test_unified_cache_removes_only_shallow_mamba_state(self):
        component, nodes, core, cache = _build_unified_chain(cap=2)

        device_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []
        component._evict_excess_path_states(
            nodes[-1], device_frees, host_frees, cache_actions
        )
        self.assertEqual(cache_actions, [])

        self.assertEqual(core.evicted, [nodes[0]])
        self.assertEqual(core.cascaded, [nodes[0]])
        self.assertIsNone(nodes[0].component_data[ComponentType.MAMBA].value)
        self.assertIsNotNone(nodes[-1].component_data[ComponentType.MAMBA].value)
        self.assertEqual(
            [v.item() for v in device_frees[ComponentType.MAMBA]],
            [0],
        )
        self.assertEqual(core.component_evictable_size_[ComponentType.MAMBA], 2)
        self.assertFalse(core.lru_lists[ComponentType.MAMBA].in_list(nodes[0]))
        self.assertTrue(
            all(
                node.component_data[ComponentType.FULL].value is not None
                for node in nodes
            )
        )

    def test_unified_cache_cap_is_soft_for_fork_and_locked_nodes(self):
        component, nodes, core, cache = _build_unified_chain(cap=1, length=4)
        fork_child = UnifiedTreeNode(core.tree_components)
        fork_child.parent = nodes[0]
        nodes[0].children["fork"] = fork_child
        nodes[1].component_data[ComponentType.MAMBA].lock_ref = 1

        device_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []
        component._evict_excess_path_states(
            nodes[-1], device_frees, host_frees, cache_actions
        )
        self.assertEqual(cache_actions, [])

        self.assertEqual(core.evicted, [nodes[2]])
        self.assertIsNotNone(nodes[0].component_data[ComponentType.MAMBA].value)
        self.assertIsNotNone(nodes[1].component_data[ComponentType.MAMBA].value)
        self.assertIsNone(nodes[2].component_data[ComponentType.MAMBA].value)
        self.assertIsNotNone(nodes[3].component_data[ComponentType.MAMBA].value)

    def test_unified_cache_preserves_existing_host_backup(self):
        component, nodes, core, cache = _build_unified_chain(cap=2)
        mamba_data = nodes[0].component_data[ComponentType.MAMBA]
        mamba_data.host_value = torch.tensor([10])

        device_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []
        component._evict_excess_path_states(
            nodes[-1], device_frees, host_frees, cache_actions
        )
        self.assertEqual(cache_actions, [])

        self.assertIsNone(mamba_data.value)
        self.assertIsNotNone(mamba_data.host_value)
        self.assertTrue(core.host_lru_lists[ComponentType.MAMBA].in_list(nodes[0]))

    def _chain_with_host_copies(self):
        # nodes[0]: host-only state; nodes[1]: device + host copy; nodes[2]: tail.
        component, nodes, core, cache = _build_unified_chain(cap=1)
        host_only = nodes[0].component_data[ComponentType.MAMBA]
        host_only.value = None
        core.lru_lists[ComponentType.MAMBA].remove_node(nodes[0])
        core.component_evictable_size_[ComponentType.MAMBA] -= 1
        host_only.host_value = torch.tensor([10])
        core.host_lru_lists[ComponentType.MAMBA].insert_mru(nodes[0])
        nodes[1].component_data[ComponentType.MAMBA].host_value = torch.tensor([11])
        return component, nodes, core

    def test_unified_cache_counts_and_frees_host_copies_when_counting_host(self):
        for counts_host in (False, True):
            with self.subTest(counts_host=counts_host):
                component, nodes, core = self._chain_with_host_copies()
                core.mamba_path_cap_counts_host = counts_host
                device_frees = defaultdict(list)
                host_frees = defaultdict(list)
                component._evict_excess_path_states(
                    nodes[-1], device_frees, host_frees, []
                )
                self.assertEqual(
                    [v.item() for v in device_frees[ComponentType.MAMBA]], [1]
                )
                freed_host = [v.item() for v in host_frees[ComponentType.MAMBA]]
                host_lru = core.host_lru_lists[ComponentType.MAMBA]
                if counts_host:
                    self.assertEqual(freed_host, [10, 11])
                    for node in nodes[:2]:
                        self.assertIsNone(
                            node.component_data[ComponentType.MAMBA].host_value
                        )
                        self.assertFalse(host_lru.in_list(node))
                else:
                    self.assertEqual(freed_host, [])
                    self.assertIsNotNone(
                        nodes[0].component_data[ComponentType.MAMBA].host_value
                    )
                    self.assertTrue(host_lru.in_list(nodes[1]))
                self.assertIsNotNone(
                    nodes[-1].component_data[ComponentType.MAMBA].value
                )

    def test_unified_cache_keeps_host_copies_that_are_locked_or_in_flight(self):
        def host_lock(node):
            node.component_data[ComponentType.MAMBA].host_lock_ref = 1

        def backup(node):
            node.write_through_pending_id = 1

        def load_back(node):
            node.load_back_pending_id = 1

        for guard in (host_lock, backup, load_back):
            with self.subTest(guard=guard.__name__):
                component, nodes, core = self._chain_with_host_copies()
                core.mamba_path_cap_counts_host = True
                guard(nodes[0])
                host_frees = defaultdict(list)
                component._evict_excess_path_states(
                    nodes[-1], defaultdict(list), host_frees, []
                )
                self.assertIsNotNone(
                    nodes[0].component_data[ComponentType.MAMBA].host_value
                )
                self.assertEqual(
                    [v.item() for v in host_frees[ComponentType.MAMBA]], [11]
                )

    def test_host_only_checkpoints_lose_both_copies_in_one_walk_when_counting_host(
        self,
    ):
        # Host-only checkpoints already count a host copy toward the cap. A capped
        # state holding both copies loses its device copy and, while still counted,
        # its host copy in a later walk; counting host drops both at once.
        for counts_host in (False, True):
            with self.subTest(counts_host=counts_host):
                component, nodes, core, _ = _build_unified_chain(cap=1, length=2)
                component.host_only_checkpoint = True
                core.mamba_path_cap_counts_host = counts_host
                both = nodes[0].component_data[ComponentType.MAMBA]
                both.host_value = torch.tensor([10])
                device_frees = defaultdict(list)
                host_frees = defaultdict(list)
                component._evict_excess_path_states(
                    nodes[-1], device_frees, host_frees, []
                )
                self.assertIsNone(both.value)
                self.assertEqual(
                    [v.item() for v in device_frees[ComponentType.MAMBA]], [0]
                )
                freed_host = [v.item() for v in host_frees[ComponentType.MAMBA]]
                if counts_host:
                    self.assertEqual(freed_host, [10])
                    self.assertIsNone(both.host_value)
                else:
                    self.assertEqual(freed_host, [])
                    self.assertIsNotNone(both.host_value)


@unittest.skipUnless(torch.cuda.is_available(), "mamba pool fixtures need CUDA")
class TestMambaPathCapWriteThroughOrdering(UnifiedRadixCacheFixtures, CustomTestCase):
    """Write-through backup ordering regressions under the Mamba path-state cap."""

    cfg = CacheConfig(components=(ComponentType.FULL, ComponentType.MAMBA))

    def test_write_through_backup_survives_mamba_path_cap(self):
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        cache.write_through_threshold = 2
        cache.components[ComponentType.MAMBA].mamba_max_states_per_path = 1

        # The first insert creates the ancestor with a mamba state (hit_count 1).
        self._insert(cache, allocator, req_to_token_pool, [1, 2])
        ancestor = next(iter(cache.root_node.children.values()))
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].value)

        # The extending insert crosses the ancestor's write-through threshold in
        # the same walk whose commit runs the path-cap eviction; the cap must
        # leave the pending-backup node's device state for the deferred BackupKV.
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])
        cache.writing_check(write_back=True)

        self.assertTrue(ancestor.backuped)
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].host_value)

    def test_write_through_backup_chain_survives_mamba_path_cap(self):
        """A failed backup leaves an unbacked ancestor inside a later deferred
        backup chain; the cap walk must spare the whole chain, not just its tip."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        cache.write_through_threshold = 3
        mamba_comp = cache.components[ComponentType.MAMBA]

        self._insert(cache, allocator, req_to_token_pool, [1, 2])
        ancestor = next(iter(cache.root_node.children.values()))
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])
        middle = next(iter(ancestor.children.values()))

        # The ancestor crosses the threshold here; a host-exhaustion failure
        # leaves it unbacked with hit_count past the bar and its state intact.
        with mock.patch.object(cache, "_execute_kv_backup", return_value=None):
            self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4, 5, 6])
        self.assertFalse(ancestor.backuped)
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].value)

        # The middle node crosses next, so the deferred chain is
        # [ancestor, middle]; the extending insert adopts a new leaf state,
        # firing the now-enabled cap walk before the chain executes — it must
        # not evict either chain node's device state.
        mamba_comp.mamba_max_states_per_path = 1
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4, 5, 6, 7, 8])
        cache.writing_check(write_back=True)

        self.assertTrue(ancestor.backuped)
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].host_value)
        self.assertTrue(middle.backuped)
        self.assertIsNotNone(middle.component_data[ComponentType.MAMBA].host_value)

    def test_backup_retry_after_mamba_cap_skips_tombstoned_state(self):
        """A backup that fails before the cap and retries via the leaf action
        rebuilds its spec post-cap: KV backs up, the tombstoned mamba arm stays gone."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        cache.write_through_threshold = 1
        mamba_comp = cache.components[ComponentType.MAMBA]

        # A failed write-through leaves the ancestor unbacked with device state.
        with mock.patch.object(cache, "_execute_kv_backup", return_value=None):
            self._insert(cache, allocator, req_to_token_pool, [1, 2])
        ancestor = next(iter(cache.root_node.children.values()))
        self.assertFalse(ancestor.backuped)
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].value)

        # The walk backup fails again, the cap tombstones the unlocked
        # ancestor's mamba state, then the leaf-action retry succeeds.
        mamba_comp.mamba_max_states_per_path = 1
        real_backup = cache._execute_kv_backup
        attempts = []

        def fail_once(*args, **kwargs):
            attempts.append(args)
            if len(attempts) == 1:
                return None
            return real_backup(*args, **kwargs)

        with mock.patch.object(cache, "_execute_kv_backup", side_effect=fail_once):
            self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])
        leaf = next(iter(ancestor.children.values()))
        cache.writing_check(write_back=True)

        # Post-cap spec rebuild: no resurrection of the tombstoned mamba state.
        self.assertTrue(ancestor.backuped)
        ancestor_cd = ancestor.component_data[ComponentType.MAMBA]
        self.assertIsNone(ancestor_cd.value)
        self.assertIsNone(ancestor_cd.host_value)
        self.assertTrue(leaf.backuped)
        self.assertIsNotNone(leaf.component_data[ComponentType.MAMBA].host_value)
        cache.sanity_check()

    def test_batched_backup_retry_keeps_the_capped_mamba_state(self):
        """A retried backup is queued (locked) by the walk, so the path cap spares the
        ancestor's mamba state and the flush backs it up with the KV."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        cache._batched_backup = True
        cache.write_through_threshold = 1
        mamba_comp = cache.components[ComponentType.MAMBA]

        # A failed write-through leaves the ancestor unbacked with device state.
        with mock.patch.object(cache, "_execute_kv_backup", return_value=None):
            self._insert(cache, allocator, req_to_token_pool, [1, 2])
            cache.flush_pending_backups()
        ancestor = next(iter(cache.root_node.children.values()))
        self.assertFalse(ancestor.backuped)
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].value)

        # The merged backup of [ancestor, leaf] fails once and the node-by-node
        # retry succeeds; the queue lock keeps the cap off the ancestor.
        mamba_comp.mamba_max_states_per_path = 1
        real_backup = cache._execute_kv_backup
        attempts = []

        def fail_once(*args, **kwargs):
            attempts.append(list(kwargs["node_ids"]))
            if len(attempts) == 1:
                return None
            return real_backup(*args, **kwargs)

        with mock.patch.object(cache, "_execute_kv_backup", side_effect=fail_once):
            self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])
            cache.flush_pending_backups()
        leaf = next(iter(ancestor.children.values()))
        self.assertEqual(
            attempts,
            [[ancestor.id, leaf.id], [ancestor.id], [leaf.id]],
        )
        cache.writing_check(write_back=True)

        self.assertTrue(ancestor.backuped)
        ancestor_cd = ancestor.component_data[ComponentType.MAMBA]
        self.assertIsNotNone(ancestor_cd.value)
        self.assertIsNotNone(ancestor_cd.host_value)
        self.assertTrue(leaf.backuped)
        self.assertIsNotNone(leaf.component_data[ComponentType.MAMBA].host_value)
        cache.sanity_check()

    def _backup_ancestor_with_same_insert_restamped_mamba(self, batched):
        """Back the ancestor up from the insert that re-stamps its tombstoned
        mamba state; returns the ancestor's mamba component data."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        cache._batched_backup = batched
        mamba_comp = cache.components[ComponentType.MAMBA]

        self._insert(cache, allocator, req_to_token_pool, [1, 2])
        ancestor = next(iter(cache.root_node.children.values()))
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])

        # The cap walk tombstones the ancestor's mamba state.
        mamba_comp.mamba_max_states_per_path = 1
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4, 5, 6])
        self.assertIsNone(ancestor.component_data[ComponentType.MAMBA].value)

        # Re-inserting [1, 2] crosses the threshold and re-stamps the tombstone
        # in the same insert.
        cache.write_through_threshold = ancestor.hit_count + 1
        self._insert(cache, allocator, req_to_token_pool, [1, 2])
        cache.writing_check(write_back=True)

        self.assertTrue(ancestor.backuped)
        ancestor_cd = ancestor.component_data[ComponentType.MAMBA]
        self.assertIsNotNone(ancestor_cd.value)
        return ancestor_cd

    def test_walk_backup_excludes_same_insert_restamped_mamba(self):
        """The walked target's backup executes before commit hooks, so a mamba
        value re-stamped by the same insert stays out of the host backup."""
        ancestor_cd = self._backup_ancestor_with_same_insert_restamped_mamba(
            batched=False
        )
        self.assertIsNone(ancestor_cd.host_value)

    def test_batched_backup_includes_same_insert_restamped_mamba(self):
        """The walked target's backup runs at flush, after the commit hooks, so a
        mamba value re-stamped by the same insert is backed up with it."""
        ancestor_cd = self._backup_ancestor_with_same_insert_restamped_mamba(
            batched=True
        )
        self.assertIsNotNone(ancestor_cd.host_value)

    def test_cap_walk_failure_still_drains_frees_and_actions(self):
        """A failed cap walk drains collected frees before its actions."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        mamba_comp = cache.components[ComponentType.MAMBA]

        self._insert(cache, allocator, req_to_token_pool, [1, 2])
        ancestor = next(iter(cache.root_node.children.values()))
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3, 4])
        leaf = next(iter(ancestor.children.values()))
        self.assertIsNotNone(ancestor.component_data[ComponentType.MAMBA].value)

        mamba_comp.mamba_max_states_per_path = 1
        available = req_to_token_pool.mamba_allocator.available_size()
        action = mock.sentinel.eviction_action

        def fail_after_action(*args, **kwargs):
            kwargs["cache_actions"].append(action)
            raise RuntimeError("boom")

        applied_actions = []
        apply_cache_action = cache._apply_cache_action

        def check_action_after_free(received):
            if received is action:
                self.assertEqual(
                    req_to_token_pool.mamba_allocator.available_size(), available + 1
                )
                applied_actions.append(received)
            else:
                apply_cache_action(received)

        with (
            mock.patch.object(
                cache.tree_core, "_cascade_evict", side_effect=fail_after_action
            ),
            mock.patch.object(
                cache, "_apply_cache_action", side_effect=check_action_after_free
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                mamba_comp.apply_component_action(MambaEvictExcessPathStates(leaf.id))

        self.assertEqual(applied_actions, [action])
        self.assertIsNone(ancestor.component_data[ComponentType.MAMBA].value)
        self.assertEqual(
            req_to_token_pool.mamba_allocator.available_size(), available + 1
        )


if __name__ == "__main__":
    unittest.main()

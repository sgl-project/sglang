"""CPU-only unit tests for soft-pinning shared fork/branch Mamba checkpoints."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import unittest
from collections import defaultdict
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
    UnifiedLRUList,
    UnifiedTreeCore,
    UnifiedTreeNode,
)
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase


class _FakeTreeCore:
    tree_components = (ComponentType.FULL, ComponentType.MAMBA)

    def __init__(self, *, enable_session_radix_cache: bool = False):
        self.root_node = UnifiedTreeNode(self.tree_components)
        self.enable_session_radix_cache = enable_session_radix_cache
        self.enable_hicache = False
        self.is_write_back = False
        self.evictable_device_leaves: set[UnifiedTreeNode] = set()
        self.component_evictable_size_ = {ComponentType.MAMBA: 0}
        self.component_protected_size_ = {ComponentType.MAMBA: 0}
        self.lru_lists = {
            ComponentType.MAMBA: UnifiedLRUList(
                ComponentType.MAMBA,
                self.tree_components,
                is_referenced=(
                    (lambda n: n.component_data[ComponentType.MAMBA].session_ref > 0)
                    if enable_session_radix_cache
                    else None
                ),
            )
        }
        self.host_lru_lists = {
            ComponentType.MAMBA: UnifiedLRUList(
                ComponentType.MAMBA, self.tree_components, use_host_ptr=True
            )
        }
        self.evicted_internal: list[UnifiedTreeNode] = []
        self.joint_lru = None
        self.joint_window_type = None
        self._is_tracking_unbacked_tokens = False
        self._tracked_unbacked_tokens = 0

    def _evict_component_and_detach_lru(self, node, component, *args, **kwargs):
        self.evicted_internal.append(node)
        return UnifiedTreeCore._evict_component_and_detach_lru(
            self, node, component, *args, **kwargs
        )

    def _cascade_evict(self, *args, **kwargs):
        pass


def _make_mamba_component(*, enable_session_radix_cache: bool = False):
    core = _FakeTreeCore(enable_session_radix_cache=enable_session_radix_cache)
    slot = SimpleNamespace(component="MAMBA", checkpoint_interval=1)
    params = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(holds_state_slots=True),
        enable_mamba_extra_buffer=False,
        disable=False,
        page_size=1,
        tree_slots=(slot,),
        eviction_policy="lru",
    )
    with get_context().override_server_args():
        comp = MambaComponent(core, params, slot)
    comp.tree_core = core
    return comp, core


def _add_mamba_node(
    core: _FakeTreeCore,
    parent: UnifiedTreeNode,
    edge_key: int,
    slot_val: int,
    *,
    is_leaf: bool = False,
) -> UnifiedTreeNode:
    ct = ComponentType.MAMBA
    node = UnifiedTreeNode(core.tree_components)
    node.parent = parent
    parent.children[edge_key] = node
    node.component_data[ComponentType.FULL].value = torch.tensor([1000 + slot_val])
    node.component_data[ct].value = torch.tensor([slot_val])
    node.component_data[ct].lock_ref = 0
    core.component_evictable_size_[ct] += 1
    core.lru_lists[ct].insert_mru(node)
    if is_leaf:
        core.evictable_device_leaves.add(node)
    return node


class TestMambaBranchCheckpointPinning(CustomTestCase):
    def test_shared_fork_checkpoint_survives_while_single_child_and_leaf_evict(self):
        ct = ComponentType.MAMBA
        comp, core = _make_mamba_component()

        # Insert shared prefix fork node FIRST so it sits at the oldest LRU tail.
        shared_branch = _add_mamba_node(core, core.root_node, 0, 10)
        for branch_idx in range(4):
            mid = _add_mamba_node(core, shared_branch, branch_idx, 20 + branch_idx)
            leaf = UnifiedTreeNode(core.tree_components)
            leaf.parent = mid
            mid.children[0] = leaf

        # Also add two evictable device leaves.
        leaf_a = _add_mamba_node(core, core.root_node, 100, 30, is_leaf=True)
        leaf_b = _add_mamba_node(core, core.root_node, 101, 31, is_leaf=True)

        tracker = {ct: 0}
        dev_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []
        selected_leaves = []

        comp._evict_device_start(request_cnt=6)
        while tracker[ct] < 6:
            step = comp._evict_device_next_node(
                tracker, dev_frees, host_frees, cache_actions
            )
            if isinstance(step, int):
                # Simulate UnifiedTreeCore atomic leaf eviction.
                leaf_node = next(n for n in (leaf_a, leaf_b) if n.id == step)
                selected_leaves.append(leaf_node)
                core.evictable_device_leaves.remove(leaf_node)
                core.lru_lists[ct].remove_node(leaf_node)
                leaf_node.component_data[ct].value = None
                tracker[ct] += 1
        comp._evict_device_end()

        self.assertEqual(tracker[ct], 6)
        self.assertEqual(len(selected_leaves), 2)
        self.assertEqual(len(core.evicted_internal), 4)
        self.assertIsNotNone(shared_branch.component_data[ct].value)
        self.assertNotIn(shared_branch, core.evicted_internal)

        # Pass-2 fallback: when unpinned nodes are exhausted, evicting 1 more
        # slot cleanly tombstones the deferred shared branch checkpoint.
        tracker2 = {ct: 0}
        comp._evict_device_start(request_cnt=1)
        step2 = comp._evict_device_next_node(
            tracker2, dev_frees, host_frees, cache_actions
        )
        comp._evict_device_end()
        self.assertIsNone(step2)
        self.assertEqual(tracker2[ct], 1)
        self.assertIsNone(shared_branch.component_data[ct].value)

    def test_branch_demoted_to_leaf_during_pass1_returns_leaf_id_in_pass2(self):
        ct = ComponentType.MAMBA
        comp, core = _make_mamba_component()

        branch = _add_mamba_node(core, core.root_node, 0, 10)
        child_0 = _add_mamba_node(core, branch, 0, 11, is_leaf=True)
        child_1 = _add_mamba_node(core, branch, 1, 12, is_leaf=True)

        tracker = {ct: 0}
        dev_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []

        comp._evict_device_start(request_cnt=3)
        evicted_leaf_ids = []
        for _ in range(3):
            step = comp._evict_device_next_node(
                tracker, dev_frees, host_frees, cache_actions
            )
            self.assertIsInstance(step, int)
            evicted_leaf_ids.append(step)
            node = next(n for n in (branch, child_0, child_1) if n.id == step)
            core.evictable_device_leaves.remove(node)
            core.lru_lists[ct].remove_node(node)
            node.component_data[ct].value = None
            for k, v in list(node.parent.children.items()):
                if v is node:
                    del node.parent.children[k]
            if node.parent is branch and len(branch.children) == 0:
                core.evictable_device_leaves.add(branch)
            tracker[ct] += 1
        comp._evict_device_end()

        self.assertEqual(evicted_leaf_ids, [child_0.id, child_1.id, branch.id])

    def test_session_radix_cache_cursor_walk_respects_branch_soft_pinning(self):
        ct = ComponentType.MAMBA
        comp, core = _make_mamba_component(enable_session_radix_cache=True)
        comp._can_evict_leaf_atomically = lambda node: True

        shared_branch = _add_mamba_node(core, core.root_node, 0, 10)
        for i in range(2):
            mid = _add_mamba_node(core, shared_branch, i, 20 + i)
            leaf = UnifiedTreeNode(core.tree_components)
            leaf.parent = mid
            mid.children[0] = leaf

        tracker = {ct: 0}
        dev_frees = defaultdict(list)
        host_frees = defaultdict(list)
        cache_actions = []

        comp._evict_device_start(request_cnt=2)
        while tracker[ct] < 2:
            comp._evict_device_next_node(tracker, dev_frees, host_frees, cache_actions)
        comp._evict_device_end()

        self.assertEqual(tracker[ct], 2)
        self.assertIsNotNone(shared_branch.component_data[ct].value)


if __name__ == "__main__":
    unittest.main()

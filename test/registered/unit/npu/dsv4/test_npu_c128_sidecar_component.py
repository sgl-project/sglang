"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.c128_sidecar_component."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import torch

from sglang.srt.hardware_backend.npu.dsv4.c128_sidecar_component import (
    C128SidecarComponent,
)
from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    SWARebuild,
)
from sglang.srt.mem_cache.unified_cache.components import (
    BASE_COMPONENT_TYPE,
    CacheTransferPhase,
    ComponentType,
    EvictLayer,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

CT = ComponentType.C128
BASE = BASE_COMPONENT_TYPE
PAGE = 8  # allocator c128 page size == block_pages()


def _cd(**overrides):
    data = SimpleNamespace(
        value=None,
        host_value=None,
        session_ref=0,
        session_ids=None,
        host_lock_ref=0,
    )
    for key, value in overrides.items():
        setattr(data, key, value)
    return data


def _match(**overrides):
    fields: dict[str, Any] = dict(
        device_prefix_len=0,
        last_device_node=None,
        last_host_node=None,
        best_match_node=None,
    )
    fields.update(overrides)
    return MatchResult(**fields)


def _storage_result(pages):
    return SimpleNamespace(extra_pool_hit_pages={PoolName.DEEPSEEK_V4_C128: pages})


class _Node:
    def __init__(self, node_id, key=(), parent=None, hash_value=None, evicted=False):
        self.id = node_id
        self.key = tuple(key)
        self.parent = parent
        self.hash_value = hash_value
        self.evicted = evicted
        self.component_data = {CT: _cd(), BASE: _cd()}


def _node(node_id, key=(), parent=None, hash_value=None, evicted=False) -> Any:
    """A namespace-shaped tree node; the component only reads these fields."""
    return _Node(node_id, key, parent, hash_value, evicted)


def _root():
    return _node(0)


def _tree_core(root, nodes, **overrides):
    tree = SimpleNamespace(
        root_node=root,
        page_size=1,
        is_eagle=False,
        is_write_back=False,
        evictable_host_leaves=set(),
        host_lru_lists={
            CT: SimpleNamespace(
                in_list=MagicMock(return_value=False),
                insert_mru=MagicMock(),
                reset_node_mru=MagicMock(),
            )
        },
        lru_lists={CT: SimpleNamespace(in_list=MagicMock(return_value=False))},
        component_evictable_size_={CT: 0},
        node_by_id=lambda node_id: nodes[node_id],
        set_component_device_value=MagicMock(),
        _update_evictable_leaf_sets=MagicMock(),
        _split_node=MagicMock(),
        _evict_host_leaf=MagicMock(),
        eviction_strategy=SimpleNamespace(get_priority=MagicMock(return_value=0)),
    )
    for key, value in overrides.items():
        setattr(tree, key, value)
    return tree


def _new_empty(*args, **kwargs):
    return torch.zeros(0)


def _component(tree=None, host_pool=None, **cache_overrides) -> Any:
    """A C128SidecarComponent whose tree/cache internals the cases invent."""
    comp = object.__new__(C128SidecarComponent)
    comp.tree_core = tree
    allocator = SimpleNamespace(
        page_size=PAGE,
        free_pages=SimpleNamespace(new_empty=_new_empty),
        retain_c128_pages=MagicMock(),
        release_c128_pages=MagicMock(),
        c128_attn_allocator=SimpleNamespace(
            page_size=PAGE,
            free_pages=SimpleNamespace(new_empty=_new_empty),
        ),
    )
    cache = SimpleNamespace(
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=SimpleNamespace(set_c128_prefix_pages=MagicMock()),
        evict_host=MagicMock(),
    )
    for key, value in cache_overrides.items():
        setattr(cache, key, value)
    comp.cache = cache
    comp._c128_kv_pool_host = host_pool
    comp._refresh_session_partition = MagicMock()
    return comp


class TestSessionCoverage(CustomTestCase):
    def _chain(self):
        root = _root()
        a = _node(1, parent=root)
        b = _node(2, parent=a)
        return root, a, b, {0: root, 1: a, 2: b}

    def test_dec_advances_to_root(self):
        root, a, b, nodes = self._chain()
        for node in (a, b):
            node.component_data[CT].session_ref = 1
        comp = _component(_tree_core(root, nodes))
        comp._dec_session_coverage("s", b)
        self.assertEqual(a.component_data[CT].session_ref, 0)
        self.assertEqual(b.component_data[CT].session_ref, 0)
        # Both crossed zero, so the partition is refreshed.
        self.assertEqual(comp._refresh_session_partition.call_count, 2)

    def test_advance_stops_at_old_ancestor(self):
        root, a, b, nodes = self._chain()
        comp = _component(_tree_core(root, nodes))
        comp._advance_session_coverage("s", b, a)
        self.assertEqual(b.component_data[CT].session_ref, 1)
        self.assertEqual(a.component_data[CT].session_ref, 0)
        # 0 -> 1 crosses zero for b only.
        comp._refresh_session_partition.assert_called_once_with(b)

    def test_recede_stops_at_fallback(self):
        root, a, b, nodes = self._chain()
        a.component_data[CT].session_ref = 1
        b.component_data[CT].session_ref = 1
        comp = _component(_tree_core(root, nodes))
        comp._recede_session_coverage("s", b, a)
        self.assertEqual(b.component_data[CT].session_ref, 0)
        self.assertEqual(a.component_data[CT].session_ref, 1)

    def test_negative_ref_asserts(self):
        root, a, _, nodes = self._chain()
        comp = _component(_tree_core(root, nodes))
        with self.assertRaises(AssertionError):
            comp._dec_session_coverage("s", a)


class TestAttach(CustomTestCase):
    def setUp(self):
        self.root = _root()
        self.node = _node(1, parent=self.root)
        self.tree = _tree_core(self.root, {0: self.root, 1: self.node})
        self.comp = _component(self.tree)

    def test_empty_pages_is_noop(self):
        self.comp._attach(self.node, torch.zeros(0, dtype=torch.int64))
        self.tree.set_component_device_value.assert_not_called()

    def test_attaches_clone_and_retains(self):
        pages = torch.tensor([4, 5])
        self.comp._attach(self.node, pages)
        stored = self.tree.set_component_device_value.call_args.args[2]
        self.assertTrue(torch.equal(stored, pages))
        self.assertIsNot(stored, pages)
        self.comp.cache.token_to_kv_pool_allocator.retain_c128_pages.assert_called_once()

    def test_rejects_double_attach(self):
        self.node.component_data[CT].value = torch.tensor([1])
        with self.assertRaises(AssertionError):
            self.comp._attach(self.node, torch.tensor([2]))


class TestMatchValidator(CustomTestCase):
    def test_device_only(self):
        node = _node(1)
        node.component_data[CT].host_value = torch.tensor([1])
        valid = _component().create_match_validator(match_device_only=True)
        self.assertFalse(valid(node))
        node.component_data[CT].value = torch.tensor([1])
        self.assertTrue(valid(node))

    def test_host_only_is_valid_without_device_only(self):
        node = _node(1)
        node.component_data[CT].host_value = torch.tensor([1])
        comp = _component()
        self.assertTrue(comp.create_match_validator()(node))
        self.assertFalse(comp.create_match_validator()(_node(2)))


class TestCollectDevicePages(CustomTestCase):
    def test_collects_root_to_node(self):
        root = _root()
        a = _node(1, parent=root)
        b = _node(2, parent=a)
        a.component_data[CT].value = torch.tensor([1, 2])
        b.component_data[CT].value = torch.tensor([3])
        comp = _component(_tree_core(root, {0: root, 1: a, 2: b}))
        pages = comp._collect_device_pages(2)
        self.assertTrue(torch.equal(pages, torch.tensor([1, 2, 3])))

    def test_empty_path_returns_empty(self):
        root = _root()
        comp = _component(_tree_core(root, {0: root}))
        self.assertEqual(comp._collect_device_pages(0).numel(), 0)


class TestMatchFinalizers(CustomTestCase):
    def setUp(self):
        self.root = _root()
        self.node = _node(1, parent=self.root)
        self.node.component_data[CT].value = torch.tensor([7])
        self.comp = _component(_tree_core(self.root, {0: self.root, 1: self.node}))

    def test_cache_finalizer_skips_missing_req(self):
        result = _match()
        self.assertIs(
            self.comp.finalize_match_result_in_cache(SimpleNamespace(req=None), result),
            result,
        )

    def test_cache_finalizer_sets_prefix_pages(self):
        result = _match(best_match_node=1)
        params = SimpleNamespace(req=SimpleNamespace())
        out = self.comp.finalize_match_result_in_cache(params, result)
        self.assertIs(out, result)
        pages = self.comp.cache.req_to_token_pool.set_c128_prefix_pages.call_args.args[
            1
        ]
        self.assertTrue(torch.equal(pages, torch.tensor([7])))

    def test_tree_finalizer_without_branching(self):
        result = _match()
        self.assertIs(
            self.comp.finalize_match_result_in_tree_core(result, None, [], 0), result
        )

    def test_tree_finalizer_floors_to_group_boundary(self):
        result = _match(
            swa_branching_seqlen=3000,
            device_prefix_len=0,
            host_hit_length=0,
        )
        out = self.comp.finalize_match_result_in_tree_core(result, None, [], 0)
        # group = 128 * 8 = 1024 -> floor(3000) = 2048.
        self.assertEqual(out.swa_branching_seqlen, 2048)

    def test_tree_finalizer_drops_stale_boundary(self):
        result = _match(
            swa_branching_seqlen=1000, device_prefix_len=2048, host_hit_length=0
        )
        out = self.comp.finalize_match_result_in_tree_core(result, None, [], 0)
        self.assertIsNone(out.swa_branching_seqlen)

    def test_load_back_finalizer_noops_on_failure(self):
        self.comp.finalize_load_back(None, None, False)
        self.comp.cache.req_to_token_pool.set_c128_prefix_pages.assert_not_called()

    def test_load_back_finalizer_refreshes_pages(self):
        req = SimpleNamespace(best_match_node=1)
        self.comp.finalize_load_back(req, None, True)
        self.comp.cache.req_to_token_pool.set_c128_prefix_pages.assert_called_once()
        args = self.comp.cache.req_to_token_pool.set_c128_prefix_pages.call_args.args
        self.assertIs(args[0], req)
        self.assertTrue(torch.equal(args[1], torch.tensor([7])))

    def test_recover_after_unevict_slices_pages(self):
        pages = torch.arange(4)
        params = SimpleNamespace(c128_value=pages)
        # Recovery attaches onto a node that does not own device pages yet.
        self.node.component_data[CT].value = None
        self.comp.recover_after_unevict(
            self.node,
            prefix_len=2048,
            total_prefix_len=1024,
            params=params,
            result=None,
            cache_actions=[],
        )
        stored = self.comp.tree_core.set_component_device_value.call_args.args[2]
        self.assertTrue(torch.equal(stored, pages[1:3]))


class TestInsertSplitting(CustomTestCase):
    def test_split_pending_swa_rebuild_rewrites_action(self):
        new_parent = _node(10)
        child = _node(11)
        new_parent.component_data[BASE].value = torch.tensor([1])
        child.component_data[BASE].value = torch.tensor([2])
        actions = [SWARebuild(11, torch.tensor([9]))]
        C128SidecarComponent._split_pending_swa_rebuild(new_parent, child, actions)
        self.assertEqual(len(actions), 2)
        self.assertEqual(actions[0].node_id, 10)
        self.assertEqual(actions[1].node_id, 11)

    def test_split_pending_swa_rebuild_ignores_other_nodes(self):
        actions = [SWARebuild(99, torch.tensor([9]))]
        C128SidecarComponent._split_pending_swa_rebuild(_node(1), _node(2), actions)
        self.assertEqual(len(actions), 1)
        self.assertEqual(actions[0].node_id, 99)

    def test_ensure_boundary_returns_node_on_boundary(self):
        root = _root()
        node = _node(1, key=[1, 2], parent=root)
        comp = _component(_tree_core(root, {0: root}))
        self.assertIs(comp._ensure_boundary_node(node, 2, []), node)

    def test_ensure_boundary_walks_up_to_boundary_parent(self):
        root = _root()
        mid = _node(1, key=[1, 2], parent=root)
        node = _node(2, key=[3, 4, 5, 6], parent=mid)
        comp = _component(_tree_core(root, {0: root}))
        self.assertIs(comp._ensure_boundary_node(node, 2, []), mid)

    def test_ensure_boundary_splits_inside_node(self):
        root = _root()
        node = _node(1, key=[1, 2, 3, 4], parent=root)
        new_parent = _node(2, key=[1, 2], parent=root)
        tree = _tree_core(root, {0: root})
        tree._split_node = MagicMock(return_value=(new_parent, "action"))
        comp = _component(tree)
        actions = []
        self.assertIs(comp._ensure_boundary_node(node, 2, actions), new_parent)
        tree._split_node.assert_called_once()
        self.assertEqual(actions, ["action"])

    def test_commit_insert_skips_existing_leaf(self):
        root = _root()
        tree = _tree_core(root, {0: root})
        comp = _component(tree)
        comp.commit_insert_component_data(
            _node(1), False, SimpleNamespace(), SimpleNamespace(), []
        )
        tree.set_component_device_value.assert_not_called()
        comp.cache.token_to_kv_pool_allocator.retain_c128_pages.assert_not_called()

    def test_commit_insert_materializes_boundaries(self):
        root = _root()
        node = _node(1, key=list(range(4096)), parent=root)
        tree = _tree_core(root, {0: root})
        comp = _component(tree)
        boundary_nodes = [_node(i + 10) for i in range(4)]
        nodes_iter = iter(boundary_nodes)
        comp._ensure_boundary_node = MagicMock(
            side_effect=lambda n, b, a: next(nodes_iter)
        )
        pages = torch.arange(4)
        params = SimpleNamespace(key=list(range(4096)), c128_value=pages)
        result = SimpleNamespace(prefix_len=0)
        comp.commit_insert_component_data(node, True, params, result, [])
        # 4096 tokens / 1024 group = 4 boundaries, each retaining its page slice.
        self.assertEqual(tree.set_component_device_value.call_count, 4)
        allocator = comp.cache.token_to_kv_pool_allocator
        self.assertEqual(allocator.retain_c128_pages.call_count, 4)
        for idx, bnode in enumerate(boundary_nodes):
            call_args = tree.set_component_device_value.call_args_list[idx].args
            self.assertEqual(call_args[0], bnode.id)
            self.assertTrue(torch.equal(call_args[2], pages[idx : idx + 1]))

    def test_redistribute_copies_session_ref(self):
        new_parent, child = _node(10), _node(11)
        child.component_data[CT].session_ref = 3
        _component().redistribute_on_node_split(new_parent, child)
        self.assertEqual(new_parent.component_data[CT].session_ref, 3)

    def test_redistribute_requires_no_session_ids(self):
        new_parent, child = _node(10), _node(11)
        new_parent.component_data[CT].session_ids = {"s"}
        with self.assertRaises(AssertionError):
            _component().redistribute_on_node_split(new_parent, child)


class TestEviction(CustomTestCase):
    def _comp(self, node, tree=None):
        root = _root()
        node.parent = root
        self.tree = tree or _tree_core(root, {0: root, 1: node})
        return _component(self.tree), root

    def test_evicts_device_and_promotes_host(self):
        node = _node(1)
        node.component_data[CT].value = torch.tensor([1, 2])
        node.component_data[CT].host_value = torch.tensor([3])
        comp, _ = self._comp(node)
        self.tree.component_evictable_size_[CT] = 2
        device_frees, host_frees = {CT: []}, {CT: []}
        counts = comp.evict_component(
            node, device_frees, host_frees, [], EvictLayer.DEVICE
        )
        self.assertEqual(counts, (0, 0))
        self.assertEqual(len(device_frees[CT]), 1)
        self.assertIsNone(node.component_data[CT].value)
        self.tree.host_lru_lists[CT].insert_mru.assert_called_once_with(node)
        self.assertEqual(self.tree.component_evictable_size_[CT], 0)

    def test_evicts_host(self):
        node = _node(1)
        node.component_data[CT].host_value = torch.tensor([3])
        comp, _ = self._comp(node)
        host_frees = {CT: []}
        comp.evict_component(node, {CT: []}, host_frees, [], EvictLayer.HOST)
        self.assertEqual(len(host_frees[CT]), 1)
        self.assertIsNone(node.component_data[CT].host_value)

    def test_apply_action_releases_pages(self):
        comp, _ = self._comp(_node(1))
        comp.apply_component_action(
            FreeComponentDeviceSlot([torch.tensor([1, 2])], component_type=CT)
        )
        comp.cache.token_to_kv_pool_allocator.release_c128_pages.assert_called_once()

    def test_apply_action_rejects_unknown(self):
        comp, _ = self._comp(_node(1))
        with self.assertRaises(AssertionError):
            # Host frees route through the cache controller, so only an action
            # this component never emits reaches the reject branch.
            comp.apply_component_action(SWARebuild(0, None))

    def test_eviction_priority(self):
        comp, _ = self._comp(_node(1))
        self.assertEqual(comp.eviction_priority(True), 0)
        self.assertEqual(comp.eviction_priority(False), 2)


class TestLocksAndHostFree(CustomTestCase):
    def _comp(self, node, is_write_back=False):
        root = _root()
        node.parent = root
        tree = _tree_core(root, {0: root, 1: node}, is_write_back=is_write_back)
        return _component(tree), tree

    def test_acquire_component_lock(self):
        for case, host_val, write_back, lock_host, exp_ref, exp_calls in (
            ("device_noop", torch.tensor([1]), False, False, 0, 0),
            ("host_increments", torch.tensor([1]), False, True, 1, 1),
            ("absent_host_skips", None, False, True, 0, 0),
            ("write_back_increments", None, True, True, 1, 1),
        ):
            with self.subTest(case=case):
                node = _node(1)
                node.component_data[CT].host_value = host_val
                comp, tree = self._comp(node, is_write_back=write_back)
                res = MagicMock()
                out = comp.acquire_component_lock(node, res, lock_host=lock_host)
                self.assertIs(out, res)
                self.assertEqual(node.component_data[CT].host_lock_ref, exp_ref)
                self.assertEqual(tree._update_evictable_leaf_sets.call_count, exp_calls)
                if exp_ref:
                    res.set_lock_uuid.assert_called_once_with(CT, None, lock_host=True)
                else:
                    res.set_lock_uuid.assert_not_called()

    def test_release_decrements(self):
        node = _node(1)
        node.component_data[CT].host_value = torch.tensor([1])
        node.component_data[CT].host_lock_ref = 2
        comp, tree = self._comp(node)
        params = SimpleNamespace(component_host_lock_uuids={CT})
        comp.release_component_lock(node, params, lock_host=True)
        self.assertEqual(node.component_data[CT].host_lock_ref, 1)
        tree._update_evictable_leaf_sets.assert_called_once()

    def test_release_skips_when_uuid_absent(self):
        node = _node(1)
        node.component_data[CT].host_value = torch.tensor([1])
        node.component_data[CT].host_lock_ref = 1
        comp, tree = self._comp(node)
        # The lock UUID set records what this path locked; without an entry the
        # release must not touch the refcount.
        comp.release_component_lock(
            node, SimpleNamespace(component_host_lock_uuids=set()), lock_host=True
        )
        self.assertEqual(node.component_data[CT].host_lock_ref, 1)
        # The device path never took a host lock either.
        comp.release_component_lock(
            node, SimpleNamespace(component_host_lock_uuids={CT}), lock_host=False
        )
        self.assertEqual(node.component_data[CT].host_lock_ref, 1)
        tree._update_evictable_leaf_sets.assert_not_called()

    def test_free_host_values(self):
        t1, t2 = torch.tensor([1]), torch.tensor([2])
        comp, _ = self._comp(_node(1))
        comp.free_host_values([t1])
        host_pool = SimpleNamespace(free=MagicMock())
        comp._c128_kv_pool_host = host_pool
        comp.free_host_values([t1, t2])
        self.assertEqual(host_pool.free.call_count, 2)
        self.assertIs(host_pool.free.call_args_list[0].args[0], t1)
        self.assertIs(host_pool.free.call_args_list[1].args[0], t2)


class TestCacheLenHelpers(CustomTestCase):
    def test_prepare_for_caching_req_without_eagle(self):
        root = _root()
        comp = _component(_tree_core(root, {0: root}))
        comp.cache.req_to_token_pool.req_to_c128_sidecar = torch.arange(8).view(1, 8)
        params = SimpleNamespace()
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0))
        cache_len = comp.prepare_for_caching_req(
            req, params, token_ids_len=3000, is_finished=False
        )
        self.assertEqual(cache_len, 2048)
        self.assertTrue(torch.equal(params.c128_value, torch.arange(2)))

    def test_prepare_for_caching_req_eagle_keeps_boundary_token(self):
        root = _root()
        comp = _component(_tree_core(root, {0: root}, is_eagle=True))
        comp.cache.req_to_token_pool.req_to_c128_sidecar = torch.arange(8).view(1, 8)
        params = SimpleNamespace()
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0))
        cache_len = comp.prepare_for_caching_req(
            req, params, token_ids_len=3000, is_finished=False
        )
        self.assertEqual(cache_len, 2049)

    def test_floor_cache_len(self):
        root = _root()
        comp = _component(_tree_core(root, {0: root}))
        self.assertEqual(comp.floor_cache_len(3000), 2048)
        self.assertEqual(comp.floor_cache_len(1023), 0)
        comp.tree_core.is_eagle = True
        self.assertEqual(comp.floor_cache_len(3000), 2049)
        self.assertEqual(comp.floor_cache_len(0), 0)


class TestBlockGeometry(CustomTestCase):
    def setUp(self):
        self.root = _root()
        self.tree = _tree_core(self.root, {0: self.root})
        self.comp = _component(self.tree)

    def test_block_pages_and_group_tokens(self):
        self.assertEqual(self.comp.block_pages(), PAGE)
        self.tree.page_size = 16
        self.assertEqual(self.comp._group_tokens(), 16 * PAGE)

    def test_endpoint_keys_select_block_boundaries(self):
        node = _node(1, key=list(range(16)), parent=self.root)
        node.hash_value = [f"h{i}" for i in range(16)]
        # page_size=1 -> node covers pages 1..16; blocks every 8 pages.
        self.assertEqual(self.comp._block_endpoint_keys(node, 2), ["h7", "h15"])
        self.assertEqual(self.comp._block_endpoint_keys(node, 1), ["h15"])
        self.assertEqual(self.comp._block_endpoint_keys(node, 0), [])

    def test_endpoint_keys_use_absolute_offsets(self):
        a = _node(1, key=list(range(8)), parent=self.root)
        b = _node(2, key=list(range(8)), parent=a)
        b.hash_value = [f"h{i}" for i in range(8)]
        # b starts at page 8, so its last hash is page 16 -> a boundary.
        self.assertEqual(self.comp._block_endpoint_keys(b, 1), ["h7"])

    def test_no_boundary_in_span(self):
        node = _node(1, key=list(range(4)), parent=self.root)
        node.hash_value = ["h0", "h1"]
        self.assertEqual(self.comp._block_endpoint_keys(node, 1), [])


class TestPrefetchStaging(CustomTestCase):
    def _comp(self, host_pool=None):
        root = _root()
        return _component(
            _tree_core(root, {0: root}, page_size=16), host_pool=host_pool
        )

    def test_prepare_prefetch_requires_host_pool(self):
        self.assertEqual(
            self._comp().prepare_prefetch(0, prefetch_tokens=512).staging_tokens, 0
        )

    def test_prepare_prefetch_rounds_to_groups(self):
        comp = self._comp(host_pool=SimpleNamespace())
        # group = 16 * 8 = 128 tokens.
        self.assertEqual(
            comp.prepare_prefetch(0, prefetch_tokens=300).staging_tokens, 256
        )
        self.assertEqual(
            comp.prepare_prefetch(0, prefetch_tokens=100).staging_tokens, 0
        )

    def test_alloc_staging_returns_none_without_pool(self):
        self.assertIsNone(self._comp().alloc_prefetch_staging(4))

    def test_alloc_staging_retries_after_eviction(self):
        host_pool = SimpleNamespace(
            alloc=MagicMock(side_effect=[None, torch.tensor([1, 2])])
        )
        comp = self._comp(host_pool=host_pool)
        out = comp.alloc_prefetch_staging(2)
        self.assertTrue(torch.equal(out, torch.tensor([1, 2])))
        comp.cache.evict_host.assert_called_once_with(2, CT)

    def test_alloc_staging_success_first_try(self):
        host_pool = SimpleNamespace(alloc=MagicMock(return_value=torch.tensor([3])))
        comp = self._comp(host_pool=host_pool)
        self.assertTrue(torch.equal(comp.alloc_prefetch_staging(1), torch.tensor([3])))
        comp.cache.evict_host.assert_not_called()


class TestCommitPrefetch(CustomTestCase):
    def setUp(self):
        self.root = _root()
        # The host-inserted leaf spans exactly one C128 block from the root, so
        # its endpoint is a block boundary and publishing reuses this node.
        self.node = _node(1, key=tuple(range(PAGE)), parent=self.root)
        self.tree = _tree_core(self.root, {0: self.root, 1: self.node})
        self.comp = _component(self.tree)
        self.insert_result = SimpleNamespace(inserted_host_node=1)

    def _transfer(self, numel=PAGE):
        return PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128,
            host_indices=torch.arange(numel),
        )

    def _commit(self, transfers, actions, insert_result=None, storage_result=None):
        self.comp.commit_hicache_transfer(
            self.root,
            CacheTransferPhase.PREFETCH,
            transfers,
            cache_actions=actions,
            insert_result=insert_result,
            pool_storage_result=storage_result,
        )

    def test_noop_transfers(self):
        empty = PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128,
            host_indices=torch.zeros(0, dtype=torch.int64),
        )
        for case, transfers in (("no_transfers", []), ("empty_indices", [empty])):
            with self.subTest(case=case):
                actions = []
                self._commit(transfers, actions)
                self.assertEqual(actions, [])
                self.assertIsNone(self.node.component_data[CT].host_value)

    def test_rejections_free_slots(self):
        cases = (
            ("partial_hit", None, self.insert_result, _storage_result(0)),
            ("missing_target", None, None, _storage_result(1)),
            (
                "already_published_page",
                torch.tensor([5]),
                self.insert_result,
                _storage_result(1),
            ),
        )
        for case, existing, ins, storage in cases:
            with self.subTest(case=case):
                self.node.component_data[CT].host_value = existing
                actions = []
                self._commit([self._transfer()], actions, ins, storage)
                self.assertEqual(len(actions), 1)
                self.assertIsInstance(actions[0], FreeComponentHostSlot)

    def test_full_hit_publishes_slots(self):
        actions = []
        self._commit(
            [self._transfer()], actions, self.insert_result, _storage_result(1)
        )
        self.assertEqual(actions, [])
        # The page lands on the block endpoint, which is this node itself.
        self.tree._split_node.assert_not_called()
        stored = self.node.component_data[CT].host_value
        self.assertTrue(torch.equal(stored, torch.arange(PAGE)))
        self.tree.host_lru_lists[CT].insert_mru.assert_called_once_with(self.node)


class TestExpandPageIndices(CustomTestCase):
    def test_expands_each_page(self):
        out = C128SidecarComponent._expand_page_indices(torch.tensor([2, 3]), 4)
        self.assertTrue(torch.equal(out, torch.tensor([8, 9, 10, 11, 12, 13, 14, 15])))

    def test_empty_stays_empty_int64(self):
        out = C128SidecarComponent._expand_page_indices(torch.zeros(0), 4)
        self.assertEqual(out.numel(), 0)
        self.assertEqual(out.dtype, torch.int64)


class TestBuildTransfers(CustomTestCase):
    def setUp(self):
        self.root = _root()
        self.node = _node(1, parent=self.root)
        self.tree = _tree_core(self.root, {0: self.root, 1: self.node})
        self.comp = _component(self.tree)

    def test_backup_host_without_pages(self):
        self.assertIsNone(
            self.comp.build_hicache_transfers(self.node, CacheTransferPhase.BACKUP_HOST)
        )

    def test_backup_host_expands_pages(self):
        self.node.component_data[CT].value = torch.tensor([1])
        transfers = self.comp.build_hicache_transfers(
            self.node, CacheTransferPhase.BACKUP_HOST
        )
        self.assertEqual(len(transfers), 1)
        self.assertEqual(transfers[0].nodes_to_load, [1])
        self.assertEqual(transfers[0].device_indices.numel(), PAGE)

    def test_backup_storage_guard_conditions(self):
        cases = (
            ("no_host", None, (), None),
            ("no_hashes", torch.arange(PAGE), (), None),
            # Span starts at page 2 -> single page 3 is not a block boundary.
            ("no_block_endpoints", torch.arange(PAGE), (0, 1, 2), ["h0"]),
            (
                "short_host_slots",
                torch.arange(PAGE - 1),
                tuple(range(8)),
                [f"h{i}" for i in range(8)],
            ),
        )
        for case, host_val, key, hashes in cases:
            with self.subTest(case=case):
                self.node.component_data[CT].host_value = host_val
                self.node.key = key
                self.node.hash_value = hashes
                self.assertIsNone(
                    self.comp.build_hicache_transfers(
                        self.node, CacheTransferPhase.BACKUP_STORAGE
                    )
                )

    def test_backup_storage_emits_block_transfer(self):
        self.node.key = tuple(range(16))
        self.node.hash_value = [f"h{i}" for i in range(16)]
        self.node.component_data[CT].host_value = torch.arange(2 * PAGE)
        transfers = self.comp.build_hicache_transfers(
            self.node, CacheTransferPhase.BACKUP_STORAGE
        )
        self.assertEqual(len(transfers), 1)
        transfer = transfers[0]
        self.assertEqual(transfer.keys, ["h7", "h15"])
        self.assertEqual(transfer.hit_policy, PoolHitPolicy.BLOCK_GROUPS)
        self.assertEqual(transfer.block_pages, PAGE)
        self.assertEqual(transfer.group_pages, 1)

    def test_prefetch_requires_staging_blocks(self):
        self.assertIsNone(
            self.comp.build_hicache_transfers(
                self.node, CacheTransferPhase.PREFETCH, staging_tokens=0
            )
        )

    def test_prefetch_emits_placeholder_keys(self):
        self.tree.page_size = 16
        transfers = self.comp.build_hicache_transfers(
            self.node,
            CacheTransferPhase.PREFETCH,
            staging_tokens=256,
            prefetch_tokens=256,
        )
        self.assertEqual(len(transfers), 1)
        self.assertEqual(transfers[0].keys, ["__placeholder__"] * 2)

    def test_load_back_without_backed_up_parents(self):
        self.node.evicted = True
        self.assertIsNone(
            self.comp.build_hicache_transfers(self.node, CacheTransferPhase.LOAD_BACK)
        )

    def test_load_back_collects_host_values(self):
        self.node.evicted = True
        self.node.component_data[CT].host_value = torch.tensor([7, 8])
        transfers = self.comp.build_hicache_transfers(
            self.node, CacheTransferPhase.LOAD_BACK
        )
        self.assertEqual(len(transfers), 1)
        self.assertTrue(torch.equal(transfers[0].host_indices, torch.tensor([7, 8])))
        self.assertEqual(transfers[0].nodes_to_load, [1])

    def test_unknown_phase_returns_none(self):
        self.assertIsNone(self.comp.build_hicache_transfers(self.node, "other"))


class TestCommitTransfers(CustomTestCase):
    def setUp(self):
        self.root = _root()
        self.node = _node(1, parent=self.root)
        self.tree = _tree_core(self.root, {0: self.root, 1: self.node})
        self.comp = _component(self.tree)

    def test_backup_host_publishes_and_promotes(self):
        transfer = PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128, host_indices=torch.tensor([1, 2])
        )
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.BACKUP_HOST, [transfer], cache_actions=[]
        )
        self.assertTrue(
            torch.equal(self.node.component_data[CT].host_value, torch.tensor([1, 2]))
        )
        self.tree.host_lru_lists[CT].insert_mru.assert_called_once_with(self.node)

    def test_backup_host_keeps_existing_device_value(self):
        self.node.component_data[CT].value = torch.tensor([9])
        transfer = PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128, host_indices=torch.tensor([1])
        )
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.BACKUP_HOST, [transfer], cache_actions=[]
        )
        self.tree.host_lru_lists[CT].insert_mru.assert_not_called()

    def test_backup_host_without_transfers(self):
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.BACKUP_HOST, [], cache_actions=[]
        )
        self.assertIsNone(self.node.component_data[CT].host_value)

    def test_load_back_without_device_indices(self):
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.LOAD_BACK, [], cache_actions=[]
        )
        transfer = PoolTransfer(name=PoolName.DEEPSEEK_V4_C128, host_indices=None)
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.LOAD_BACK, [transfer], cache_actions=[]
        )
        self.tree.set_component_device_value.assert_not_called()

    def test_load_back_retains_unique_pages(self):
        self.node.component_data[CT].host_value = torch.arange(PAGE)
        # Device slots: PAGE copies of page 3 then PAGE copies of page 4.
        device = torch.cat(
            [torch.full((PAGE,), 3 * PAGE), torch.full((PAGE,), 4 * PAGE)]
        )
        other = _node(2, parent=self.node)
        other.component_data[CT].host_value = torch.arange(PAGE)
        self.tree.node_by_id = lambda nid: {0: self.root, 1: self.node, 2: other}[nid]
        transfer = PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128,
            host_indices=torch.arange(2 * PAGE),
            device_indices=device,
            nodes_to_load=[1, 2],
        )
        self.comp.commit_hicache_transfer(
            self.node, CacheTransferPhase.LOAD_BACK, [transfer], cache_actions=[]
        )
        allocator = self.comp.cache.token_to_kv_pool_allocator
        self.assertEqual(allocator.retain_c128_pages.call_count, 2)
        self.assertEqual(self.tree.set_component_device_value.call_count, 2)
        for idx, (nid, page_id) in enumerate(((1, 3), (2, 4))):
            retained = allocator.retain_c128_pages.call_args_list[idx].args[0]
            self.assertTrue(torch.equal(retained, torch.tensor([page_id])))
            dev_args = self.tree.set_component_device_value.call_args_list[idx].args
            self.assertEqual(dev_args[0], nid)
            self.assertTrue(torch.equal(dev_args[2], torch.tensor([page_id])))


class TestDriveHostEviction(CustomTestCase):
    def test_noop_without_tokens_or_pool(self):
        root = _root()
        leaf = _node(1, parent=root)
        tree = _tree_core(root, {0: root, 1: leaf})
        tree.evictable_host_leaves = {leaf}
        _component(tree, host_pool=None).drive_host_eviction(
            1, {}, {CT: []}, {CT: []}, []
        )
        _component(tree, host_pool=SimpleNamespace()).drive_host_eviction(
            0, {}, {CT: []}, {CT: []}, []
        )
        tree._evict_host_leaf.assert_not_called()

    def test_evicts_until_tracker_reaches_target(self):
        root = _root()
        leaf = _node(1, parent=root)
        tree = _tree_core(root, {0: root, 1: leaf})
        tree.evictable_host_leaves = {leaf}
        comp = _component(tree, host_pool=SimpleNamespace())
        tracker = {}

        def _evict(node, tracker, device_frees, host_frees, cache_actions):
            host_frees.setdefault(CT, []).append(torch.arange(PAGE))

        tree._evict_host_leaf.side_effect = _evict
        comp.drive_host_eviction(PAGE, tracker, {CT: []}, {CT: []}, [])
        self.assertEqual(tracker[CT], PAGE)


if __name__ == "__main__":
    unittest.main()

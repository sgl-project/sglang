"""InsertParams.walk_start: an insert that starts at the node its request holds
locked must leave the same tree as one that walks from the root."""

import unittest
from array import array
from unittest import mock

import torch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_children,
    node_device_value,
    node_parent,
    node_token_ids,
)
from sglang.test.kits.unified_radix_cache.mixins import UnifiedRadixCacheFixtures
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")

FULL = (ComponentType.FULL,)
CONFIGS = (
    CacheConfig(page_size=1, components=FULL),
    CacheConfig(page_size=4, components=FULL),
    CacheConfig(
        page_size=4,
        components=(ComponentType.FULL, ComponentType.SWA),
        sliding_window_size=4,
    ),
    CacheConfig(page_size=1, components=(ComponentType.FULL, ComponentType.MAMBA)),
)


def _values(cache, node_id, components):
    values = (node_device_value(cache, node_id, c) for c in components)
    return tuple(None if v is None else v.tolist() for v in values)


def _dump(cache, components, node_id=None):
    """Every node below node_id: tokens, priority, hit count, values, children."""
    if node_id is None:
        node_id = cache.root_node_handle()
    nodes = []
    for child in node_children(cache, node_id):
        node = cache.tree_core.node_by_id(child)
        nodes.append(
            (
                list(node_token_ids(cache, child)),
                node.priority,
                node.hit_count,
                _values(cache, child, components),
                _dump(cache, components, child),
            )
        )
    return sorted(nodes, key=lambda n: n[0])


def _spy_offsets(tree_core):
    """Record the key offset at which each walk step reads the key."""
    offsets, step = [], tree_core._insert_walk_step

    def record(state):
        offsets.append(state.key_offset)
        step(state)

    return offsets, mock.patch.object(tree_core, "_insert_walk_step", record)


@unittest.skipUnless(torch.cuda.is_available(), "cache fixtures need CUDA")
class TestInsertWalkStart(UnifiedRadixCacheFixtures, CustomTestCase):
    cfg = CONFIGS[0]

    def _tree(self):
        """Pages 0-1 and 2 as separate nodes on the request's path, plus a branch
        after page 1. Returns the fixture, page 2's parent and page 2's node."""
        fixture = build_fixture(self.cfg, tree_core_backend="python")
        cache, ps = fixture[0], self.cfg.page_size
        self._insert(*fixture, self._make_seq(1, 2))
        self._insert(*fixture, self._make_seq(1, 3))
        self._insert(*fixture, self._make_seq(1, 2) + self._make_seq(300, 1))
        held = match_prefix(cache, self._make_seq(1, 3)).last_device_node
        self.assertEqual(list(node_token_ids(cache, held)), self._make_seq(1, 3)[-ps:])
        return fixture, node_parent(cache, held), held

    def _extend(self, fixture, held, walk_start, *, pages=5, **params):
        """Insert ``pages`` pages for a request that holds ``held`` (3 pages)."""
        cache, allocator, req_to_token_pool = fixture
        ps = self.cfg.page_size
        value = cache.path_device_indices(held)
        if pages > 3:
            value = torch.cat([value, self._alloc(allocator, (pages - 3) * ps)])
        defaults = dict(prev_prefix_len=3 * ps, inserted_len=2 * ps, priority=7)
        params = InsertParams(
            key=RadixKey(array("q", self._make_seq(1, pages))),
            value=value[: pages * ps],
            walk_start=walk_start,
            **{**defaults, **params},
        )
        if self.cfg.has_mamba:
            req = self._make_req(req_to_token_pool)
            params.mamba_value = req.kv.mamba_pool_idx.unsqueeze(0)
        lock = cache.inc_lock_ref(held)
        offsets, spy = _spy_offsets(cache.tree_core)
        with spy:
            result = cache.insert(params)
        cache.dec_lock_ref(held, lock.to_dec_params())
        cache.sanity_check()
        return result, offsets

    def _assert_same_as_root_walk(self, pages, first_offset, hint, **params):
        """The insert with walk_start=hint(head, held) reads the key first at
        ``first_offset`` pages and leaves the tree of an insert without a hint."""
        outcome = []
        for use_hint in (False, True):
            fixture, head, held = self._tree()
            start = hint(head, held) if use_hint else None
            result, offsets = self._extend(fixture, held, start, pages=pages, **params)
            expected = first_offset * self.cfg.page_size if use_hint else 0
            self.assertEqual(offsets[0], expected)
            outcome.append(
                (
                    result.prefix_len,
                    _dump(fixture[0], self.cfg.components),
                    fixture[1].available_size(),
                )
            )
        self.assertEqual(outcome[0], outcome[1])

    def test_held_node_gives_the_tree_of_a_root_walk(self):
        for cfg in CONFIGS:
            for pages in (3, 5):
                with self.subTest(cfg=cfg.label, pages=pages):
                    self.cfg = cfg
                    self._assert_same_as_root_walk(pages, 3, lambda head, held: held)

    def test_counted_prefix_is_not_counted_again(self):
        """Only nodes past inserted_len gain a hit, wherever the walk starts."""
        ps = self.cfg.page_size
        for inserted in (0, 2 * ps, 3 * ps):
            with self.subTest(inserted_len=inserted):
                self._assert_same_as_root_walk(
                    5, 3, lambda head, held: held, inserted_len=inserted
                )

    def test_walk_goes_on_below_the_start(self):
        """From the head, the walk still matches the held node and then adds a leaf."""
        self._assert_same_as_root_walk(5, 2, lambda head, held: head)

    def test_unusable_hints_walk_from_the_root(self):
        ps = self.cfg.page_size
        # Past prev_prefix_len: that part may still hold duplicates to free.
        self._assert_same_as_root_walk(
            5, 0, lambda head, held: held, prev_prefix_len=3 * ps - 1
        )
        # Deeper than the key.
        self._assert_same_as_root_walk(2, 0, lambda head, held: held)

    def test_root_and_other_branch_walk_from_the_root(self):
        for name in ("root", "other branch"):
            with self.subTest(name):
                fixture, head, held = self._tree()
                cache = fixture[0]
                (other,) = (n for n in node_children(cache, head) if n != held)
                start = cache.root_node_handle() if name == "root" else other
                result, offsets = self._extend(fixture, held, start)
                self.assertEqual(offsets[0], 0)
                self.assertEqual(result.prefix_len, 3 * self.cfg.page_size)

    def test_hicache_walks_from_the_root(self):
        """With a host tier the walk also decides backups, so it takes no shortcut."""
        cache, allocator, req_to_token_pool = self._build_hicache_fixture()
        self._insert(cache, allocator, req_to_token_pool, [1, 2, 3])
        (held,) = node_children(cache, cache.root_node_handle())
        _, offsets = self._extend((cache, allocator, req_to_token_pool), held, held)
        self.assertEqual(offsets[0], 0)

    def test_offset_walk_splits_a_node_deep_in_the_key(self):
        """A mismatch inside a node that starts past offset 0 splits it there."""
        for cfg in CONFIGS[:2]:
            with self.subTest(cfg=cfg.label):
                self.cfg = cfg
                ps = cfg.page_size
                fixture = build_fixture(cfg, tree_core_backend="python")
                cache = fixture[0]
                self._insert(*fixture, self._make_seq(1, 2))
                self._insert(*fixture, self._make_seq(1, 6))
                tokens = self._make_seq(1, 4) + self._make_seq(300, 2)
                result = self._insert(*fixture, tokens)
                self.assertEqual(result.prefix_len, 4 * ps)
                (head,) = node_children(cache, cache.root_node_handle())
                (middle,) = node_children(cache, head)
                self.assertEqual(
                    list(node_token_ids(cache, middle)), tokens[2 * ps : 4 * ps]
                )
                tails = [
                    list(node_token_ids(cache, n)) for n in node_children(cache, middle)
                ]
                self.assertCountEqual(
                    tails, [self._make_seq(1, 6)[4 * ps :], tokens[4 * ps :]]
                )
                cache.sanity_check()

    def test_checkpoints_start_at_the_lock_and_the_final_one_at_the_root(self):
        cache, allocator, req_to_token_pool = build_fixture(
            self.cfg, tree_core_backend="python"
        )
        req, kv_indices = self._make_inflight_req(
            cache, allocator, req_to_token_pool, range(1, 9), [9, 10], allocated=True
        )
        begin, starts = cache.tree_core.begin_insert, []

        def record(params):
            starts.append(params.walk_start)
            return begin(params)

        with mock.patch.object(cache.tree_core, "begin_insert", record):
            cache.checkpoint_into_tree(req, up_to=4)
            first_lock = req.lock.node
            cache.checkpoint_into_tree(req, up_to=8)
            req.finished_reason = FINISH_LENGTH(length=2)
            cache.checkpoint_into_tree(req, up_to=10)
        self.assertEqual(starts[:3], [None, first_lock, None])
        self.assertEqual(
            cache.path_device_indices(req.last_node).tolist(), kv_indices.tolist()
        )
        cache.unlock(req.lock)
        cache.sanity_check()
        cache.evict(EvictParams(num_tokens=10))
        self.assertEqual(allocator.available_size(), self.cfg.kv_size)


if __name__ == "__main__":
    unittest.main()

"""replay_rank_touch: redoing a match's LRU refresh from the best match node of an
earlier match changes the cache exactly as matching the prefix again would, on the
unified radix cache and on the plain radix cache, and a node that has left the tree
is refused."""

import itertools
import unittest
from array import array
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache import radix_cache as radix_cache_mod
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_tri_cache,
    setup_allocator_context,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SESSION_1 = (1, 2, 3, 4, 5, 6)
SESSION_2 = (7, 8, 9, 10, 11, 12)


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


class TestRankTouchReplay(CustomTestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        setup_allocator_context()

    def build(self, *, sessions=False):
        """Full + window + state cache with two two-node sessions, session 2
        matched last. Same calls, same relative LRU state."""
        with patch.object(
            envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND, "get", return_value="python"
        ):
            bundle, allocator, cache = build_tri_cache(sessions=sessions)
        state_slots = bundle.token_to_kv_pool_allocator.state_slots
        for tokens in (SESSION_1[:3], SESSION_1, SESSION_2[:3], SESSION_2):
            cache.insert(
                InsertParams(
                    key=RadixKey(array("q", tokens)),
                    value=allocator.alloc(len(tokens)),
                    mamba_value=state_slots.alloc(1).reshape(1),
                )
            )
        leaves = {s: _match(cache, s).best_match_node for s in (SESSION_1, SESSION_2)}
        return cache, leaves

    @staticmethod
    def state(cache):
        """Mamba device LRU (MRU first) and all nodes by last access, each node named
        by its token path, so two caches compare whatever their NodeIds."""
        core = cache.tree_core

        def path(node):
            tokens = []
            while node is not None and node is not core.root_node:
                tokens[:0] = list(node.key.token_ids)
                node = node.parent
            return tuple(tokens)

        lru = core.lru_lists[ComponentType.MAMBA]
        mamba = []
        node = lru.head.lru_next[lru._pt]
        while node is not lru.tail:
            if node.id in lru.cache:
                mamba.append(path(node))
            node = node.lru_next[lru._pt]
        stamps = [
            path(n)
            for n in sorted(core._node_arena.values(), key=lambda n: n.last_access_time)
        ]
        return mamba, stamps

    def test_replay_changes_the_cache_as_a_full_match_does(self):
        matched, _ = self.build()
        replayed, leaves = self.build()
        self.assertEqual(self.state(replayed), self.state(matched))
        before = self.state(replayed)

        _match(matched, SESSION_1)
        self.assertTrue(replayed.replay_rank_touch(leaves[SESSION_1]))

        self.assertEqual(self.state(replayed), self.state(matched))
        self.assertNotEqual(self.state(replayed), before)
        # The used state went to the MRU end and session 1's path is the newest.
        self.assertEqual(self.state(replayed)[0][0], SESSION_1)
        self.assertEqual(self.state(replayed)[1][-1], SESSION_1)

    def test_a_node_that_left_the_tree_is_refused(self):
        cache, leaves = self.build()
        cache.reset()
        self.assertFalse(cache.replay_rank_touch(leaves[SESSION_1]))
        self.assertFalse(cache.replay_rank_touch(10**15))  # never issued
        self.assertFalse(cache.replay_rank_touch(None))

    def test_session_caches_are_matched_again(self):
        cache, leaves = self.build(sessions=True)
        self.assertFalse(cache.replay_rank_touch(leaves[SESSION_1]))


class TestRadixRankTouchReplay(CustomTestCase):
    """The plain radix cache stamps the root and the matched path."""

    A = tuple(range(1, 9))
    B = (1, 2, 3, 4, 20, 21, 22, 23)  # splits A after four tokens
    C = tuple(range(30, 38))

    @staticmethod
    def ticking(clock):
        return patch.object(radix_cache_mod.time, "monotonic", side_effect=clock)

    def build(self, page_size):
        """A tree of four nodes under the root, A and C matched (C last); each
        stamp is the next tick of the returned fake clock."""
        clock = itertools.count(1)
        cache = RadixCache.create_simulated(page_size=page_size)
        with self.ticking(clock):
            for tokens in (self.A, self.B, self.C):
                cache.insert(
                    InsertParams(
                        key=RadixKey(array("q", tokens)),
                        value=torch.empty(len(tokens), dtype=torch.bool),
                    )
                )
            # Each request continues past its cached prompt.
            nodes = {
                t: _match(cache, t + (99,)).best_match_node for t in (self.A, self.C)
            }
        return cache, nodes, clock

    @staticmethod
    def state(cache):
        """Every node, as its token path, with its stamp."""
        out, stack = {}, [(cache.root_node, ())]
        while stack:
            node, path = stack.pop()
            out[path] = node.last_access_time
            for child in node.children.values():
                stack.append((child, path + tuple(child.key.token_ids)))
        return out

    def check(self, page_size, *, split, path):
        matched, _, clock_m = self.build(page_size)
        replayed, nodes, clock_r = self.build(page_size)
        if split:  # a later request splits A's first node; A's nodes stay
            for cache, clock in ((matched, clock_m), (replayed, clock_r)):
                with self.ticking(clock):
                    _match(cache, self.A[:2] + (98,))
        self.assertEqual(self.state(replayed), self.state(matched))
        before = self.state(replayed)
        with self.ticking(clock_m):
            _match(matched, self.A + (99,))
        with self.ticking(clock_r):
            self.assertTrue(replayed.replay_rank_touch(nodes[self.A]))
        after = self.state(replayed)
        self.assertEqual(after, self.state(matched))
        self.assertNotEqual(after, before)
        newest = max(after.values())
        self.assertEqual({p for p, t in after.items() if t == newest}, path)

    def test_replay_stamps_what_a_match_stamps(self):
        for page_size in (1, 4):
            with self.subTest(page_size=page_size):
                self.check(page_size, split=False, path={(), self.A[:4], self.A})

    def test_replay_after_a_split_stamps_the_longer_path(self):
        self.check(1, split=True, path={(), self.A[:2], self.A[:4], self.A})

    def test_a_node_that_left_the_tree_is_refused(self):
        cache, nodes, _ = self.build(1)
        cache._delete_leaf(nodes[self.C])
        self.assertFalse(cache.replay_rank_touch(nodes[self.C]))
        self.assertTrue(cache.replay_rank_touch(nodes[self.A]))
        cache.reset()
        self.assertFalse(cache.replay_rank_touch(nodes[self.A]))
        self.assertFalse(cache.replay_rank_touch(None))


if __name__ == "__main__":
    unittest.main()

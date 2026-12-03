"""Unit tests for --schedule-policy peek-lpm and its pending radix tree.

CPU-only, no model. Tests that need the optional ``peek`` package
(``pip install "sglang[peek]"``) are skipped without it.
"""

import random
import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers import pending_tree as pending_tree_mod
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policy import CacheAwarePolicy, SchedulePolicy
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HAS_PEEK = pending_tree_mod.peek_available()


def _make_req(rid, ids):
    return Req(rid, "", array("q", ids), SamplingParams())


def _policy(name, tree_cache):
    return SchedulePolicy(
        policy=name,
        tree_cache=tree_cache,
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
    )


def _cache_with(*prefixes):
    tree_cache = RadixCache.create_simulated()
    for p in prefixes:
        tree_cache.insert(InsertParams(key=RadixKey(token_ids=array("q", p))))
    return tree_cache


class TestPeekLpmRegistration(CustomTestCase):
    def test_registered_as_cache_aware(self):
        self.assertEqual(CacheAwarePolicy("peek-lpm"), CacheAwarePolicy.PEEK_LPM)

    def test_missing_peek_raises_clear_error(self):
        with patch.object(pending_tree_mod, "_PendingTree", None):
            with self.assertRaises(ImportError) as ctx:
                _policy("peek-lpm", RadixCache.create_simulated())
        self.assertIn("sglang[peek]", str(ctx.exception))

    def test_disabled_cache_degrades_to_fcfs_without_peek(self):
        # Like lpm, peek-lpm needs a prefix cache; without one it is FCFS and
        # builds no pending tree, so it must not require peek either.
        with patch.object(pending_tree_mod, "_PendingTree", None):
            sp = _policy("peek-lpm", RadixCache.create_simulated(disable=True))
        self.assertIsNone(sp.pending_tree)


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
class TestPendingQueueTree(CustomTestCase):
    def test_insert_and_remove(self):
        t = pending_tree_mod.PendingQueueTree()
        a, b = _make_req("a", [1, 2, 3]), _make_req("b", [1, 2, 4])
        t.sync([a, b])
        self.assertEqual(t.tree.pending_demand([1, 2]), 2)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 1)
        t.sync([b])
        self.assertEqual(len(t), 1)
        self.assertEqual(t.tree.pending_demand([1, 2]), 1)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 0)

    def test_resync_is_idempotent(self):
        t = pending_tree_mod.PendingQueueTree()
        q = [_make_req("a", [1, 2, 3])]
        t.sync(q)
        t.sync(q)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 1)

    def test_same_size_swap_removes_departed(self):
        # One request leaves and another arrives in the same pass: the queue
        # size is unchanged but the departed request must still be removed.
        t = pending_tree_mod.PendingQueueTree()
        t.sync([_make_req("a", [1, 2, 3])])
        t.sync([_make_req("b", [7, 8, 9])])
        self.assertEqual(len(t), 1)
        self.assertEqual(t.tree.pending_demand([1, 2, 3]), 0)
        self.assertEqual(t.tree.pending_demand([7, 8, 9]), 1)

    def test_retracted_request_is_reinserted_with_its_output(self):
        t = pending_tree_mod.PendingQueueTree()
        r = _make_req("a", [1, 2, 3])
        t.sync([r])
        t.sync([])
        r.output_ids = array("q", [4, 5])
        t.sync([r])
        self.assertEqual(t.tree.tokens(t.rid_int("a")), [1, 2, 3, 4, 5])

    def test_policy_keeps_tree_in_sync_with_queue(self):
        sp = _policy("peek-lpm", _cache_with([1, 2, 3]))
        q = [_make_req("a", [1, 2, 3, 4]), _make_req("b", [9, 9])]
        sp.calc_priority(q)
        self.assertEqual(len(sp.pending_tree), 2)
        sp.calc_priority(q[1:])
        self.assertEqual(len(sp.pending_tree), 1)


@unittest.skipUnless(_HAS_PEEK, "peek extra not installed")
class TestPeekLpmMatchesLpm(CustomTestCase):
    """peek-lpm must admit in exactly lpm's order."""

    def _orders(self, prefixes, reqs_ids):
        orders = []
        for name in ("lpm", "peek-lpm"):
            sp = _policy(name, _cache_with(*prefixes))
            q = [_make_req(f"r{i}", ids) for i, ids in enumerate(reqs_ids)]
            orders.append([r.rid for r in sp.calc_priority(q)])
        return orders

    def test_longest_prefix_first(self):
        lpm, peek = self._orders(
            [list(range(100)), [500, 501]],
            [[7, 7], list(range(50)) + [1], [500, 501, 502], list(range(100)) + [1]],
        )
        self.assertEqual(peek, lpm)
        self.assertEqual(lpm[0], "r3")

    def test_in_batch_dedup(self):
        # Cold requests that share a >=32-token prefix: only the first runs
        # ahead, the rest are deprioritized to the tail.
        shared = list(range(1000, 1040))
        lpm, peek = self._orders(
            [list(range(10))],
            [shared + [1], [5, 5], shared + [2], list(range(10)) + [3], shared + [3]],
        )
        self.assertEqual(peek, lpm)

    def test_random_queues(self):
        rng = random.Random(0)
        groups = [
            [rng.randrange(1 << 20) for _ in range(rng.randrange(1, 80))]
            for _ in range(6)
        ]
        for _ in range(20):
            cached = [g[: rng.randrange(1, len(g) + 1)] for g in rng.sample(groups, 3)]
            reqs = [
                rng.choice(groups)
                + [rng.randrange(1 << 20) for _ in range(rng.randrange(1, 5))]
                for _ in range(rng.randrange(1, 40))
            ]
            lpm, peek = self._orders(cached, reqs)
            self.assertEqual(peek, lpm)


if __name__ == "__main__":
    unittest.main()

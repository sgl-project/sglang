"""Unit tests for scan-resistant adaptive HiCache storage existence beliefs."""

from __future__ import annotations

import unittest

from sglang.srt.mem_cache.buffer_mode.storage_existence_cache import (
    ChainPagesPolicy,
    PoolExistenceBeliefs,
    StorageExistenceCache,
    TrailingWindowPolicy,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPoolExistenceBeliefsAdaptive(CustomTestCase):
    def test_scan_resistance_preserves_reused_hot_set(self):
        """A full-capacity one-off scan must not evict reused hot beliefs."""
        cap = 64
        beliefs = PoolExistenceBeliefs(max_entries=cap)
        hot_nodes = [[f"hot_{i}_{p}" for p in range(4)] for i in range(8)]  # 32 pages

        # Warmup + one reuse pass promotes the hot working set into protected.
        for node in hot_nodes:
            beliefs.add(node)
        for node in hot_nodes:
            self.assertTrue(beliefs.covered(node))
        self.assertEqual(beliefs.protected_size, 32)
        self.assertEqual(len(beliefs._entries), 32)

        # Stream 2x capacity of one-off scan pages.
        for s in range(cap * 2):
            beliefs.add([f"scan_{s}"])

        self.assertLessEqual(len(beliefs._entries), cap)
        # Every hot node remains fully covered (zero redundant re-writes).
        for node in hot_nodes:
            self.assertTrue(beliefs.covered(node))

    def test_ghost_never_produces_false_positives(self):
        """Evicted probationary entries recorded in the ghost table must still
        read as absent until re-learned by a verified add()."""
        beliefs = PoolExistenceBeliefs(max_entries=8)
        early = [f"k_{i}" for i in range(4)]
        later = [f"k_{i}" for i in range(4, 16)]

        beliefs.add(early)
        beliefs.add(later)

        for key in early:
            self.assertFalse(beliefs.contains(key))
            self.assertFalse(beliefs.covered([key]))

        # Verified re-admission hits the ghost table and promotes into protected.
        beliefs.add([early[0]])
        self.assertTrue(beliefs.contains(early[0]))
        self.assertGreaterEqual(beliefs.ghost_hits, 1)
        self.assertGreaterEqual(beliefs.protected_size, 1)

    def test_workload_phase_change_adapts_via_ghost_and_aging(self):
        """When an old hot set is abandoned and a larger new working set repeats,
        ghost-driven promotion and aging replace the obsolete protected set."""
        cap = 32
        beliefs = PoolExistenceBeliefs(max_entries=cap)
        old_hot = [f"old_{i}" for i in range(cap // 2)]
        beliefs.add(old_hot)
        self.assertTrue(beliefs.covered(old_hot))
        self.assertEqual(beliefs.protected_size, cap // 2)

        # New working set of size 0.75 * C = 24 pages repeats over passes.
        new_hot = [f"new_{i}" for i in range(24)]
        nodes = [new_hot[i : i + 4] for i in range(0, len(new_hot), 4)]

        for _pass in range(2):
            for node in nodes:
                if not beliefs.covered(node):
                    beliefs.add(node)

        # By pass 3, the new working set is completely stabilized with zero misses.
        misses = sum(1 for node in nodes if not beliefs.covered(node))
        self.assertEqual(misses, 0)
        self.assertLessEqual(len(beliefs._entries), cap)

    def test_partial_covered_miss_does_not_promote_probation(self):
        """Partial hits that fail to suppress a write must not promote entries."""
        beliefs = PoolExistenceBeliefs(max_entries=16)
        beliefs.add(["p0", "p1", "p2"])
        self.assertEqual(beliefs.protected_size, 0)

        self.assertFalse(beliefs.covered(["p0", "p1", "p2", "missing"]))
        self.assertEqual(beliefs.protected_size, 0)

        # Adding the missing page as in-flight makes the node covered and promotes
        # the believed pages.
        beliefs.track_inflight(["missing"])
        self.assertTrue(beliefs.covered(["p0", "p1", "p2", "missing"]))
        self.assertEqual(beliefs.protected_size, 3)

        beliefs.untrack_inflight(["missing"])
        self.assertFalse(beliefs.covered(["p0", "p1", "p2", "missing"]))

    def test_invalidation_removes_from_both_segments_and_clears_ghost(self):
        """invalidate_beyond must drop keys from protected, probation, and ghost."""
        beliefs = PoolExistenceBeliefs(max_entries=8)
        chain = [f"c_{i}" for i in range(6)]
        beliefs.add(chain[:4])
        self.assertTrue(beliefs.covered(chain[:4]))  # promotes c_0..c_3
        beliefs.add(chain[4:])  # c_4..c_5 in probation

        beliefs.invalidate_beyond(chain, keep_pages=2)
        self.assertTrue(beliefs.contains_all(chain[:2]))
        for key in chain[2:]:
            self.assertFalse(beliefs.contains(key))

        # Evict a probationary key to ghost, then invalidate it; re-add must not
        # see a stale ghost hit.
        beliefs.clear()
        evicted_chain = [f"e_{i}" for i in range(12)]
        beliefs.add(evicted_chain)
        beliefs.invalidate_beyond(evicted_chain, keep_pages=0)
        ghost_hits_before = beliefs.ghost_hits
        beliefs.add([evicted_chain[0]])
        self.assertEqual(beliefs.ghost_hits, ghost_hits_before)

    def test_heal_policies_and_clear_semantics(self):
        cache = StorageExistenceCache(max_entries=16)
        pool = cache.pool("kv")
        chain = [f"h_{i}" for i in range(6)]

        ChainPagesPolicy().heal_from_query(pool, chain, chain, 4, evidence=True)
        self.assertTrue(pool.contains_all(chain[:4]))
        self.assertFalse(pool.contains(chain[4]))

        TrailingWindowPolicy().heal_from_query(
            pool, chain, chain[-2:], 2, evidence=True
        )
        self.assertTrue(pool.contains_all(chain[:2]))
        self.assertFalse(pool.contains(chain[2]))

        pool.track_inflight(["h_5"])
        cache.clear_inflight()
        self.assertFalse(pool.covered(["h_5"]))

        cache.clear()
        self.assertEqual(len(pool._entries), 0)
        self.assertEqual(pool.probation_size, 0)
        self.assertEqual(pool.protected_size, 0)

    def test_tp_lockstep_determinism(self):
        """Two independent instances fed the same lockstep trace stay identical."""
        rank0 = PoolExistenceBeliefs(max_entries=16)
        rank1 = PoolExistenceBeliefs(max_entries=16)

        for rank in (rank0, rank1):
            rank.add([f"h_{i}" for i in range(8)])
            rank.covered([f"h_{i}" for i in range(4)])
            rank.add([f"s_{i}" for i in range(24)])
            rank.add(["h_5", "s_0", "s_1"])
            rank.invalidate_beyond(["h_0", "h_1", "h_2"], keep_pages=1)

        self.assertEqual(list(rank0._entries), list(rank1._entries))
        self.assertEqual(rank0.probation_size, rank1.probation_size)
        self.assertEqual(rank0.protected_size, rank1.protected_size)
        self.assertEqual(rank0.ghost_hits, rank1.ghost_hits)
        self.assertEqual(rank0.promotions, rank1.promotions)

    def test_verified_readd_refreshes_protected_clock(self):
        """Re-adding an already-protected entry (e.g. via heal_from_query) must
        refresh its aging clock alongside its LRU position."""
        beliefs = PoolExistenceBeliefs(max_entries=4)
        beliefs.add(["a", "b"])
        self.assertTrue(beliefs.covered(["a", "b"]))
        self.assertEqual(beliefs.protected_size, 2)

        # Interleave verified re-adds of ["a", "b"] with > 4 * max_entries
        # distinct new admissions; ongoing verification must prevent aging out
        # at every step (especially at step 16 where age reaches 4 * C).
        for i in range(20):
            beliefs.add(["a", "b"])
            beliefs.add([f"new_{i}"])
            self.assertEqual(beliefs.protected_size, 2)
            self.assertIn("a", beliefs._protected)
            self.assertIn("b", beliefs._protected)

        self.assertTrue(beliefs.covered(["a", "b"]))

    def test_edge_capacities(self):
        zero = PoolExistenceBeliefs(max_entries=0)
        zero.add(["a", "b"])
        self.assertFalse(zero.contains("a"))
        self.assertEqual(len(zero._entries), 0)

        one = PoolExistenceBeliefs(max_entries=1)
        one.add(["a"])
        self.assertTrue(one.contains("a"))
        one.add(["b"])
        self.assertFalse(one.contains("a"))
        self.assertTrue(one.contains("b"))
        self.assertEqual(len(one._entries), 1)


if __name__ == "__main__":
    unittest.main()

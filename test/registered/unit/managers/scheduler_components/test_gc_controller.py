import gc
import sys
import unittest

from sglang.srt.managers.scheduler_components.gc_controller import (
    NO_AUTOMATIC_FULL_GC,
    GCController,
)
from sglang.srt.utils.gc_utils import freeze_gc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")


def _grow(keep):
    # Cyclic garbage, plus survivors that grow the heap.
    for i in range(20_000):
        cycle = [i]
        cycle.append([cycle])
        if i % 4 == 0:
            keep.append([i])


def _serve(window):
    # Requests outlive young collections and then finish: the heap stays the same
    # size while survivors keep moving to the old generation.
    for i in range(100):
        request = {"tokens": [[j] for j in range(200)]}
        request["self"] = request
        window.append(request)
    if len(window) > 1000:
        del window[:500]


@unittest.skipIf(
    (3, 14) <= sys.version_info < (3, 14, 5), "incremental GC has no third threshold"
)
class TestFullGCVote(CustomTestCase):
    """With the vote on, full collections run only when a rank votes, and a rank
    votes about as often as the interpreter would start one on its own."""

    def setUp(self):
        self.addCleanup(gc.set_threshold, *gc.get_threshold())
        self.addCleanup(gc.unfreeze)
        self.heap = [[i] for i in range(300_000)]
        self.full_collections = 0

        def count_full_collections(phase, info):
            if phase == "start" and info["generation"] == 2:
                self.full_collections += 1

        gc.callbacks.append(count_full_collections)
        self.addCleanup(gc.callbacks.remove, count_full_collections)

    def _interpreter_full_collections(self, *, work, frozen):
        self._reset_heap(frozen=frozen)
        state = []
        for _ in range(150):
            work(state)
        return self.full_collections

    def _voted_full_collections(self, *, work, frozen):
        thresholds = gc.get_threshold()
        # Created before the heap is frozen, as the scheduler creates it at init.
        controller = GCController(freeze_on_idle_secs=0.0, sync_full_gc=True)
        self.addCleanup(gc.callbacks.remove, controller._full_gc_rule.track)
        self._reset_heap(frozen=frozen)
        callbacks = controller.full_gc_vote_callbacks()
        state, votes = [], 0
        for _ in range(150):
            work(state)
            if callbacks["get_full_gc_vote"]():
                votes += 1
                callbacks["on_full_gc_vote"]()
        gc.set_threshold(*thresholds)
        return votes, self.full_collections

    def _reset_heap(self, *, frozen):
        gc.unfreeze()
        gc.collect()
        if frozen:
            freeze_gc("test")
        self.full_collections = 0

    def test_votes_follow_the_interpreters_own_full_collections(self):
        for work in (_grow, _serve):
            for frozen in (False, True):
                with self.subTest(work=work.__name__, frozen=frozen):
                    self._check_votes(work=work, frozen=frozen)

    def _check_votes(self, *, work, frozen):
        expected = self._interpreter_full_collections(work=work, frozen=frozen)
        votes, full_collections = self._voted_full_collections(work=work, frozen=frozen)
        self.assertEqual(full_collections, votes)
        self.assertGreater(votes, 0)
        self.assertLessEqual(abs(votes - expected), max(1, expected // 4))

    def test_a_third_threshold_applied_again_is_held_off(self):
        controller = GCController(freeze_on_idle_secs=0.0, sync_full_gc=True)
        self.addCleanup(gc.callbacks.remove, controller._full_gc_rule.track)
        vote = controller.full_gc_vote_callbacks()["get_full_gc_vote"]
        vote()
        self.assertEqual(gc.get_threshold()[2], NO_AUTOMATIC_FULL_GC)
        # As /freeze_gc applies a three-value --gc-threshold.
        gc.set_threshold(*gc.get_threshold()[:2], 10)
        vote()
        self.assertEqual(gc.get_threshold()[2], NO_AUTOMATIC_FULL_GC)

    def test_off_without_attention_dp_gathers(self):
        self.assertEqual(
            GCController(freeze_on_idle_secs=0.0).full_gc_vote_callbacks(), {}
        )


if __name__ == "__main__":
    unittest.main()

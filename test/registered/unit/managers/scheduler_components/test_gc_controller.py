import gc
import sys
import unittest

from sglang.srt.managers.scheduler_components.gc_controller import GCController
from sglang.srt.utils.gc_utils import freeze_gc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=18, suite="base-a-test-cpu")


def _serve(window):
    # Requests outlive young collections and then finish: the heap stays the same
    # size while survivors keep moving to the old generation.
    for _ in range(100):
        request = {"tokens": [[j] for j in range(200)]}
        request["self"] = request
        window.append(request)
    if len(window) > 1000:
        del window[:500]


@unittest.skipIf(
    (3, 14) <= sys.version_info < (3, 14, 5), "incremental GC has no third threshold"
)
class TestFullGCVote(CustomTestCase):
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

    def _run(self, *, frozen, controller=None):
        gc.unfreeze()
        gc.collect()
        if frozen:
            freeze_gc("test")
        self.full_collections = 0
        callbacks = controller.full_gc_vote_callbacks() if controller else {}
        window, votes = [], 0
        for _ in range(150):
            _serve(window)
            if callbacks and callbacks["get_full_gc_vote"]():
                votes += 1
                callbacks["on_full_gc_vote"]()
        return votes

    def test_votes_follow_the_interpreters_own_full_collections(self):
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                self._run(frozen=frozen)
                expected = self.full_collections

                # Created before the heap is frozen, as the scheduler creates it.
                thresholds = gc.get_threshold()
                controller = GCController(freeze_on_idle_secs=0.0, sync_full_gc=True)
                votes = self._run(frozen=frozen, controller=controller)
                gc.callbacks.remove(controller._full_gc_rule.track)
                gc.set_threshold(*thresholds)

                self.assertEqual(self.full_collections, votes)
                self.assertGreater(votes, 0)
                self.assertLessEqual(abs(votes - expected), max(1, expected // 4))


if __name__ == "__main__":
    unittest.main()

import unittest
from array import array
from unittest.mock import patch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.bounded_lpm import BOUNDED_LPM_WINDOW_SIZE
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

W = BOUNDED_LPM_WINDOW_SIZE


def make_requests(n):
    return [
        Req(str(i), "", array("q", [i + 100, 9]), SamplingParams()) for i in range(n)
    ]


class TestBoundedLPMV2(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)
        self.p = SchedulePlanner(
            "lpm", RadixCache.create_simulated(), False, False, False
        )
        self.p._bounded._should_start_batch = lambda waiting: True
        patch.object(self.p, "_compute_prefix_matches", return_value=set()).start()
        self.addCleanup(patch.stopall)

    def ordered(self, q):
        return self.p.calc_priority(q)

    def pass_with_skips(self, q, skipped):
        admitted = []
        for req in self.p.admission_candidates(q):
            self.assertTrue(self.p.allows_admission(req))
            if req in skipped:
                self.p.mark_admission_skipped(req)
                continue
            admitted.append(req)
        self.p.retire_waiting_members(admitted)
        return admitted

    def test_no_skip_admits_only_the_current_batch(self):
        q = self.ordered(make_requests(200))
        self.assertEqual(self.pass_with_skips(q, set()), q[:W])

    def test_a_skip_opens_one_fallback_batch_that_retraction_cannot_refill(self):
        q = self.ordered(make_requests(200))
        blocked = q[0]
        self.assertEqual(self.pass_with_skips(q, {blocked}), q[1 : 2 * W])
        retracted = q[W]
        remaining = self.ordered([blocked] + q[2 * W :] + [retracted])
        self.assertEqual(self.pass_with_skips(remaining, {blocked}), [])
        self.assertFalse(self.p.allows_admission(retracted))

    def test_a_break_before_the_batch_ends_opens_no_fallback(self):
        q = self.ordered(make_requests(200))
        candidates = self.p.admission_candidates(q)
        self.p.mark_admission_skipped(next(candidates))
        next(candidates)  # this candidate does not fit; admission stops here
        candidates.close()
        self.assertFalse(self.p.allows_admission(q[W]))

    def test_ready_member_precedes_next_batch_and_resets_skip_state(self):
        q = self.ordered(make_requests(130))
        candidates = self.p.admission_candidates(q)
        for _ in range(W):
            self.p.mark_admission_skipped(next(candidates))
        self.assertIs(next(candidates), q[W])
        candidates.close()
        q = self.ordered(q)
        self.assertEqual(self.pass_with_skips(q, set()), q[:W])
        self.assertFalse(self.p.allows_admission(q[W]))

    def test_fallback_survivors_become_the_batch_without_retracted_members(self):
        q = self.ordered(make_requests(200))
        candidates = self.p.admission_candidates(q)
        for _ in range(W):
            self.p.mark_admission_skipped(next(candidates))
        next(candidates)
        candidates.close()
        self.p.retire_waiting_members(q[W:100])
        self.p.retire_waiting_members(q[:W])
        remaining = self.ordered(q[100:] + q[W:100])
        self.assertEqual(
            [r for r in remaining if self.p.allows_admission(r)], q[100 : 2 * W]
        )

    def test_a_cancelled_fallback_batch_is_not_replenished(self):
        q = self.ordered(make_requests(200))
        candidates = self.p.admission_candidates(q)
        for _ in range(W):
            self.p.mark_admission_skipped(next(candidates))
        next(candidates)
        candidates.close()
        self.p.retire_waiting_members(q[W : 2 * W])
        remaining = self.ordered(q[:W] + q[2 * W :])
        self.assertEqual(self.pass_with_skips(remaining, set(q[:W])), [])

    def test_fallback_selection_stops_scanning_after_window_size(self):
        q = self.ordered(make_requests(500))
        consumed = 0

        def tracked_waiting():
            nonlocal consumed
            for req in q:
                consumed += 1
                yield req

        candidates = self.p.admission_candidates(tracked_waiting())
        for _ in range(W):
            self.p.mark_admission_skipped(next(candidates))
        first_fallback = next(candidates)
        candidates.close()

        self.assertIs(first_fallback, q[W])
        self.assertEqual(self.p._bounded._next_members, q[W : 2 * W])
        self.assertEqual(consumed, 2 * W)


if __name__ == "__main__":
    unittest.main()

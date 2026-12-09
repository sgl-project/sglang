import unittest
from unittest.mock import patch

from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.scheduler_components.schedule_planner import SchedulePlanner
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def planner(name="lpm", disabled=False, enabled=True):
    cache = RadixCache.create_simulated()
    cache.disable = disabled
    p = SchedulePlanner(name, cache, False, False, False, bounded_lpm_enabled=enabled)
    if p._bounded is not None:
        p._bounded._should_start_batch = lambda waiting: True
    return p


def requests(n):
    return [FakeReq(rid=str(i), num_matched_prefix_tokens=i % 3) for i in range(n)]


class TestBoundedLPM(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)
        patcher = patch(
            "sglang.srt.managers.scheduler_components.schedule_planner.touch_waiting_prefix"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_threshold_and_stable_sort(self):
        for n in (0, 1, 63, 64, 65, 127, 128, 129, 512):
            with self.subTest(n=n):
                p, q = planner(), requests(n)
                with patch.object(
                    p, "_compute_prefix_matches", return_value=set()
                ) as match:
                    result = p.calc_priority(q)
                k = 64 if n > 128 else n
                self.assertEqual(
                    result,
                    sorted(q[:k], key=lambda r: -r.num_matched_prefix_tokens) + q[k:],
                )
                self.assertEqual(p.bounded_lpm_active, n > 128)
                self.assertEqual(p.waiting_queue_prefix_matched(result), n <= 128)
                self.assertTrue(all(p.allows_admission(r) for r in result[:k]))
                self.assertTrue(all(not p.allows_admission(r) for r in result[k:]))
                self.assertEqual(len(match.call_args.args[0]), k)

    def test_drain_below_threshold_then_restore_short_lpm(self):
        p, q = planner(), requests(150)
        with patch.object(p, "_compute_prefix_matches", return_value=set()) as match:
            p.calc_priority(q)
            p.retire_waiting_members(q[:30])
            p.calc_priority(q[30:])  # 120 requests, 34 committed members
            self.assertEqual(
                set(map(id, match.call_args.args[0])), set(map(id, q[30:64]))
            )
            self.assertFalse(p.allows_admission(q[64]))
            p.retire_waiting_members(q[30:64])
            p.calc_priority(q[64:])
            self.assertFalse(p.bounded_lpm_active)
            self.assertEqual(len(match.call_args.args[0]), 86)
            self.assertTrue(p.waiting_queue_prefix_matched(q[64:]))

    def test_short_long_short_long_transitions(self):
        p, q = planner(), requests(200)
        with patch.object(p, "_compute_prefix_matches", return_value=set()):
            p.calc_priority(q[:128])
            self.assertFalse(p.bounded_lpm_active)
            p.calc_priority(q[:129])
            self.assertTrue(p.bounded_lpm_active)
            p.calc_priority([])
            self.assertFalse(p.bounded_lpm_active)
            p.calc_priority(q)
            self.assertTrue(p.bounded_lpm_active)
            self.assertEqual(len(p._bounded.members), 64)

    def test_member_rematches_and_newcomer_does_not_replace_it(self):
        p, q = planner(), requests(150)
        with patch.object(p, "_compute_prefix_matches", return_value=set()):
            p.calc_priority(q)
            q[0].num_matched_prefix_tokens = 100
            result = p.calc_priority(q[:2] + q[64:])
            self.assertIs(result[0], q[0])
            self.assertEqual(len(p._bounded.members), 2)
            self.assertFalse(p.allows_admission(q[64]))

    def test_departure_before_retraction_without_priority_call(self):
        for operation in ("move", "bulk_move"):
            with self.subTest(operation=operation):
                p, q = planner(), requests(150)
                waiting = IndexedReqList(
                    ListKind.WAITING, on_leave=p.retire_waiting_members
                )
                running = IndexedReqList(ListKind.DECODING)
                move(q, waiting)
                with patch.object(p, "_compute_prefix_matches", return_value=set()):
                    waiting.reorder(p.calc_priority(waiting))
                    a = waiting[0]
                    if operation == "move":
                        move([a], running)
                    else:
                        move(list(waiting), running)
                    move([a], waiting)
                    self.assertFalse(p.allows_admission(a))

    def test_matching_failure_propagates(self):
        p = planner()
        with patch.object(
            p, "_compute_prefix_matches", side_effect=RuntimeError("expected")
        ):
            with self.assertRaisesRegex(RuntimeError, "expected"):
                p.calc_priority(requests(129))


if __name__ == "__main__":
    unittest.main()

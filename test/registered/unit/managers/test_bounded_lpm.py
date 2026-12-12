import unittest
from unittest.mock import patch

from sglang.srt.managers.schedule_policies.bounded_lpm import BOUNDED_LPM_WINDOW_SIZE
from sglang.srt.managers.schedule_policies.planner import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    SchedulePlanner,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def planner(name="lpm", disabled=False, enabled=True):
    cache = RadixCache.create_simulated()
    cache.disable = disabled
    p = SchedulePlanner(name, cache, False, False, False, bounded_lpm_enabled=enabled)
    if p._bounded is not None:
        p._bounded._should_start_batch = lambda waiting: True
    return p


def requests(n):
    return [FakeReq(rid=str(i), num_matched_prefix_tokens=i % 3) for i in range(n)]


def allowed(p, queue):
    return [r for r in queue if p.allows_admission(r)]


class TestBoundedLPM(CustomTestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)
        patcher = patch(
            "sglang.srt.managers.schedule_policies.planner.touch_waiting_prefix"
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_long_queue_admits_only_from_a_batch_at_its_head(self):
        for n in (
            WAITING_QUEUE_PREFIX_MATCH_MAX,
            WAITING_QUEUE_PREFIX_MATCH_MAX + 1,
            512,
        ):
            with self.subTest(n=n):
                p, q = planner(), requests(n)
                with patch.object(p, "_compute_prefix_matches", return_value=set()):
                    result = p.calc_priority(q)
                self.assertCountEqual(map(id, result), map(id, q))
                batch = allowed(p, result)
                lpm_order = sorted(batch, key=lambda r: -r.num_matched_prefix_tokens)
                self.assertEqual(batch, lpm_order)
                if n <= WAITING_QUEUE_PREFIX_MATCH_MAX:
                    self.assertFalse(p.bounded_lpm_active)
                    self.assertEqual(batch, result)
                else:
                    self.assertTrue(p.bounded_lpm_active)
                    self.assertTrue(batch)
                    self.assertLessEqual(len(batch), BOUNDED_LPM_WINDOW_SIZE)
                    self.assertEqual(batch, result[: len(batch)])

    def test_committed_batch_finishes_after_the_queue_shrinks(self):
        p, q = planner(), requests(150)
        with patch.object(p, "_compute_prefix_matches", return_value=set()):
            batch = allowed(p, p.calc_priority(q))
            p.retire_waiting_members(batch[:30])
            q = [r for r in q if r not in batch[:30]]
            self.assertLessEqual(len(q), WAITING_QUEUE_PREFIX_MATCH_MAX)
            result = p.calc_priority(q)
            self.assertTrue(p.bounded_lpm_active)
            self.assertCountEqual(map(id, allowed(p, result)), map(id, batch[30:]))
            p.retire_waiting_members(batch[30:])
            q = [r for r in q if r not in batch]
            result = p.calc_priority(q)
            self.assertFalse(p.bounded_lpm_active)
            self.assertEqual(allowed(p, result), result)

    def test_batch_is_reranked_and_outside_requests_wait_for_it(self):
        p, q = planner(), requests(150)
        with patch.object(p, "_compute_prefix_matches", return_value=set()):
            first = p.calc_priority(q)
            batch = allowed(p, first)
            self.assertGreater(len(batch), 1)
            last = batch[-1]
            self.assertNotEqual(last.num_matched_prefix_tokens, 100)
            last.num_matched_prefix_tokens = 100
            outside = [r for r in q if r not in batch]
            result = p.calc_priority(batch + outside)
            self.assertIs(result[0], last)
            self.assertFalse(p.allows_admission(outside[0]))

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


if __name__ == "__main__":
    unittest.main()

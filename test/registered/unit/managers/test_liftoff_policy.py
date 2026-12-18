import argparse
import unittest
from array import array
from unittest.mock import Mock, patch

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.schedule_policies.rankers.liftoff import LiftoffPass
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def make_req(rid, work, *, arrived=99.0, step=9, token=1):
    req = Req(rid, "", array("q", [token] * work), SamplingParams())
    req.time_stats.wait_queue_entry_time = arrived
    req.prefill_queue_arrival_step = step
    return req


def planner(**kwargs):
    return SchedulePlanner(
        policy="liftoff",
        tree_cache=RadixCache.create_simulated(),
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        **kwargs,
    )


class TestLiftoffPolicy(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.current = LiftoffPass(
            step=10, token_budget=4, request_limit=8, page_size=1
        )
        self.planner = planner()

    def rank(self, *requests):
        with patch(
            "sglang.srt.managers.schedule_policies.rankers.liftoff.time"
        ) as clock:
            clock.perf_counter.return_value = 100.0
            return self.planner.calc_priority(requests, liftoff_pass=self.current)

    def test_spf_packs_equal_work_in_arrival_order(self):
        a, b, c = make_req("a", 3), make_req("b", 2), make_req("c", 2, arrived=98)
        self.assertEqual(self.rank(a, b, c), [c, b, a])
        self.assertEqual(self.current.selected, 2)

    def test_fcfs_preserves_group_members(self):
        self.planner = planner(liftoff_group_order="fcfs")
        a, b, c = make_req("a", 3), make_req("b", 1), make_req("c", 3)
        self.assertEqual(self.rank(a, b, c), [a, b, c])
        self.assertEqual(self.current.selected, 2)

    def test_wait_can_select_an_oversized_singleton(self):
        old, a, b = make_req("old", 10, arrived=1), make_req("a", 2), make_req("b", 2)
        self.assertEqual(self.rank(a, old, b), [old, a, b])
        self.assertEqual(self.current.selected, 1)
        self.assertTrue(self.current.can_chunk(0))

    def test_throughput_changes_service_cost(self):
        old = make_req("old", 12, arrived=97)
        new = make_req("new", 1)
        for tps, first in ((1, new), (100, old)):
            self.planner = planner(liftoff_profiled_prefill_tps=tps)
            self.assertIs(self.rank(old, new)[0], first)

    def test_either_wait_threshold_promotes(self):
        self.planner = planner(
            prefill_hard_max_wait_seconds=5,
            prefill_hard_max_wait_steps=5,
            liftoff_profiled_prefill_tps=1,
        )
        for old in (make_req("step", 12, step=5), make_req("time", 12, arrived=95)):
            self.assertIs(self.rank(make_req("short", 1), old)[0], old)

    def test_oldest_leads_shared_prefix_even_when_initially_second(self):
        self.planner = planner(prefill_hard_max_wait_seconds=5)
        newer = make_req("new", 64)
        old = make_req("old", 64, arrived=90)
        for continuation in (None, "running"):
            self.current.continuation_rid = continuation
            order = self.rank(newer, old)
            self.assertEqual(order, [old, newer])
            self.assertEqual(self.current.eligible, 1)
            self.assertEqual(self.current.selected, int(continuation is None))
            self.assertEqual(list(self.current.candidates(order, [])), [old])

    def test_job_count_caps_group(self):
        self.current.request_limit = 1
        self.rank(make_req("a", 1), make_req("b", 1))
        self.assertEqual(self.current.selected, 1)

    def test_pages_are_charged_separately(self):
        self.current.page_size = 4
        self.rank(make_req("a", 1), make_req("b", 1))
        self.assertEqual(self.current.selected, 1)

    def test_reduced_budget_allows_progress(self):
        self.current.token_budget = 2
        self.rank(make_req("a", 3))
        self.assertTrue(self.current.can_chunk(0))

    def test_continuation_only_allows_whole_requests(self):
        self.current.continuation_rid = "active"
        self.rank(make_req("a", 3))
        self.assertEqual(self.current.selected, 0)
        self.assertFalse(self.current.can_chunk(1))
        self.assertIsNone(
            self.planner.chunked_req_limit(
                make_req("active", 8), [], 4, 1, processed_tokens=0
            )
        )

    def test_backfill_starts_after_selected_members(self):
        a, b, c = make_req("a", 2), make_req("b", 2), make_req("c", 5)
        order = self.rank(a, b, c)
        admitted = []
        candidates = self.current.candidates(order, admitted)
        admitted.append(next(candidates))
        self.assertFalse(self.current.can_chunk(1))
        admitted.append(next(candidates))
        self.assertTrue(self.current.can_chunk(2))
        self.assertIs(next(candidates), c)

    def test_skipped_group_member_stops_backfill(self):
        a, b = make_req("a", 1), make_req("b", 5)
        self.assertEqual(list(self.current.candidates(self.rank(a, b), [])), [a])

    def test_next_pass_rebuilds_groups(self):
        self.rank(make_req("a", 2), make_req("b", 2))
        self.assertEqual(self.current.selected, 2)
        self.rank(make_req("new", 6))
        self.assertEqual(self.current.selected, 1)

    def test_staged_prefix_reduces_work(self):
        a, b = make_req("a", 3), make_req("b", 10)
        with patch.object(
            self.planner.tree_cache,
            "staged_storage_prefix_end",
            side_effect=lambda handle: 9 if handle is b.cache_request_handle else 0,
        ):
            self.assertEqual(self.rank(a, b), [b, a])

    def test_tp_peer_uses_leader_order_with_local_objects(self):
        a, b = make_req("a", 2), make_req("b", 1)
        group = Mock(world_size=2, rank_in_group=1)
        group.broadcast_object.return_value = (("a", "b"), 1, 2, None)
        group.all_gather_object.return_value = [True, True]
        self.current.group = group
        self.assertEqual(self.rank(b, a), [a, b])
        self.assertEqual(self.current.selected, 1)

    def test_tp_queue_and_continuation_must_match(self):
        group = Mock(world_size=2, rank_in_group=1)
        self.current.group = group
        group.all_gather_object.side_effect = lambda valid: [True, valid]
        for rid, continuation in (("missing", None), ("a", "wrong")):
            group.broadcast_object.return_value = ((rid,), 1, 1, continuation)
            with self.assertRaisesRegex(RuntimeError, "queue or continuation"):
                self.rank(make_req("a", 1))

    def test_tp_empty_and_nonempty_admissions_disagree(self):
        self.current.group = Mock(world_size=2)
        self.current.group.all_gather_object.return_value = [(), (("a", 0, 3),)]
        with self.assertRaisesRegex(RuntimeError, "admission mismatch"):
            self.current.validate_admission([])

    def test_tp_leader_reports_ranking_errors_to_peers(self):
        group = Mock(world_size=2, rank_in_group=0)
        group.broadcast_object.side_effect = lambda plan, src: plan
        self.current.group = group
        with patch.object(
            self.planner.ranker, "_order", side_effect=ValueError("failure")
        ):
            with self.assertRaisesRegex(RuntimeError, "ranking failed"):
                self.rank(make_req("a", 1))
        group.broadcast_object.assert_called_once()

    def test_cli_round_trip(self):
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = ServerArgs.from_cli_args(
            parser.parse_args(
                "--model dummy --schedule-policy liftoff --liftoff-group-order fcfs "
                "--liftoff-profiled-prefill-tps 50000 --prefill-hard-max-wait-steps 100 "
                "--prefill-hard-max-wait-seconds 6".split()
            )
        )
        self.assertEqual(args.schedule_policy, "liftoff")
        self.assertEqual(args.liftoff_group_order, "fcfs")
        self.assertEqual(args.liftoff_profiled_prefill_tps, 50000.0)
        self.assertEqual(args.prefill_hard_max_wait_steps, 100)
        self.assertEqual(args.prefill_hard_max_wait_seconds, 6.0)

    def test_invalid_parameters(self):
        for key, val in (
            ("liftoff_profiled_prefill_tps", 0),
            ("liftoff_profiled_prefill_tps", float("nan")),
            ("liftoff_group_order", "invalid"),
            ("prefill_hard_max_wait_steps", 0),
            ("prefill_hard_max_wait_seconds", float("inf")),
        ):
            with (
                self.subTest(key=key, value=val),
                self.assertRaisesRegex(ValueError, key),
            ):
                planner(**{key: val})

    def test_disabled_cache_error(self):
        tree = RadixCache.create_simulated()
        tree.disable = True
        with self.assertRaisesRegex(ValueError, "requires prefix caching"):
            SchedulePlanner("liftoff", tree, False, False, False)


if __name__ == "__main__":
    unittest.main()

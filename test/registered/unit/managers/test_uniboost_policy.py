import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_policies import planner as planner_module
from sglang.srt.managers.schedule_policies import uniboost_gamma_ada
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.managers.schedule_policies.rankers.uniboost import (
    UNIBOOST_MATCH_WINDOW_SIZE,
)
from sglang.srt.managers.schedule_policies.uniboost_gamma_ada import (
    GAMMA_ADA_MAX,
    GAMMA_ADA_MIN,
    GAMMA_ADA_REFIT_EVERY,
    GammaAdaController,
)
from sglang.srt.multimodal.cache.prefix_identity import EMPTY_MEDIA_PREFIX
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class FakeTimeStats:
    def __init__(self, arrival):
        self.scheduler_recv_time = arrival
        self.wait_queue_entry_time = arrival


_first_tokens = itertools.count(1)


class FakeReq:
    def __init__(
        self,
        rid,
        prompt_len,
        arrival=100.0,
        cached=0,
        arrival_tokens=0,
        shared_prefix=False,
    ):
        self.rid = rid
        # Prompts differ from their first token unless they share a prefix.
        first = 0 if shared_prefix else next(_first_tokens)
        self.origin_input_ids = [first] + list(range(1, prompt_len))
        self.output_ids = []
        self.num_matched_prefix_tokens = cached
        self.prefix_len = cached
        self.time_stats = FakeTimeStats(arrival)
        self.arrival_processed_tokens = arrival_tokens
        self.cache_request_handle = None
        self.last_node = None
        self.uniboost_first_seen_step = None
        self.external_hit_end = None
        self.ranking_match_resume = None
        self.finished_reason = None
        self.extra_key = None
        self.cache_salt = None
        self.media_prefix_identity = EMPTY_MEDIA_PREFIX
        self._user_cache_salt = None
        self.priority = 0


class FakeTreeCache:
    def __init__(self, disable=True):
        self.disable = disable

    def supports_fast_match_prefix(self):
        return False

    def probes_external_store(self):
        return False

    def supports_prefix_sharing(self):
        return False

    def staged_storage_prefix_end(self, handle):
        return 0


def make_planner(policy_name="uniboost", tree_cache=None, **kwargs):
    return SchedulePlanner(
        policy_name,
        tree_cache if tree_cache is not None else FakeTreeCache(),
        enable_hierarchical_cache=False,
        enable_priority_scheduling=False,
        schedule_low_priority_values_first=False,
        **kwargs,
    )


def sorted_rids(planner, queue):
    return [r.rid for r in planner.calc_priority(queue)]


def finish(ctl, latencies, now=1000.0):
    """Record one finished request per wall-clock latency."""
    for latency in latencies:
        req = FakeReq("r", 1, arrival=now - latency)
        req.finished_reason = FINISH_LENGTH(length=1)
        with patch.object(uniboost_gamma_ada.time, "perf_counter", return_value=now):
            ctl.record_finish(req)


class UniboostTestBase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


class TestGammaAdaController(CustomTestCase):
    def test_gamma_moves_with_the_tail_within_its_bounds(self):
        heavy = GammaAdaController(100.0, step_clock=None)
        # 6 of 256 latencies (2%) sit between p95 and p99.
        finish(heavy, [1.0] * 250 + [50.0] * 6)
        self.assertLess(heavy.gamma, 100.0)
        flat = GammaAdaController(10.0, step_clock=None)
        finish(flat, [1.0] * GAMMA_ADA_REFIT_EVERY)
        self.assertGreater(flat.gamma, 10.0)
        for _ in range(16):
            finish(heavy, [1.0] * 250 + [1e6] * 6)
            finish(flat, [1.0] * GAMMA_ADA_REFIT_EVERY)
        clamped = [GammaAdaController(g, step_clock=None) for g in (1e-9, 1e9)]
        for ctl in [heavy, flat] + clamped:
            self.assertLessEqual(GAMMA_ADA_MIN, ctl.gamma)
            self.assertLessEqual(ctl.gamma, GAMMA_ADA_MAX)

    def test_step_clock_keeps_the_first_seen_step(self):
        # Every rank stamps the same step, and a retracted request keeps it.
        step = [10]
        ctl = GammaAdaController(10.0, step_clock=lambda: step[0])
        req = FakeReq("r", 1)
        ctl.stamp_first_seen([req])
        step[0] += 3
        ctl.stamp_first_seen([req])
        self.assertEqual(req.uniboost_first_seen_step, 10)


class TestUniboostOrdering(UniboostTestBase):
    def test_less_uncached_work_goes_first_within_a_bounded_boost(self):
        cases = {
            "short job jumps ahead at the same arrival": (
                [FakeReq("long", 20000), FakeReq("short", 100)],
                ["short", "long"],
            ),
            "equal work keeps arrival order": (
                [FakeReq("second", 5000, arrival=100.5), FakeReq("first", 5000)],
                ["first", "second"],
            ),
            "a cached prefix is not work": (
                [FakeReq("cold", 20000), FakeReq("hot", 20000, cached=19900)],
                ["hot", "cold"],
            ),
            "the boost is bounded, so an old request is not starved": (
                [FakeReq("new_short", 100), FakeReq("old_long", 20000, arrival=-900.0)],
                ["old_long", "new_short"],
            ),
        }
        for name, (queue, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(sorted_rids(make_planner(), queue), expected)

    def test_rank_invariant_arrival_ignores_wall_time(self):
        # Two ranks see the same requests with different local wall stamps.
        def queue(wall_offset):
            return [
                FakeReq("b", 300, arrival=wall_offset + 1.0, arrival_tokens=40000),
                FakeReq("a", 3000, arrival=wall_offset + 2.0, arrival_tokens=0),
            ]

        planner = make_planner(uniboost_rank_invariant=True)
        self.assertEqual(sorted_rids(planner, queue(0.0)), ["a", "b"])
        self.assertEqual(sorted_rids(planner, queue(5.0)), ["a", "b"])
        # The wall clock would admit "b" first.
        self.assertEqual(sorted_rids(make_planner(), queue(0.0)), ["b", "a"])


class TestUniboostConfig(UniboostTestBase):
    def test_gamma_ada_clock_follows_rank_invariance(self):
        def clock():
            return 0

        planner = make_planner(
            enable_uniboost_gamma_ada=True, uniboost_step_clock=clock
        )
        self.assertIsNone(planner.uniboost_gamma_ada.step_clock)
        planner = make_planner(
            enable_uniboost_gamma_ada=True,
            uniboost_rank_invariant=True,
            uniboost_step_clock=clock,
        )
        self.assertIs(planner.uniboost_gamma_ada.step_clock, clock)
        self.assertIsNone(make_planner().uniboost_gamma_ada)


class TestUniboostMatching(UniboostTestBase):
    def run_pass(self, planner, queue):
        matched = []

        def fake_match(req, tree_cache, token_ids=None, **kwargs):
            matched.append(req.rid)
            req.last_node = object()
            return SimpleNamespace(last_visited_node_id=None, tree_full_kv_hit_length=0)

        with patch.object(planner_module, "match_kv_cache", side_effect=fake_match):
            queue[:] = planner.calc_priority(queue)
        return matched

    def test_every_request_is_matched_before_ranking_and_the_head_every_pass(self):
        planner = make_planner(tree_cache=FakeTreeCache(disable=False))
        n = UNIBOOST_MATCH_WINDOW_SIZE + 30
        queue = [FakeReq(f"r{i}", 1000, arrival=100.0 + i) for i in range(n)]
        self.assertEqual(set(self.run_pass(planner, queue)), {r.rid for r in queue})
        matched = set(self.run_pass(planner, queue))
        self.assertLessEqual(
            {r.rid for r in queue[:UNIBOOST_MATCH_WINDOW_SIZE]}, matched
        )
        # A retraction clears last_node, so the next pass matches it again.
        queue[-1].last_node = None
        self.assertIn(queue[-1].rid, self.run_pass(planner, queue))

    def test_shared_uncached_prefix_runs_once_led_by_its_best_member(self):
        # "long" and "short" share an uncached prefix: "short" leads it, and
        # "long" waits at the end of the whole queue until the prefix is cached.
        planner = make_planner(tree_cache=FakeTreeCache(disable=False))
        others = [
            FakeReq(f"r{i}", 1000, arrival=101.0 + i)
            for i in range(UNIBOOST_MATCH_WINDOW_SIZE)
        ]
        queue = [
            FakeReq("long", 20000, shared_prefix=True),
            FakeReq("short", 1050, shared_prefix=True),
        ] + others
        self.run_pass(planner, queue)
        self.assertEqual(queue[0].rid, "short")
        self.assertEqual(queue[-1].rid, "long")


class TestUniboostChunkLimit(UniboostTestBase):
    def plan_chunk(self, planner, waiting_queue):
        chunked = FakeReq("chunked", 0)
        chunked.full_untruncated_fill_ids = list(range(30000))
        chunked.prefix_len = 0
        return planner.plan_chunked_req(
            chunked, waiting_queue, 8192, 16, processed_tokens=0
        )

    def test_reserves_budget_for_requests_ranked_ahead(self):
        short = FakeReq("short", 1000)
        floor_tokens, allows = self.plan_chunk(make_planner(), [short])
        self.assertIsNotNone(allows)
        self.assertEqual(floor_tokens, 16)
        with patch.object(planner_module, "prefill_replay_len", return_value=0):
            self.assertTrue(allows(short, 8192 - floor_tokens))
            self.assertFalse(allows(short, 1000))


class TestUniboostWithPriority(UniboostTestBase):
    def make_policy(self, *, low_values_first=False, cache_disabled=True):
        return SchedulePlanner(
            "uniboost",
            FakeTreeCache(disable=cache_disabled),
            enable_hierarchical_cache=False,
            enable_priority_scheduling=True,
            schedule_low_priority_values_first=low_values_first,
        )

    def make_req(self, rid, prompt_len, *, priority, **kwargs):
        req = FakeReq(rid, prompt_len, **kwargs)
        req.priority = priority
        return req

    def run_pass(self, policy, queue):
        matched = []

        def fake_match(req, tree_cache, token_ids=None, **kwargs):
            matched.append(req.rid)
            req.last_node = object()
            return SimpleNamespace(last_visited_node_id=None, tree_full_kv_hit_length=0)

        with patch.object(planner_module, "match_kv_cache", side_effect=fake_match):
            queue[:] = policy.calc_priority(queue)
        return matched

    def test_priority_outranks_boost(self):
        queue = [
            self.make_req("low_short", 100, priority=0),
            self.make_req("high_long", 20000, priority=10),
            self.make_req("high_short", 100, priority=10),
        ]
        self.assertEqual(
            sorted_rids(self.make_policy(), queue),
            ["high_short", "high_long", "low_short"],
        )
        self.assertEqual(
            sorted_rids(self.make_policy(low_values_first=True), queue),
            ["low_short", "high_short", "high_long"],
        )

    def test_deferred_request_stays_ahead_of_lower_priority(self):
        # "high_long" shares an uncached prefix led by "high_short": it waits at
        # the end of its own priority, not behind every low-priority request.
        lows = [
            self.make_req(f"low{i}", 1000, priority=0, arrival=101.0 + i)
            for i in range(UNIBOOST_MATCH_WINDOW_SIZE)
        ]
        queue = [
            self.make_req("high_long", 20000, priority=10, shared_prefix=True),
            self.make_req("high_short", 1050, priority=10, shared_prefix=True),
        ] + lows
        self.run_pass(self.make_policy(cache_disabled=False), queue)
        self.assertEqual(
            [r.rid for r in queue[:3]], ["high_short", "high_long", "low0"]
        )

    def test_shared_prefix_leader_is_highest_priority(self):
        queue = [
            self.make_req("low_short", 1050, priority=0, shared_prefix=True),
            self.make_req("high_long", 20000, priority=10, shared_prefix=True),
            self.make_req("high_other", 20000, priority=10, arrival=101.0),
        ]
        self.run_pass(self.make_policy(cache_disabled=False), queue)
        self.assertEqual(
            [r.rid for r in queue], ["high_long", "high_other", "low_short"]
        )

    def test_chunk_limit_skips_lower_priority_requests(self):
        chunked = self.make_req("chunked", 0, priority=10)
        chunked.full_untruncated_fill_ids = list(range(30000))
        chunked.prefix_len = 0
        low_short = self.make_req("low_short", 1000, priority=0)
        floor_tokens, allows = self.make_policy().plan_chunked_req(
            chunked,
            [low_short],
            8192,
            16,
            processed_tokens=0,
        )
        self.assertIsNotNone(allows)
        with patch.object(planner_module, "prefill_replay_len", return_value=0):
            self.assertFalse(allows(low_short, 8192 - floor_tokens))

    def test_decode_server_does_not_match(self):
        """A PD decode server sorts by priority only; matching would overwrite
        the prefix_len and last_node set at prealloc or retraction."""
        queue = [
            self.make_req("low", 100, priority=0),
            self.make_req("high", 20000, priority=10, arrival=101.0),
        ]
        with get_context().override_server_args(disaggregation_mode="decode"):
            matched = self.run_pass(self.make_policy(cache_disabled=False), queue)
        self.assertEqual(matched, [])
        self.assertEqual([r.rid for r in queue], ["high", "low"])


if __name__ == "__main__":
    unittest.main()

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.schedule_policies.lpm_opportunity import RECHECK_PASSES
from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def req(i, shared=True, size=8192):
    r = FakeReq(rid=str(i), num_matched_prefix_tokens=0)
    r.origin_input_ids = array(
        "q", ([7 + i % 8 if shared else i + 100] * 4096 + [i + 100] * (size - 4096))
    )
    r.output_ids = array("q")
    r.extra_key = None
    r.cache_salt = None
    return r


def make_planner(capacity):
    cache = RadixCache.create_simulated()
    cache.token_to_kv_pool_allocator = SimpleNamespace(size=capacity)
    return SchedulePlanner("lpm", cache, False, False, False)


def calc_priority(planner, queue):
    with (
        patch.object(planner, "_compute_prefix_matches", return_value=set()),
        patch.object(planner, "_touch_waiting_prefixes"),
    ):
        return planner.calc_priority(queue)


def competing_queue():
    # Two requests reuse a 6144-token prefix with more unique tokens between
    # them than a 4096-token pool holds.
    rs = [req(i, False, size=4096) for i in range(129)]
    rs[0].origin_input_ids = array("q", [777] * 6144)
    rs[1].origin_input_ids = array("q", [888] * 32768)
    rs[2].origin_input_ids = array("q", [777] * 6144)
    return rs


class TestOpportunity(unittest.TestCase):
    def setUp(self):
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_batch_opens_only_under_cache_competition(self):
        cases = [
            ("competing reuse", competing_queue, 4096, False, True),
            (
                "distinct prompts",
                lambda: [req(i, False) for i in range(129)],
                32768,
                False,
                False,
            ),
            (
                "reuse that fits the pool",
                lambda: [req(i) for i in range(129)],
                1_000_000,
                False,
                False,
            ),
            ("hierarchical cache fails closed", competing_queue, 4096, True, False),
        ]
        for name, make_queue, capacity, hierarchical, opens in cases:
            with self.subTest(name):
                planner = make_planner(capacity)
                planner._bounded.enable_hierarchical_cache = hierarchical
                queue = make_queue()
                order = calc_priority(planner, queue)
                self.assertEqual(planner.bounded_lpm_active, opens)
                if not opens:
                    # A long LPM queue without a batch ranks as FCFS.
                    self.assertEqual(order, queue)

    def test_tp_ranks_agree_despite_clock_skew(self):
        # Two planners with their own caches model two ranks sharing a queue.
        planners = [make_planner(32768) for _ in range(2)]
        queues = [[req(i, False) for i in range(150)] for _ in planners]
        opened = False
        # Reject once, then present a qualifying queue until the gate rechecks,
        # while the ranks' wall clocks disagree.
        for call in range(RECHECK_PASSES + 1):
            if call == 1:
                queues = [[req(i) for i in range(150)] for _ in planners]
                for queue in queues:
                    for i, request in enumerate(queue):
                        request.num_matched_prefix_tokens = i % 8
            snapshots = []
            for rank, (planner, queue) in enumerate(zip(planners, queues)):
                clock = (0.0 if rank == 0 else 100.0) + call * (
                    0.001 if rank == 0 else 2.0
                )
                with patch("time.monotonic", return_value=clock):
                    ordered = calc_priority(planner, queue)
                snapshots.append(
                    (
                        planner.bounded_lpm_active,
                        [r.rid for r in ordered],
                        [planner.allows_admission(r) for r in ordered],
                    )
                )
            self.assertEqual(snapshots[0], snapshots[1], f"pass {call + 1}")
            opened |= snapshots[0][0]
        self.assertTrue(opened)
        # Departures shrink the batch identically on both ranks.
        admitted = []
        for planner, queue in zip(planners, queues):
            planner.retire_waiting_members(queue[:60])
            ordered = calc_priority(planner, queue[60:])
            admitted.append([r.rid for r in ordered if planner.allows_admission(r)])
        self.assertEqual(admitted[0], admitted[1])


if __name__ == "__main__":
    unittest.main()

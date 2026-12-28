"""Under FCFS, a retracted request re-enters the waiting queue at its original
arrival position, ahead of requests that arrived after it."""

from array import array
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_policies.rankers.cache_agnostic import FcfsRanker
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_req(rid: str, recv_time: float, *, priority: int | None = None) -> Req:
    req = Req(
        rid,
        "",
        array("q", [1, 2, 3]),
        SamplingParams(max_new_tokens=4),
        priority=priority,
    )
    req.time_stats.scheduler_recv_time = recv_time
    req.time_stats.set_wait_queue_entry_time(recv_time)
    return req


def _make_scheduler(
    *,
    schedule_policy: str = "fcfs",
    enable_priority_scheduling: bool = False,
) -> SimpleNamespace:
    """Minimal scheduler surface for the real `_add_request_to_queue` path."""
    return SimpleNamespace(
        _flush_linker_ingress_batch=lambda: None,
        _uses_pp_linker_boundary=lambda: False,
        invariant_checker=SimpleNamespace(expect_output=lambda req: None),
        _set_or_validate_priority=lambda req: True,
        disaggregation_mode=DisaggregationMode.NULL,
        _abort_on_queued_limit=lambda req: False,
        _prefetch_kvcache=lambda req: None,
        uocr_runtime=None,
        waiting_queue=IndexedReqList(ListKind.WAITING),
        processed_tokens_counter=0,
        schedule_policy=schedule_policy,
        enable_priority_scheduling=enable_priority_scheduling,
    )


def _queue_rids(scheduler) -> list[str]:
    return [req.rid for req in scheduler.waiting_queue]


def _enqueue_waiting(scheduler, reqs: list[Req]) -> None:
    for req in reqs:
        Scheduler._add_request_to_queue(scheduler, req)


def _requeue_retracted(scheduler, req: Req) -> None:
    Scheduler._add_request_to_queue(scheduler, req, is_retracted=True)


class TestFcfsRetractionOrder(CustomTestCase):
    def test_retracted_request_reenters_ahead_of_later_arrivals(self):
        scheduler = _make_scheduler()
        early = _make_req("early", 1.0)
        later_a = _make_req("later_a", 2.0)
        later_b = _make_req("later_b", 3.0)
        _enqueue_waiting(scheduler, [later_a, later_b])

        _requeue_retracted(scheduler, early)

        self.assertEqual(_queue_rids(scheduler), ["early", "later_a", "later_b"])
        self.assertEqual(early.time_stats.scheduler_recv_time, 1.0)

    def test_older_waiting_request_stays_ahead_of_newer_retracted(self):
        scheduler = _make_scheduler()
        older = _make_req("older", 1.0)
        newer_retracted = _make_req("newer_retracted", 2.0)
        newest = _make_req("newest", 3.0)
        _enqueue_waiting(scheduler, [older, newest])

        _requeue_retracted(scheduler, newer_retracted)

        self.assertEqual(_queue_rids(scheduler), ["older", "newer_retracted", "newest"])

    def test_multiple_retracted_requests_restore_arrival_order(self):
        scheduler = _make_scheduler()
        first = _make_req("first", 1.0)
        second = _make_req("second", 2.0)
        third = _make_req("third", 3.0)
        waiting = _make_req("waiting", 2.5)
        _enqueue_waiting(scheduler, [waiting])

        # Re-queue out of arrival order; FCFS must restore recv-time order.
        _requeue_retracted(scheduler, third)
        _requeue_retracted(scheduler, first)
        _requeue_retracted(scheduler, second)

        self.assertEqual(
            _queue_rids(scheduler), ["first", "second", "waiting", "third"]
        )

    def test_priority_fcfs_keeps_equal_priority_arrival_order(self):
        scheduler = _make_scheduler(enable_priority_scheduling=True)
        # Default priority scheduling: larger values run first.
        high = _make_req("high", 4.0, priority=10)
        early_low = _make_req("early_low", 1.0, priority=1)
        later_low = _make_req("later_low", 2.0, priority=1)
        _enqueue_waiting(scheduler, [high, later_low])

        original_wait = early_low.time_stats.wait_queue_entry_time
        _requeue_retracted(scheduler, early_low)

        # Current-wait stamp still advances so timeout and queue-duration
        # accounting see the re-entry, while original arrival is unchanged.
        self.assertGreater(early_low.time_stats.wait_queue_entry_time, original_wait)
        self.assertEqual(early_low.time_stats.scheduler_recv_time, 1.0)

        waiting = list(scheduler.waiting_queue)
        FcfsRanker(priority_sign=-1).sort(waiting, set())
        self.assertEqual(
            [req.rid for req in waiting], ["high", "early_low", "later_low"]
        )

    def test_non_fcfs_policy_still_appends_retracted_requests(self):
        scheduler = _make_scheduler(schedule_policy="lof")
        waiting = _make_req("waiting", 2.0)
        retracted = _make_req("retracted", 1.0)
        _enqueue_waiting(scheduler, [waiting])

        _requeue_retracted(scheduler, retracted)

        self.assertEqual(_queue_rids(scheduler), ["waiting", "retracted"])

    def test_fcfs_edge_cases_empty_all_older_all_newer_and_ties(self):
        with self.subTest("empty waiting queue"):
            scheduler = _make_scheduler()
            retracted = _make_req("only", 1.0)
            _requeue_retracted(scheduler, retracted)
            self.assertEqual(_queue_rids(scheduler), ["only"])

        with self.subTest("all waiting requests arrived earlier"):
            scheduler = _make_scheduler()
            _enqueue_waiting(scheduler, [_make_req("a", 1.0), _make_req("b", 2.0)])
            _requeue_retracted(scheduler, _make_req("late", 3.0))
            self.assertEqual(_queue_rids(scheduler), ["a", "b", "late"])

        with self.subTest("all waiting requests arrived later"):
            scheduler = _make_scheduler()
            _enqueue_waiting(scheduler, [_make_req("b", 2.0), _make_req("c", 3.0)])
            _requeue_retracted(scheduler, _make_req("early", 1.0))
            self.assertEqual(_queue_rids(scheduler), ["early", "b", "c"])

        with self.subTest("equal recv time stays stable behind the existing waiter"):
            scheduler = _make_scheduler()
            existing = _make_req("existing", 2.0)
            _enqueue_waiting(scheduler, [existing, _make_req("later", 3.0)])
            _requeue_retracted(scheduler, _make_req("tied", 2.0))
            self.assertEqual(_queue_rids(scheduler), ["existing", "tied", "later"])

        with self.subTest("unset recv time of zero inserts as the earliest arrival"):
            scheduler = _make_scheduler()
            _enqueue_waiting(scheduler, [_make_req("waiting", 1.0)])
            unset = _make_req("unset", 0.0)
            unset.time_stats.scheduler_recv_time = 0.0
            _requeue_retracted(scheduler, unset)
            self.assertEqual(_queue_rids(scheduler), ["unset", "waiting"])


if __name__ == "__main__":
    import unittest

    unittest.main()

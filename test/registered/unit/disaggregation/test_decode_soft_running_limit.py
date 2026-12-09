"""Unit tests for the PD decode soft running-row limit and its aged overflow rows.

Covers --disaggregation-decode-soft-max-running-requests,
--disaggregation-decode-overflow-rows and
--disaggregation-decode-overflow-age-forwards: how many waiting requests one
decode admission round (`_get_new_prebuilt_batch`) takes, and their validation.
"""

import logging
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt import runtime_context as rc
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.disaggregation import decode as decode_module
from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.managers.req import Req
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

HARD = 12


class _Admitted(Exception):
    def __init__(self, reqs):
        self.reqs = reqs


def _req(rid: str) -> Req:
    return Req(rid, "", array("q", [1, 2, 3]), SamplingParams())


class _DecodeScheduler:
    """The scheduler state one decode admission round reads, around a queue of
    real requests; `admit` returns how many requests the round takes."""

    _get_new_prebuilt_batch = SchedulerDisaggregationDecodeMixin._get_new_prebuilt_batch
    _decode_admission_limit = SchedulerDisaggregationDecodeMixin._decode_admission_limit
    _decode_overflow_eligible = (
        SchedulerDisaggregationDecodeMixin._decode_overflow_eligible
    )

    def __init__(self, num_waiting: int, pool_rows: int = HARD + 4):
        self.max_running_requests = HARD
        self.req_to_token_pool = SimpleNamespace(size=pool_rows)
        self.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        self.enable_priority_scheduling = False
        self.tree_cache = None
        self.running_reqs = None
        self.forward_ct = 0
        self.waiting_queue = [_req(f"r{i}") for i in range(num_waiting)]

    def admitted(self, running: int) -> list[str]:
        """Run one admission round with `running` rows in use and return the
        rids it takes; they stay queued so later rounds see the same queue."""
        running_batch = SimpleNamespace(batch_size=lambda: running)

        def stop(reqs, _dst):
            raise _Admitted(list(reqs))

        with patch.object(decode_module, "move", stop):
            try:
                self._get_new_prebuilt_batch(running_batch)
            except _Admitted as admitted:
                return [req.rid for req in admitted.reqs]
        return []

    def admit(self, running: int) -> int:
        return len(self.admitted(running))


def _restore_root_logger(handlers, level):
    root = logging.getLogger()
    root.handlers = handlers
    root.setLevel(level)


class TestDecodeSoftRunningLimit(CustomTestCase):
    def _limits(self, soft=None, overflow=0, age=0):
        override = rc.get_context().override_server_args(
            disaggregation_mode="decode",
            disaggregation_decode_soft_max_running_requests=soft,
            disaggregation_decode_overflow_rows=overflow,
            disaggregation_decode_overflow_age_forwards=age,
        )
        override.install()
        self.addCleanup(override.restore)

    def test_unset_or_not_below_the_hard_limit_admits_up_to_max_running_requests(self):
        """Without a soft limit below --max-running-requests the round fills
        every row up to the hard limit, as before the soft limit existed."""
        for soft in (None, HARD, HARD + 5):
            with self.subTest(soft=soft):
                self._limits(soft=soft, overflow=3, age=0)
                scheduler = _DecodeScheduler(num_waiting=20)
                self.assertEqual(scheduler.admit(running=0), HARD)
                self.assertEqual(scheduler.admit(running=HARD - 2), 2)
                self.assertEqual(scheduler.admit(running=HARD), 0)

    def test_soft_limit_without_overflow_stops_at_the_soft_limit(self):
        self._limits(soft=8, overflow=0, age=0)
        scheduler = _DecodeScheduler(num_waiting=20)
        self.assertEqual(scheduler.admit(running=0), 8)
        self.assertEqual(scheduler.admit(running=5), 3)
        # Age alone never opens a row above the soft limit when overflow is 0.
        scheduler.forward_ct = 10_000
        self.assertEqual(scheduler.admit(running=8), 0)

    def test_overflow_opens_only_for_requests_that_waited_the_age(self):
        """A request may take a row above the soft limit only after waiting at
        least the age, in forwards counted from the first round that saw it."""
        self._limits(soft=8, overflow=3, age=10)
        scheduler = _DecodeScheduler(num_waiting=2)
        self.assertEqual(scheduler.admit(running=8), 0)
        scheduler.forward_ct = 9
        self.assertEqual(scheduler.admit(running=8), 0)
        scheduler.forward_ct = 10
        self.assertEqual(scheduler.admit(running=8), 2)
        # A newcomer's wait starts at the round that first sees it; the
        # earlier requests keep their first-seen forward.
        scheduler.waiting_queue.append(_req("late"))
        self.assertEqual(scheduler.admit(running=8), 2)
        self.assertEqual(
            [req.decode_queued_forward for req in scheduler.waiting_queue], [0, 0, 10]
        )
        scheduler.forward_ct = 20
        self.assertEqual(scheduler.admit(running=8), 3)

    def test_free_rows_under_the_soft_limit_serve_aged_requests_first(self):
        """Aged requests that fit under the soft limit take no overflow row:
        only the excess over the free rows goes above it, at most the overflow."""
        self._limits(soft=8, overflow=2, age=0)
        for running, waiting, admitted in (
            (6, 2, 2),  # both fit under the soft limit
            (6, 3, 3),  # 2 free rows + 1 overflow row
            (6, 9, 4),  # 2 free rows + all 2 overflow rows
            (8, 9, 2),  # no free row: the overflow rows only
            (10, 9, 0),  # the overflow rows are taken
        ):
            with self.subTest(running=running, waiting=waiting):
                scheduler = _DecodeScheduler(num_waiting=waiting)
                self.assertEqual(scheduler.admit(running=running), admitted)

    def test_aged_requests_under_the_soft_limit_open_no_overflow_row(self):
        """Overflow rows count only the aged requests the free rows cannot
        take, so fresh requests queued behind them get no row above the limit."""
        self._limits(soft=8, overflow=2, age=10)
        scheduler = _DecodeScheduler(num_waiting=2)
        self.assertEqual(scheduler.admit(running=8), 0)
        scheduler.forward_ct = 10
        scheduler.waiting_queue.extend(_req(f"fresh{i}") for i in range(3))
        for running, admitted in ((6, 2), (7, 2), (8, 2), (9, 1)):
            with self.subTest(running=running):
                self.assertEqual(scheduler.admit(running=running), admitted)

    def test_a_fresh_request_ahead_in_the_queue_takes_no_overflow_row(self):
        """Priority scheduling may queue a fresh request ahead of aged ones; it
        may take a row under the soft limit but never one above it."""
        self._limits(soft=8, overflow=2, age=10)
        scheduler = _DecodeScheduler(num_waiting=2)
        self.assertEqual(scheduler.admit(running=8), 0)
        scheduler.forward_ct = 10
        scheduler.waiting_queue.insert(0, _req("fresh"))
        for running, admitted in (
            (6, ["fresh", "r0", "r1"]),  # 2 free rows + 1 overflow row
            (7, ["fresh", "r0", "r1"]),  # 1 free row + 2 overflow rows
            (8, ["r0", "r1"]),  # overflow rows only
            (9, ["r0"]),
        ):
            with self.subTest(running=running):
                self.assertEqual(scheduler.admitted(running=running), admitted)

    def test_overflow_never_passes_the_hard_limit(self):
        self._limits(soft=HARD - 1, overflow=5, age=0)
        scheduler = _DecodeScheduler(num_waiting=20)
        self.assertEqual(scheduler.admit(running=HARD - 1), 1)
        self.assertEqual(scheduler.admit(running=HARD), 0)

    def test_request_pool_still_caps_the_round(self):
        """Overflow rows never take more rows than the request pool holds."""
        self._limits(soft=8, overflow=3, age=0)
        scheduler = _DecodeScheduler(num_waiting=20, pool_rows=9)
        self.assertEqual(scheduler.admit(running=8), 1)


class TestDecodeSoftRunningLimitValidation(CustomTestCase):
    def setUp(self):
        # prepare_server_args reconfigures the root logger.
        root = logging.getLogger()
        self.addCleanup(_restore_root_logger, list(root.handlers), root.level)

    def test_defaults_keep_admission_unchanged(self):
        server_args = prepare_server_args(["--model-path", "dummy"])
        self.assertEqual(
            (
                server_args.disaggregation_decode_soft_max_running_requests,
                server_args.disaggregation_decode_overflow_rows,
                server_args.disaggregation_decode_overflow_age_forwards,
            ),
            (None, 0, 281),
        )

    def test_flags_parse(self):
        server_args = prepare_server_args(
            [
                "--model-path",
                "dummy",
                "--disaggregation-decode-soft-max-running-requests",
                "96",
                "--disaggregation-decode-overflow-rows",
                "8",
                "--disaggregation-decode-overflow-age-forwards",
                "50",
            ]
        )
        self.assertEqual(
            (
                server_args.disaggregation_decode_soft_max_running_requests,
                server_args.disaggregation_decode_overflow_rows,
                server_args.disaggregation_decode_overflow_age_forwards,
            ),
            (96, 8, 50),
        )

    def test_invalid_values_are_rejected_in_every_mode(self):
        """A prefill or colocated server can become a decode one at runtime
        (--enable-pd-role-switch), so validation does not depend on the mode."""
        invalid = (
            dict(disaggregation_decode_soft_max_running_requests=0),
            dict(
                disaggregation_decode_soft_max_running_requests=4,
                disaggregation_decode_overflow_rows=-1,
            ),
            dict(
                disaggregation_decode_soft_max_running_requests=4,
                disaggregation_decode_overflow_age_forwards=-1,
            ),
        )
        for mode in ("null", "prefill", "decode"):
            for fields in invalid:
                with self.subTest(mode=mode, **fields):
                    server_args = ServerArgs(
                        model_path="dummy", disaggregation_mode=mode, **fields
                    )
                    with self.assertRaises(ValueError):
                        handle_pd_disaggregation(server_args)

    def test_valid_values_pass(self):
        for mode in ("null", "prefill", "decode"):
            with self.subTest(mode=mode):
                handle_pd_disaggregation(
                    ServerArgs(
                        model_path="dummy",
                        disaggregation_mode=mode,
                        disaggregation_decode_soft_max_running_requests=1,
                        disaggregation_decode_overflow_rows=0,
                        disaggregation_decode_overflow_age_forwards=0,
                    )
                )


if __name__ == "__main__":
    unittest.main()

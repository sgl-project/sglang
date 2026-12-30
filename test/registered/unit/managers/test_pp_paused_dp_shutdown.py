"""Regression tests for PP + attention-DP shutdown while paused."""

import unittest
from collections import deque
from types import SimpleNamespace

from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StubPPScheduler:
    _pp_may_launch = SchedulerPPMixin._pp_may_launch
    _pp_should_exit = SchedulerPPMixin._pp_should_exit

    def __init__(self, *, paused: bool = False, vote_pending: bool = False) -> None:
        self.pause_state = PauseState()
        if paused:
            self.pause_state.pause()
        self.gracefully_exit = False
        self._vote_pending = vote_pending
        self.dp_attn_adapter = SimpleNamespace(
            shutdown_vote_pending=lambda: self._vote_pending
        )
        self.mbs = [None, None]
        self.pp_outputs = None
        self.last_rank_comm_queue = deque()
        self._pp_local_outputs = {}


class TestPPPausedDPShutdown(CustomTestCase):
    def test_paused_shutdown_with_pending_vote_launches_and_defers_exit(self):
        sched = _StubPPScheduler(paused=True, vote_pending=True)
        sched.gracefully_exit = True

        self.assertTrue(sched._pp_may_launch())
        self.assertFalse(sched._pp_should_exit())

        sched._vote_pending = False
        self.assertFalse(sched._pp_may_launch())
        self.assertTrue(sched._pp_should_exit())

    def test_held_pause_input_shutdown_with_pending_vote(self):
        sched = _StubPPScheduler(paused=False, vote_pending=True)
        dispatched = sched.pause_state.take_inputs(
            [PauseGenerationReqInput()], stop_at_pause=True
        )
        self.assertEqual(dispatched, [])
        self.assertFalse(sched.pause_state.may_launch())

        sched.gracefully_exit = True
        self.assertTrue(sched._pp_may_launch())
        self.assertFalse(sched._pp_should_exit())

        sched._vote_pending = False
        self.assertFalse(sched._pp_may_launch())
        self.assertTrue(sched._pp_should_exit())

    def test_paused_without_shutdown_stays_blocked(self):
        sched = _StubPPScheduler(paused=True, vote_pending=False)
        self.assertFalse(sched._pp_may_launch())
        self.assertFalse(sched._pp_should_exit())

    def test_unpaused_normal_and_shutdown_states(self):
        sched = _StubPPScheduler(paused=False, vote_pending=False)
        self.assertTrue(sched._pp_may_launch())
        self.assertFalse(sched._pp_should_exit())

        sched.gracefully_exit = True
        sched._vote_pending = True
        self.assertTrue(sched._pp_may_launch())
        self.assertFalse(sched._pp_should_exit())

        sched._vote_pending = False
        self.assertFalse(sched._pp_may_launch())
        self.assertTrue(sched._pp_should_exit())

    def test_should_exit_waits_for_inflight_pp_state(self):
        for attr, value in (
            ("mbs", [object(), None]),
            ("pp_outputs", object()),
            ("last_rank_comm_queue", deque([object()])),
            ("_pp_local_outputs", {0: object()}),
        ):
            with self.subTest(attr=attr):
                sched = _StubPPScheduler(paused=True, vote_pending=False)
                sched.gracefully_exit = True
                setattr(sched, attr, value)
                self.assertFalse(sched._pp_should_exit())


if __name__ == "__main__":
    unittest.main()

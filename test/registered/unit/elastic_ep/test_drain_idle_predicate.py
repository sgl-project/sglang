"""What a draining retiree counts as its own work, and the shrink gate's scope."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.scheduler_test_utils import make_inflight_steps
from sglang.test.test_utils import CustomTestCase

IDLE = SimpleNamespace(is_empty=lambda: True)
BUSY = SimpleNamespace(is_empty=lambda: False)


def _gate(*, closed, retiring):
    event = asyncio.Event()
    if not closed:
        event.set()
    return SimpleNamespace(
        _elastic_shrink_pause_event=event,
        _elastic_shrink_retiring=set(retiring),
        elastic_worker_count=4,
        update_control_communicator_fan_out=Mock(),
    )


class TestPendingResults(CustomTestCase):
    CASES = [
        # (case, batches, ignore_idle_batches, expected)
        ("strict count includes idle batches", (IDLE, BUSY), False, 2),
        ("idle batches discounted", (IDLE, BUSY), True, 1),
        ("all idle reads as drained", (IDLE,) * 4, True, 0),
        ("all idle, strict", (IDLE,) * 4, False, 4),
        ("real work still blocks", (BUSY,), True, 1),
        ("empty queue, strict", (), False, 0),
        ("empty queue, discounted", (), True, 0),
    ]

    def test_pending_results(self):
        for case, batches, ignore, expected in self.CASES:
            with self.subTest(case):
                sched = SimpleNamespace(
                    inflight_steps=make_inflight_steps(
                        *((b, object()) for b in batches)
                    )
                )
                self.assertEqual(Scheduler._pending_results(sched, ignore), expected)


class TestShrinkGateScope(CustomTestCase):
    """Only a pin onto a departing slot waits. Everything else goes through."""

    CASES = [
        # (case, closed, retiring, request, admitted)
        ("open gate admits everything", False, (1, 2), {"routed_dp_rank": 1}, True),
        ("closed gate admits unpinned", True, (1, 2), {"routed_dp_rank": None}, True),
        ("closed gate admits a live pin", True, (2, 3), {"routed_dp_rank": 0}, True),
        ("closed gate holds retiring pin", True, (2, 3), {"routed_dp_rank": 3}, False),
        ("no pin attribute is admitted", True, (1, 2), {}, True),
    ]

    def test_gate_scope(self):
        for case, closed, retiring, request, admitted in self.CASES:
            with self.subTest(case):
                tm = _gate(closed=closed, retiring=retiring)
                wait = TokenizerManager._await_elastic_shrink_gate(
                    tm, SimpleNamespace(**request)
                )
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(asyncio.wait_for(wait, 0.05))
                    got = True
                except asyncio.TimeoutError:
                    got = False
                self.assertEqual(got, admitted)


if __name__ == "__main__":
    unittest.main()

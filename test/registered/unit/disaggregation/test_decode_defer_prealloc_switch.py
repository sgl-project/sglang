"""Scope the standalone PD-decode preallocation switch to ordinary overlap."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


class TestDecodeDeferPreallocSwitch(CustomTestCase):
    def test_overlap_decode_polling_scope(self):
        for runtime, pd_decode, opt_in, is_none, expected in (
            (False, True, False, True, False),
            (False, True, True, True, True),
            (False, True, True, False, False),
            (True, False, False, True, False),
            (True, True, False, False, True),
            (True, True, True, False, True),
        ):
            with self.subTest(
                runtime=runtime, pd_decode=pd_decode, opt_in=opt_in, is_none=is_none
            ):
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: is_none)
                scheduler.gracefully_exit = False
                scheduler.increment_scheduler_iterations = Mock()
                scheduler.pause_state = SimpleNamespace(paused=False)
                scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
                    prefetch_prefill_dp_rank_queries=Mock()
                )
                scheduler.ingest_requests = Mock()
                scheduler.process_decode_queue = Mock(side_effect=_StopLoop)
                with (
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(runtime),
                    envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(
                        pd_decode
                    ),
                    envs.SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC.override(opt_in),
                    self.assertRaises(_StopLoop),
                ):
                    Scheduler.event_loop_overlap_disagg_decode(scheduler)
                scheduler.process_decode_queue.assert_called_once_with(
                    defer_prealloc=expected
                )


if __name__ == "__main__":
    unittest.main()

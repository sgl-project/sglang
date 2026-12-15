"""Scope the standalone PD-decode preallocation switch to ordinary overlap."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _StopLoop(Exception):
    pass


def _make_polling_scheduler(*, is_none: bool) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: is_none)
    scheduler.gracefully_exit = False
    scheduler.increment_scheduler_iterations = Mock()
    scheduler.pause_state = SimpleNamespace(paused=False)
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
        prefetch_prefill_dp_rank_queries=Mock(), retracted_queue=[]
    )
    scheduler.ingest_requests = Mock()
    return scheduler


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
                scheduler = _make_polling_scheduler(is_none=is_none)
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

    def test_ordinary_overlap_preserves_retraction_priority_after_poll(self):
        for legacy_nv, active, retract, expected_calls in (
            (False, True, True, ["forward"]),
            (False, True, False, ["forward", "preallocate"]),
            (False, False, True, []),
            (False, False, False, ["preallocate"]),
            (True, True, True, ["forward", "preallocate"]),
        ):
            with self.subTest(legacy_nv=legacy_nv, active=active, retract=retract):
                scheduler = _make_polling_scheduler(is_none=True)
                queue = scheduler.disagg_decode_prealloc_queue
                batch = SimpleNamespace(forward_iter=1, copy=Mock()) if active else None
                calls = []

                def poll(*, defer_prealloc):
                    self.assertTrue(defer_prealloc)
                    self.assertFalse(queue.retracted_queue)
                    return True

                def select(*, running_batch):
                    if retract:
                        queue.retracted_queue.append(object())
                    return SimpleNamespace(
                        running_batch=running_batch, batch_to_run=batch
                    )

                scheduler.process_decode_queue = Mock(side_effect=poll)
                scheduler.should_process_last_batch_early = Mock(return_value=False)
                scheduler.get_next_disagg_decode_batch_to_run = Mock(side_effect=select)
                scheduler.running_batch = None
                scheduler.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
                scheduler.forward_ct = 0
                scheduler.ngram_embedding_manager = SimpleNamespace(
                    prepare_for_forward=Mock(return_value=batch)
                )
                scheduler._flush_staging_scatters = Mock()
                scheduler.run_batch = Mock(
                    side_effect=lambda _: calls.append("forward")
                )
                scheduler._preallocate_new_requests = Mock(
                    side_effect=lambda: calls.append("preallocate")
                )
                scheduler._apply_war_barrier = Mock()
                scheduler.inflight_steps = SimpleNamespace(push=Mock())
                scheduler.on_idle = Mock()
                scheduler.invariant_checker = SimpleNamespace(
                    run=Mock(side_effect=_StopLoop)
                )

                with (
                    envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.override(legacy_nv),
                    envs.SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION.override(
                        legacy_nv
                    ),
                    envs.SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC.override(
                        not legacy_nv
                    ),
                    self.assertRaises(_StopLoop),
                ):
                    Scheduler.event_loop_overlap_disagg_decode(scheduler)

                self.assertEqual(calls, expected_calls)
                self.assertEqual(scheduler.on_idle.call_count, int(not active))
                scheduler.process_decode_queue.assert_called_once_with(
                    defer_prealloc=True
                )
                scheduler.get_next_disagg_decode_batch_to_run.assert_called_once_with(
                    running_batch=None
                )


if __name__ == "__main__":
    unittest.main()

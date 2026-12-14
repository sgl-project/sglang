"""Under PP a profiler stop waits for the CPU sends recorded by its session: a
profiled gloo send waited after the session stopped writes into the session's
freed event buffer."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import (
    P2PWork,
    record_function_suspended,
    recorded_cpu_sends_pending,
    resume_record_function,
    suspend_record_function,
)
from sglang.srt.distributed.pp_sync_window import PPSyncSendWindow
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PM = "sglang.srt.managers.scheduler_components.profiler_manager"


def _cpu_send() -> P2PWork:
    return P2PWork(MagicMock(), torch.zeros(1))


class _PendingSendsTestCase(CustomTestCase):
    def setUp(self):
        self.enable_record_function = MagicMock()
        for patcher in (
            patch.dict(parallel_state._pending_cpu_sends, clear=True),
            patch.object(parallel_state, "_record_function_suspensions", 0),
            # Only a session's own sends are dangerous, so stand in for one.
            patch.object(torch.autograd, "_profiler_enabled", return_value=True),
            patch.object(
                torch._C._autograd,
                "_enable_record_function",
                self.enable_record_function,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)


class TestP2PWorkPendingSends(_PendingSendsTestCase):
    def test_cpu_send_is_waited_once(self):
        p2p_work = _cpu_send()
        work = p2p_work.work
        self.assertIn(p2p_work, parallel_state._pending_cpu_sends)

        p2p_work.wait()
        p2p_work.wait()

        work.wait.assert_called_once_with()
        self.assertNotIn(p2p_work, parallel_state._pending_cpu_sends)

    def test_device_send_is_not_tracked(self):
        P2PWork(MagicMock(), torch.empty(1, device="meta"))
        P2PWork(None, torch.zeros(1))
        self.assertEqual(parallel_state._pending_cpu_sends, {})

    def test_recorded_sends_are_pending_until_waited(self):
        first, second = _cpu_send(), _cpu_send()
        self.assertTrue(recorded_cpu_sends_pending())

        first.wait()
        self.assertTrue(recorded_cpu_sends_pending())

        second.wait()
        self.assertFalse(recorded_cpu_sends_pending())

    def test_unrecorded_sends_are_not_tracked(self):
        with patch.object(torch.autograd, "_profiler_enabled", return_value=False):
            _cpu_send()  # Issued before any session, so it records nothing.
        self.assertFalse(recorded_cpu_sends_pending())

        with record_function_suspended():
            _cpu_send()  # Parked in a window, so deliberately unrecorded.
        self.assertFalse(recorded_cpu_sends_pending())

        _cpu_send()
        self.assertTrue(recorded_cpu_sends_pending())

    def test_nested_suspension_keeps_recording_off(self):
        suspend_record_function()  # Stands in for a deferred stop's suspension.

        with record_function_suspended():
            _cpu_send()

        self.assertFalse(recorded_cpu_sends_pending())
        self.assertEqual(self.enable_record_function.call_args_list, [call(False)])

        resume_record_function()
        self.assertEqual(
            self.enable_record_function.call_args_list, [call(False), call(True)]
        )

    def test_window_issues_its_sends_unrecorded(self):
        window = PPSyncSendWindow(2)

        window.issue(lambda: [_cpu_send()])

        self.assertFalse(recorded_cpu_sends_pending())
        self.assertEqual(len(window), 1)
        self.assertEqual(
            self.enable_record_function.call_args_list, [call(False), call(True)]
        )

    def test_hicache_pp_sync_issues_its_send_unrecorded(self):
        cache = object.__new__(UnifiedRadixCache)
        cache.pp_rank, cache.pp_size = 0, 2
        cache.pp_group = MagicMock()
        cache.work_rounds = deque([[]])

        with patch.object(torch.distributed, "isend", return_value=MagicMock()):
            UnifiedRadixCache._pp_sync(cache, torch.zeros(1))

        self.assertEqual(len(cache.work_rounds[-1]), 1)
        self.assertFalse(recorded_cpu_sends_pending())


class TestDeferredProfilerStop(_PendingSendsTestCase):
    def setUp(self):
        super().setUp()
        self.peers_ready = True
        patcher = patch(f"{_PM}.torch.distributed.all_reduce", self._all_reduce)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.forward_ct = 0

    def _all_reduce(self, tensor, op, group):
        if not self.peers_ready:
            tensor.zero_()

    def _make_manager(self, defer_stop_for_comm=True) -> SchedulerProfilerManager:
        with get_parallel().override(
            tp_group=SimpleNamespace(cpu_group=None), attn_dp_enabled=False
        ):
            manager = SchedulerProfilerManager(
                get_forward_ct=lambda: self.forward_ct,
                defer_stop_for_comm=defer_stop_for_comm,
            )
        manager._stop_profile = MagicMock()
        manager.profile_in_progress = True
        return manager

    def _stop_request(self, manager):
        return manager._profile(ProfileReq(req_type=ProfileReqType.STOP_PROFILE))

    def test_stop_waits_for_sends_recorded_before_it(self):
        manager = self._make_manager()
        pending = _cpu_send()

        output = self._stop_request(manager)

        self.assertTrue(output.success)
        self.enable_record_function.assert_called_once_with(False)
        _cpu_send()  # Unrecorded, so it must not hold the stop back.
        manager.run_deferred_stop()
        manager._stop_profile.assert_not_called()

        pending.wait()
        manager.run_deferred_stop()
        manager._stop_profile.assert_called_once_with()
        self.enable_record_function.assert_called_with(True)
        self.assertFalse(manager.stop_deferred)

    def test_send_issued_before_the_session_does_not_hold_the_stop(self):
        with patch.object(torch.autograd, "_profiler_enabled", return_value=False):
            earlier = _cpu_send()  # A window send left by traffic that stopped.
        manager = self._make_manager()

        self._stop_request(manager)
        manager.run_deferred_stop()

        manager._stop_profile.assert_called_once_with()
        self.assertFalse(manager.stop_deferred)
        earlier.wait()

    def test_stop_waits_for_every_rank_of_the_group(self):
        manager = self._make_manager()
        self._stop_request(manager)
        self.peers_ready = False

        manager.run_deferred_stop()
        manager._stop_profile.assert_not_called()

        self.peers_ready = True
        manager.run_deferred_stop()
        manager._stop_profile.assert_called_once_with()

    def test_num_steps_stop_is_deferred_once(self):
        manager = self._make_manager()
        manager.profiler_target_forward_ct = 3
        pending = _cpu_send()
        batch = SimpleNamespace()

        self.forward_ct = 3
        manager._profile_batch_predicate(batch)
        _cpu_send()
        self.forward_ct = 4
        manager._profile_batch_predicate(batch)

        self.assertTrue(manager.stop_deferred)
        self.enable_record_function.assert_called_once_with(False)
        manager._stop_profile.assert_not_called()

        pending.wait()
        manager.run_deferred_stop()
        manager._stop_profile.assert_called_once_with()

    def test_stop_without_comm_deferral_is_immediate(self):
        manager = self._make_manager(defer_stop_for_comm=False)
        _cpu_send()

        self._stop_request(manager)

        manager._stop_profile.assert_called_once_with()
        self.enable_record_function.assert_not_called()

    def test_profile_by_stage_is_rejected(self):
        manager = self._make_manager()
        manager.profile_in_progress = False

        output = manager._init_profile(None, None, 2, None, None, None, True, "test")

        self.assertFalse(output.success)
        self.assertFalse(manager.profile_by_stage)


if __name__ == "__main__":
    unittest.main()

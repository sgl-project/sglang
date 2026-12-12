"""Under PP a profiler stop waits for the CPU sends recorded by its session: a
profiled gloo send waited after the session stopped writes into the session's
freed event buffer."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.parallel_state import (
    P2PWork,
    cpu_sends_issued,
    cpu_sends_waited_before,
)
from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PM = "sglang.srt.managers.scheduler_components.profiler_manager"


def _cpu_send() -> P2PWork:
    return P2PWork(MagicMock(), torch.zeros(1))


class _PendingSendsTestCase(CustomTestCase):
    def setUp(self):
        patcher = patch.dict(parallel_state._pending_cpu_sends, clear=True)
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

    def test_only_sends_before_the_mark_must_be_waited(self):
        older = _cpu_send()
        mark = cpu_sends_issued()
        newer = _cpu_send()
        self.assertFalse(cpu_sends_waited_before(mark))

        newer.wait()
        self.assertFalse(cpu_sends_waited_before(mark))

        older.wait()
        self.assertTrue(cpu_sends_waited_before(mark))
        _cpu_send()
        self.assertTrue(cpu_sends_waited_before(mark))


class TestDeferredProfilerStop(_PendingSendsTestCase):
    def setUp(self):
        super().setUp()
        self.enable_record_function = MagicMock()
        patcher = patch.object(
            torch._C._autograd,
            "_enable_record_function",
            self.enable_record_function,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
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
        mark = manager.stop_after_send_seq
        _cpu_send()
        self.forward_ct = 4
        manager._profile_batch_predicate(batch)

        self.assertEqual(manager.stop_after_send_seq, mark)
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

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.hardware_backend.npu.modules import engram_ssd
from sglang.srt.managers import scheduler
from sglang.test.test_utils import CustomTestCase


class AsyncSsdErrorTest(CustomTestCase):
    def test_input_update_replay_also_queues_a_check(self):
        runner = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        runner._graphs = {1: Mock()}
        runner._outputs = {1: "output"}
        runner._rebind_fence = None
        runner._update_executor = Mock()
        runner._device_module = Mock()
        session = Mock()
        with (
            patch.object(engram_ssd, "_SESSION", session),
            engram_ssd.ssd_error_scope() as checks,
        ):
            self.assertEqual(
                runner.replay_with_input_update(1, None, cpu_update_input=[]), "output"
            )
        self.assertEqual(checks, [session.check_async.return_value])
        runner._graphs[1].replay.assert_called_once()
        session.check.assert_not_called()

    def test_direct_replay_still_reports_errors(self):
        runner = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        runner._decode_runner = None
        runner._graphs = {1: Mock()}
        runner._outputs = {1: "output"}
        session = Mock()
        session.check.side_effect = RuntimeError("SSD asynchronous gather")
        with patch.object(engram_ssd, "_SESSION", session):
            with self.assertRaisesRegex(RuntimeError, "asynchronous"):
                runner.replay(1, None)
        session.check_async.assert_not_called()

    def test_scoped_replays_keep_distinct_checks_without_waiting(self):
        runner = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        runner._decode_runner = None
        runner._graphs = {1: Mock()}
        runner._outputs = {1: "output"}
        first, second = Mock(), Mock()
        session = Mock()
        session.check_async.side_effect = [first, second]
        with patch.object(engram_ssd, "_SESSION", session):
            with engram_ssd.ssd_error_scope() as a:
                self.assertEqual(runner.replay(1, None), "output")
            with engram_ssd.ssd_error_scope() as b:
                runner.replay(1, None)
        self.assertEqual(a, [first])
        self.assertEqual(b, [second])
        first.check.assert_not_called()
        second.check.assert_not_called()
        session.check.assert_not_called()

    def test_scope_restores_immediate_checks_after_exception(self):
        session = Mock()
        with patch.object(engram_ssd, "_SESSION", session):
            with self.assertRaises(ValueError):
                with engram_ssd.ssd_error_scope():
                    raise ValueError("forward failed")
            engram_ssd.check_ssd_errors()
        session.check.assert_called_once()

    def test_scheduler_attaches_checks_to_the_matching_batch(self):
        worker = scheduler.Scheduler.__new__(scheduler.Scheduler)
        check = Mock()
        session = Mock()
        session.check_async.return_value = check

        def forward(batch, pp_proxy_tensors):
            engram_ssd.check_ssd_errors()
            return SimpleNamespace(batch=batch, ssd_error_checks=None)

        worker._run_batch = forward
        with (
            patch.object(engram_ssd, "_SESSION", session),
            patch.object(scheduler, "_is_npu", True),
        ):
            result = scheduler.Scheduler.run_batch.__wrapped__(worker, "batch")
        self.assertEqual(result.batch, "batch")
        self.assertEqual(result.ssd_error_checks, [check])
        check.check.assert_not_called()

    def test_scheduler_preserves_prebuilt_result_checks(self):
        worker = scheduler.Scheduler.__new__(scheduler.Scheduler)
        inner = Mock()
        worker._run_batch = Mock(return_value=SimpleNamespace(ssd_error_checks=[inner]))
        with (
            patch.object(scheduler, "_is_npu", True),
            patch.object(engram_ssd, "_SESSION", Mock()),
        ):
            result = scheduler.Scheduler.run_batch.__wrapped__(worker, "batch")
        self.assertEqual(result.ssd_error_checks, [inner])
        inner.check.assert_not_called()

    def test_failed_status_prevents_result_publication(self):
        worker = scheduler.Scheduler.__new__(scheduler.Scheduler)
        worker.deferred_responses = Mock()
        check = Mock()
        check.check.side_effect = RuntimeError("SSD asynchronous gather: 102")
        result = SimpleNamespace(ssd_error_checks=[check])
        with (
            patch.object(scheduler, "_is_npu", True),
            self.assertRaisesRegex(RuntimeError, "102"),
        ):
            scheduler.Scheduler.process_batch_result.__wrapped__(worker, None, result)
        worker.deferred_responses.stream_released.assert_not_called()


if __name__ == "__main__":
    unittest.main()

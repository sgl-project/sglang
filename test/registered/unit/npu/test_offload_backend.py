from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.hardware_backend.npu import offload_backend
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.test.test_utils import CustomTestCase


class _FakeOffloadBackend:
    def __init__(self, checks=None):
        self.checks = list(checks or [])
        self.check_errors = Mock()

    @contextmanager
    def error_scope(self):
        yield list(self.checks)


class _StopAfterChecks(Exception):
    pass


class OffloadBackendHooksTest(CustomTestCase):
    def test_default_hooks_are_noops(self):
        with patch.object(offload_backend, "_active_backend", offload_backend._NOOP_BACKEND):
            with offload_backend.error_scope() as checks:
                self.assertEqual(checks, [])
            offload_backend.check_errors()

    def test_active_backend_hooks_are_used(self):
        checks = [Mock()]
        backend = _FakeOffloadBackend(checks)
        with patch.object(offload_backend, "_active_backend", backend):
            with offload_backend.error_scope() as got:
                self.assertEqual(got, checks)
            offload_backend.check_errors()
        backend.check_errors.assert_called_once()

    def test_reset_to_noop(self):
        self.addCleanup(offload_backend.set_active_backend, None)
        offload_backend.set_active_backend(_FakeOffloadBackend())
        offload_backend.set_active_backend(None)
        self.assertIs(
            offload_backend.get_active_backend(), offload_backend._NOOP_BACKEND
        )


class SchedulerOffloadHooksTest(CustomTestCase):
    def test_run_batch_collects_offload_checks(self):
        from sglang.srt.managers import scheduler as scheduler_mod

        check = Mock()
        backend = _FakeOffloadBackend([check])
        result = SimpleNamespace(offload_checks=None)
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            _run_batch=Mock(return_value=result),
        )
        with (
            patch.object(offload_backend, "_active_backend", backend),
            patch.object(scheduler_mod, "_is_npu", True),
        ):
            got = scheduler_mod.Scheduler.run_batch(
                scheduler, batch=SimpleNamespace()
            )
        self.assertIs(got, result)
        self.assertEqual(got.offload_checks, [check])

    def test_run_batch_appends_to_existing_offload_checks(self):
        from sglang.srt.managers import scheduler as scheduler_mod

        existing, check = Mock(), Mock()
        backend = _FakeOffloadBackend([check])
        result = SimpleNamespace(offload_checks=[existing])
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            _run_batch=Mock(return_value=result),
        )
        with (
            patch.object(offload_backend, "_active_backend", backend),
            patch.object(scheduler_mod, "_is_npu", True),
        ):
            scheduler_mod.Scheduler.run_batch(scheduler, batch=SimpleNamespace())
        self.assertEqual(result.offload_checks, [existing, check])

    def test_process_batch_result_checks_offload_before_publish(self):
        from sglang.srt.managers import scheduler as scheduler_mod

        check = Mock()
        result = SimpleNamespace(offload_checks=[check])
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            deferred_responses=SimpleNamespace(
                stream_released=Mock(side_effect=_StopAfterChecks)
            ),
        )
        with self.assertRaises(_StopAfterChecks):
            scheduler_mod.Scheduler.process_batch_result(
                scheduler, SimpleNamespace(), result
            )
        check.check.assert_called_once()


class GraphReplayOffloadHooksTest(CustomTestCase):
    def test_replay_is_noop_without_active_backend(self):
        graph = Mock()
        output = object()
        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._decode_runner = None
        backend._graphs = {"k": graph}
        backend._outputs = {"k": output}
        with patch.object(
            offload_backend, "_active_backend", offload_backend._NOOP_BACKEND
        ):
            got = backend.replay("k", SimpleNamespace())
        self.assertIs(got, output)
        graph.replay.assert_called_once()

    def test_replay_checks_offload_errors(self):
        graph = Mock()
        output = object()
        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._decode_runner = None
        backend._graphs = {"k": graph}
        backend._outputs = {"k": output}
        fake = _FakeOffloadBackend()
        with patch.object(offload_backend, "_active_backend", fake):
            got = backend.replay("k", SimpleNamespace())
        self.assertIs(got, output)
        fake.check_errors.assert_called_once()

    def test_replay_with_input_update_checks_offload_errors(self):
        graph = Mock()
        output = object()

        class _InlineExecutor:
            def submit(self, fn, **kwargs):
                fn(**kwargs)
                return SimpleNamespace(result=lambda: None)

        event = Mock()
        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._graphs = {"k": graph}
        backend._outputs = {"k": output}
        backend._rebind_fence = None
        backend._update_executor = _InlineExecutor()
        backend._device_module = SimpleNamespace(Event=Mock(return_value=event))
        fake = _FakeOffloadBackend()
        with patch.object(offload_backend, "_active_backend", fake):
            got = backend.replay_with_input_update(
                "k",
                seq_lens=[1, 2],
                attr_name="actual_seq_lengths_kv",
                attr_type=[],
            )
        self.assertIs(got, output)
        graph.update.assert_called_once_with(
            cpu_update_input=[{"actual_seq_lengths_kv": [1, 2]}]
        )
        graph.replay.assert_called_once()
        fake.check_errors.assert_called_once()
        event.record.assert_called_once()

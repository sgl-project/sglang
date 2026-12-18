"""Unit tests for sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.host_callback.

``acl`` and ``torch.npu`` are stubbed so the reporter thread lifecycle and
stream registration can be exercised without an accelerator.
"""

import threading
import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

_acl = types.ModuleType("acl")
_acl.rt = types.SimpleNamespace(
    set_device=MagicMock(),
    process_report=MagicMock(),
    subscribe_report=MagicMock(return_value=0),
    unsubscribe_report=MagicMock(return_value=0),
)
maybe_stub_modules(modules={"acl": _acl})

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (  # noqa: E402
    host_callback as hc,
)


class TestGetStreamPtr(CustomTestCase):
    def test_resolves_supported_stream_attributes(self):
        cases = [
            ("npu_stream_attr", types.SimpleNamespace(npu_stream=11), 11),
            ("npu_stream_callable", types.SimpleNamespace(npu_stream=lambda: 12), 12),
            ("stream_ptr_attr", types.SimpleNamespace(stream_ptr=13), 13),
            ("cuda_stream_attr", types.SimpleNamespace(cuda_stream=14), 14),
        ]
        for name, stream, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(hc._get_stream_ptr(stream), expected)

    def test_missing_attribute_raises(self):
        with self.assertRaisesRegex(RuntimeError, "cannot get raw NPU stream"):
            hc._get_stream_ptr(object())


class TestReporterInit(CustomTestCase):
    def test_init_registers_thread_and_atexit(self):
        class FakeThread:
            def __init__(self, target, daemon):
                self.target = target
                self.daemon = daemon
                self.joined = None

            def start(self):
                self.started = True

            def join(self, timeout=None):
                self.joined = timeout

        class FakeEvent:
            def __init__(self):
                self._set = False

            def set(self):
                self._set = True

            def is_set(self):
                return self._set

            def wait(self, timeout=None):
                return True

        with (
            patch("threading.Thread", FakeThread),
            patch("threading.Event", FakeEvent),
            patch("atexit.register") as register,
        ):
            reporter = hc._AclReportThread(3)
        self.assertEqual(reporter.device_index, 3)
        self.assertTrue(reporter.thread.started)
        self.assertTrue(reporter.thread.daemon)
        register.assert_called_once_with(reporter.close)


class TestReporterLoop(CustomTestCase):
    def _reporter(self):
        reporter = object.__new__(hc._AclReportThread)
        reporter.device_index = 2
        reporter.ready = threading.Event()
        reporter.stop = threading.Event()
        reporter.stop.set()
        reporter.thread_id = None
        return reporter

    def test_loop_sets_device_and_ready_without_spinning(self):
        reporter = self._reporter()
        with (
            patch.object(torch, "npu", MagicMock(), create=True) as npu,
            patch.object(_acl.rt, "set_device") as acl_set_device,
            patch.object(_acl.rt, "process_report") as process_report,
        ):
            hc._AclReportThread._loop(reporter)
        npu.set_device.assert_called_once_with(2)
        acl_set_device.assert_called_once_with(2)
        self.assertTrue(reporter.ready.is_set())
        self.assertEqual(reporter.thread_id, threading.current_thread().ident)
        process_report.assert_not_called()

    def test_loop_swallows_acl_set_device_error(self):
        reporter = self._reporter()
        with (
            patch.object(torch, "npu", MagicMock(), create=True),
            patch.object(_acl.rt, "set_device", side_effect=RuntimeError("no acl")),
        ):
            hc._AclReportThread._loop(reporter)
        self.assertTrue(reporter.ready.is_set())


class TestSubscribe(CustomTestCase):
    def _reporter(self):
        reporter = object.__new__(hc._AclReportThread)
        reporter.thread_id = 123
        reporter.streams = set()
        return reporter

    def test_subscribe_adds_new_stream(self):
        reporter = self._reporter()
        stream = types.SimpleNamespace(npu_stream=5)
        with patch.object(_acl.rt, "subscribe_report", return_value=0) as subscribe:
            reporter.subscribe(stream)
        subscribe.assert_called_once_with(123, 5)
        self.assertEqual(reporter.streams, {5})

    def test_duplicate_subscribe_is_ignored(self):
        reporter = self._reporter()
        reporter.streams.add(5)
        stream = types.SimpleNamespace(npu_stream=5)
        with patch.object(_acl.rt, "subscribe_report") as subscribe:
            reporter.subscribe(stream)
        subscribe.assert_not_called()

    def test_subscribe_failure_raises(self):
        reporter = self._reporter()
        stream = types.SimpleNamespace(npu_stream=5)
        with patch.object(_acl.rt, "subscribe_report", return_value=2):
            with self.assertRaisesRegex(RuntimeError, "subscribe_report failed"):
                reporter.subscribe(stream)


class TestClose(CustomTestCase):
    def test_close_unsubscribes_and_stops_thread(self):
        reporter = object.__new__(hc._AclReportThread)
        reporter.thread_id = 123
        reporter.streams = {5, 6}
        reporter.stop = threading.Event()
        reporter.thread = MagicMock()
        with patch.object(_acl.rt, "unsubscribe_report") as unsubscribe:
            reporter.close()
        self.assertEqual(unsubscribe.call_count, 2)
        self.assertEqual(reporter.streams, set())
        self.assertTrue(reporter.stop.is_set())
        reporter.thread.join.assert_called_once_with(timeout=1)

    def test_close_swallows_unsubscribe_errors(self):
        reporter = object.__new__(hc._AclReportThread)
        reporter.thread_id = 123
        reporter.streams = {5}
        reporter.stop = threading.Event()
        reporter.thread = MagicMock()
        with patch.object(
            _acl.rt, "unsubscribe_report", side_effect=RuntimeError("gone")
        ):
            reporter.close()
        self.assertEqual(reporter.streams, set())


class TestRegisterStream(CustomTestCase):
    def setUp(self):
        hc._REPORTERS.clear()
        self.addCleanup(hc._REPORTERS.clear)

    def test_creates_reporter_and_uses_current_device(self):
        reporter = MagicMock()
        stream = object()
        with (
            patch.object(
                torch,
                "npu",
                MagicMock(current_device=MagicMock(return_value=4)),
                create=True,
            ),
            patch.object(hc, "_AclReportThread", return_value=reporter) as reporter_cls,
        ):
            hc.register_npu_host_callback_stream(
                stream, types.SimpleNamespace(index=None)
            )
        reporter_cls.assert_called_once_with(4)
        reporter.subscribe.assert_called_once_with(stream)
        self.assertIs(hc._REPORTERS[4], reporter)

    def test_reuses_reporter_for_same_device(self):
        reporter = MagicMock()
        with patch.object(
            hc, "_AclReportThread", return_value=reporter
        ) as reporter_cls:
            hc.register_npu_host_callback_stream("s1", types.SimpleNamespace(index=2))
            hc.register_npu_host_callback_stream("s2", types.SimpleNamespace(index=2))
        reporter_cls.assert_called_once_with(2)
        self.assertEqual(reporter.subscribe.call_count, 2)


if __name__ == "__main__":
    unittest.main()

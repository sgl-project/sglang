"""Unit tests for mooncake_trace.py."""

import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.observability.mooncake_trace import (
    MooncakeRequestStage,
    mooncake_trace_func,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _DummyMooncakeWorker:
    def __init__(self, trace_ctx):
        self.trace_ctx = trace_ctx

    @mooncake_trace_func(MooncakeRequestStage.MOONCAKE_SEND)
    def send_ok(self, x: int, y: int = 1) -> int:
        """Docstring for send_ok."""
        return x + y

    @mooncake_trace_func(MooncakeRequestStage.MOONCAKE_RECV)
    def recv_fail(self) -> None:
        raise RuntimeError("transfer failed")


class TestMooncakeTraceFunc(unittest.TestCase):
    def test_preserves_function_metadata(self):
        self.assertEqual(_DummyMooncakeWorker.send_ok.__name__, "send_ok")
        self.assertEqual(_DummyMooncakeWorker.send_ok.__doc__, "Docstring for send_ok.")

    def test_skips_tracing_when_trace_ctx_is_none(self):
        worker = _DummyMooncakeWorker(None)
        with patch(
            "sglang.srt.observability.mooncake_trace.convert_time_to_realtime_ns"
        ) as mock_conv:
            self.assertEqual(worker.send_ok(3, y=4), 7)
            mock_conv.assert_not_called()

    def test_skips_tracing_when_tracing_disabled(self):
        trace_ctx = MagicMock()
        trace_ctx.tracing_enable = False
        worker = _DummyMooncakeWorker(trace_ctx)
        with patch(
            "sglang.srt.observability.mooncake_trace.convert_time_to_realtime_ns"
        ) as mock_conv:
            self.assertEqual(worker.send_ok(5, y=2), 7)
            mock_conv.assert_not_called()
            trace_ctx.trace_slice_start.assert_not_called()
            trace_ctx.trace_slice_end.assert_not_called()

    def test_closes_slice_when_wrapped_function_raises(self):
        trace_ctx = MagicMock()
        trace_ctx.tracing_enable = True
        worker = _DummyMooncakeWorker(trace_ctx)
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            worker.recv_fail()
        trace_ctx.trace_slice_start.assert_called_once()
        trace_ctx.trace_slice_end.assert_called_once_with(
            MooncakeRequestStage.MOONCAKE_RECV.stage_name,
            MooncakeRequestStage.MOONCAKE_RECV.level,
        )


if __name__ == "__main__":
    unittest.main()

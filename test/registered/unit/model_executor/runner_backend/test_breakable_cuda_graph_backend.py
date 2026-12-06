"""CPU tests of ``BreakableCudaGraphBackend.capture_one`` with CUDA graph
persistence; segment capture and the device are faked."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as backend_module,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeSegmentCapture:
    """Stand-in for ``BreakableCUDAGraphCapture``; records its kwargs."""

    calls = []

    def __init__(self, **kwargs):
        _FakeSegmentCapture.calls.append(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_backend():
    """Build the backend without ``__init__`` (which touches the device)."""
    backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
    backend._cuda_graph_runner = SimpleNamespace(
        cuda_graph_output_capacity_rows=lambda output: None,
        cuda_graph_output_rows=lambda output: None,
    )
    backend._graphs = {}
    backend._outputs = {}
    backend._capture_inputs = {}
    backend._pool = None
    backend._capture_stream = None
    backend._device_module = SimpleNamespace(synchronize=mock.Mock())
    backend._tp_group = SimpleNamespace(barrier=mock.Mock())
    backend._debug_eager = False
    backend._hicache_graph_events = None
    backend.deduped_cuda_graph = None
    backend._segment_capture = None
    backend._shared_output_buffer = None
    backend._precarve = SimpleNamespace(
        measure=contextlib.nullcontext, mint=mock.Mock()
    )
    return backend


class TestBreakableCaptureOneFoundry(CustomTestCase):
    def setUp(self):
        _FakeSegmentCapture.calls = []
        patcher = mock.patch.object(
            backend_module, "BreakableCUDAGraphCapture", _FakeSegmentCapture
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _capture(self, backend, foundry, shape_key, forward_fn, capture_inputs=None):
        with mock.patch.object(
            backend_module, "get_foundry_adapter", return_value=foundry
        ):
            backend.capture_one(shape_key, forward_fn, capture_inputs=capture_inputs)

    def test_save_captures_once_without_warmup_through_the_factory(self):
        backend = _make_backend()
        factory = mock.Mock(name="segment_graph_factory")

        def capture_one_breakable(*, shape_key, capture):
            return capture(segment_graph_factory=factory)

        foundry = SimpleNamespace(
            enabled=True, capture_one_breakable=capture_one_breakable
        )
        forward = mock.Mock(side_effect=[torch.ones((4, 2)), torch.full((2, 2), 2.0)])
        inputs = object()
        self._capture(backend, foundry, ShapeKey(size=4), forward, inputs)
        self._capture(backend, foundry, ShapeKey(size=2), forward)

        # One captured forward per shape, no warm-up, no device sync.
        self.assertEqual(forward.call_count, 2)
        backend._device_module.synchronize.assert_not_called()
        self.assertEqual(
            [call["segment_graph_factory"] for call in _FakeSegmentCapture.calls],
            [factory, factory],
        )
        large = backend._outputs[ShapeKey(size=4)]
        small = backend._outputs[ShapeKey(size=2)]
        self.assertEqual(large.shape, (4, 2))
        self.assertEqual(small.shape, (2, 2))
        self.assertEqual(large.data_ptr(), small.data_ptr())
        self.assertTrue(torch.equal(small, torch.full((2, 2), 2.0)))
        self.assertIs(backend._capture_inputs[ShapeKey(size=4)], inputs)

    def test_load_stores_the_restored_graph_and_runs_no_forward(self):
        backend = _make_backend()
        foundry = SimpleNamespace(
            enabled=True,
            capture_one_breakable=mock.Mock(return_value=("GRAPH", "OUTPUT")),
        )
        forward = mock.Mock()
        inputs = object()
        self._capture(backend, foundry, ShapeKey(size=4), forward, inputs)

        forward.assert_not_called()
        self.assertEqual(_FakeSegmentCapture.calls, [])
        self.assertEqual(backend._graphs[ShapeKey(size=4)], "GRAPH")
        self.assertEqual(backend._outputs[ShapeKey(size=4)], "OUTPUT")
        self.assertIs(backend._capture_inputs[ShapeKey(size=4)], inputs)

    def test_adapter_fallback_captures_natively(self):
        """Foundry may run the capture before it falls back; the native capture
        must not reuse the output buffer that abandoned capture allocated."""
        backend = _make_backend()
        abandoned = []

        def capture_one_breakable(*, shape_key, capture):
            capture(segment_graph_factory=mock.Mock())
            abandoned.append(backend._shared_output_buffer)
            return None

        foundry = SimpleNamespace(
            enabled=True, capture_one_breakable=capture_one_breakable
        )
        forward = mock.Mock(side_effect=lambda: torch.ones((4, 2)))
        self._capture(backend, foundry, ShapeKey(size=4), forward)

        # The abandoned capture, then two warm-ups plus the native capture with
        # the default segment graphs.
        self.assertEqual(forward.call_count, 4)
        self.assertEqual(backend._device_module.synchronize.call_count, 2)
        self.assertEqual(len(_FakeSegmentCapture.calls), 2)
        self.assertIsNone(_FakeSegmentCapture.calls[1]["segment_graph_factory"])
        self.assertIsNotNone(abandoned[0])
        self.assertIsNot(backend._shared_output_buffer, abandoned[0])
        self.assertEqual(backend._outputs[ShapeKey(size=4)].shape, (4, 2))


if __name__ == "__main__":
    unittest.main()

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

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeSegmentCapture:
    calls = []

    def __init__(self, **kwargs):
        _FakeSegmentCapture.calls.append(kwargs)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_backend():
    cuda_graph_runner = SimpleNamespace(
        model_runner=SimpleNamespace(),
        device_module=SimpleNamespace(synchronize=mock.Mock()),
        cuda_graph_output_capacity_rows=lambda output: None,
        cuda_graph_output_rows=lambda output: None,
    )
    parallel = SimpleNamespace(tp_group=SimpleNamespace(barrier=mock.Mock()))
    precarve = SimpleNamespace(measure=contextlib.nullcontext, mint=mock.Mock())
    with (
        mock.patch.object(backend_module, "get_parallel", return_value=parallel),
        mock.patch.object(backend_module, "GraphPoolPrecarve", return_value=precarve),
    ):
        return BreakableCudaGraphBackend(cuda_graph_runner)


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

    def test_fallback_does_not_reuse_the_abandoned_output_buffer(self):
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

        # Abandoned capture, two warm-ups, native capture.
        self.assertEqual(forward.call_count, 4)
        self.assertEqual(backend._device_module.synchronize.call_count, 2)
        self.assertEqual(len(_FakeSegmentCapture.calls), 2)
        self.assertIsNone(_FakeSegmentCapture.calls[1]["segment_graph_factory"])
        self.assertIsNotNone(abandoned[0])
        self.assertIsNot(backend._shared_output_buffer, abandoned[0])
        self.assertEqual(backend._outputs[ShapeKey(size=4)].shape, (4, 2))

    def test_later_shapes_run_one_warmup_until_cleanup(self):
        """Subsequent native shapes run one warmup while preserving initial warmup after persisted restores, active profiling, and cleanup."""
        backend = _make_backend()

        # Restoring a persisted shape does not warm up eager state.
        restored = SimpleNamespace(
            enabled=True,
            capture_one_breakable=mock.Mock(return_value=("GRAPH", "OUTPUT")),
        )
        self._capture(backend, restored, ShapeKey(size=8), lambda: None)

        def capture_native(size, rows):
            step = [0]

            def forward():
                step[0] += 1
                return torch.full((rows, 2), float(step[0]))

            self._capture(
                backend, SimpleNamespace(enabled=False), ShapeKey(size=size), forward
            )
            return backend._outputs[ShapeKey(size=size)]

        first_out = capture_native(4, 4)
        second_out = capture_native(2, 2)
        self.assertEqual(first_out.data_ptr(), second_out.data_ptr())
        self.assertTrue(torch.equal(second_out, torch.full((2, 2), 2.0)))

        # Active per-shape profiler keeps two warmups before capture.
        backend._cuda_graph_runner.enable_profile_cuda_graph = True
        backend._cuda_graph_runner._profiler = object()
        profiled_out = capture_native(1, 1)
        self.assertTrue(torch.equal(profiled_out, torch.full((1, 2), 3.0)))

        backend._cuda_graph_runner.enable_profile_cuda_graph = False
        with (
            mock.patch.object(backend_module, "sync_graph_pool_reader_events"),
            mock.patch.object(backend_module, "release_global_graph_memory_pool"),
            mock.patch.object(backend_module, "is_cuda_alike", return_value=False),
        ):
            backend.cleanup()
        recapture_out = capture_native(4, 4)
        self.assertTrue(torch.equal(recapture_out, torch.full((4, 2), 3.0)))


class TestBreakableIsolatedPools(CustomTestCase):
    def setUp(self):
        _FakeSegmentCapture.calls = []
        patcher = mock.patch.object(
            backend_module, "BreakableCUDAGraphCapture", _FakeSegmentCapture
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make_isolated_backend(self):
        with (
            backend_module.envs.SGLANG_ENABLE_BREAKABLE_CUDA_GRAPH_ISOLATED_POOLS.override(
                True
            ),
            mock.patch.object(backend_module, "is_cuda", return_value=True),
        ):
            return _make_backend()

    def test_shared_pool_remains_default(self):
        """Without opt-in, capture uses the shared pool and preserves NCCL state."""
        backend = _make_backend()
        shared = object()
        backend._pool = shared
        active_pool = shared

        def set_pool(pool):
            nonlocal active_pool
            active_pool = pool

        with mock.patch.object(backend_module, "set_graph_pool_id", set_pool):
            _, output = backend._capture_body(
                ShapeKey(size=4),
                forward_fn=lambda: torch.ones((4, 2)),
                warmup_out=torch.ones((4, 2)),
            )

        self.assertIs(_FakeSegmentCapture.calls[0]["pool"], shared)
        self.assertIs(active_pool, shared)
        self.assertTrue(torch.equal(output, torch.ones((4, 2))))

    def test_each_capture_uses_a_private_pool_and_restores_nccl_pool(self):
        """Each bucket captures in its own pool and restores the session pool."""
        backend = self._make_isolated_backend()
        shared, first_private, second_private = object(), object(), object()
        backend._pool = shared
        private_pools = iter((first_private, second_private))
        backend._device_module.graph_pool_handle = lambda: next(private_pools)
        active_pool = shared

        def set_pool(pool):
            nonlocal active_pool
            active_pool = pool

        def forward(size, expected_pool):
            self.assertIs(active_pool, expected_pool)
            return torch.ones((size, 2))

        with mock.patch.object(backend_module, "set_graph_pool_id", set_pool):
            for size, private in ((4, first_private), (2, second_private)):
                _, output = backend._capture_body(
                    ShapeKey(size=size),
                    forward_fn=lambda size=size, private=private: forward(
                        size, private
                    ),
                    warmup_out=torch.ones((size, 2)),
                )
                self.assertIs(active_pool, shared)
                self.assertEqual(output.shape, (size, 2))

        self.assertEqual(
            [call["pool"] for call in _FakeSegmentCapture.calls],
            [first_private, second_private],
        )

    def test_private_pool_restores_nccl_pool_after_capture_error(self):
        """A failed capture must not leave NCCL on the abandoned private pool."""
        backend = self._make_isolated_backend()
        shared, private = object(), object()
        backend._pool = shared
        backend._device_module.graph_pool_handle = lambda: private
        active_pool = shared

        def set_pool(pool):
            nonlocal active_pool
            active_pool = pool

        def forward():
            self.assertIs(active_pool, private)
            raise RuntimeError("capture failed")

        with (
            mock.patch.object(backend_module, "set_graph_pool_id", set_pool),
            self.assertRaisesRegex(RuntimeError, "capture failed"),
        ):
            backend._capture_body(
                ShapeKey(size=4),
                forward_fn=forward,
                warmup_out=torch.ones((4, 2)),
            )

        self.assertIs(active_pool, shared)

    def test_private_pools_are_rejected_off_cuda(self):
        """Unsupported devices reject isolated pools instead of capturing them."""
        with (
            backend_module.envs.SGLANG_ENABLE_BREAKABLE_CUDA_GRAPH_ISOLATED_POOLS.override(
                True
            ),
            mock.patch.object(backend_module, "is_cuda", return_value=False),
            self.assertRaisesRegex(ValueError, "only supported on CUDA"),
        ):
            _make_backend()


if __name__ == "__main__":
    unittest.main()

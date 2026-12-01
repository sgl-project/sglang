"""Unit tests for ``FullCudaGraphBackend.capture_one`` profiling hooks — CPU-only.

These cover the changes from the "cuda graph profile traces" PR that wire the
runner's torch profiler into the capture loop:

  * When profiling is disabled, ``capture_one`` runs exactly two warmups + one
    capture and never touches a profiler (behavior-identical to before the PR).
  * When the runner exposes an active ``_profiler`` (per-bs capture profiling,
    ``--enable-profile-cuda-graph`` + ``SGLANG_GRAPH_BATCH_CAPTURE``),
    ``capture_one`` calls ``profiler.step()`` past the two warmups and once after
    the capture (schedule ``wait=2, warmup=0, active=1``). The captured forward is
    NOT wrapped in a ``record_function``; per-bs trace naming is handled by the
    profiler's ``on_trace_ready`` callback instead.
  * The ``getattr`` guards mean a runner that sets the flag but has no
    ``_profiler`` attribute degrades gracefully (no stepping, no crash).

The real capture path needs CUDA (``torch.cuda.CUDAGraph`` + device graph
context), so those are mocked; the logic under test (call counts, ordering,
profiler stepping) is pure-Python and runs on CPU.
"""

import contextlib
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    full_cuda_graph_backend as full_backend_module,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Sentinel: distinguishes "runner has no _profiler attribute" from
# "_profiler is None" in the test fixtures.
_UNSET = object()


class _FakeGraphCtx:
    """Stand-in for ``device_module.graph(...)`` — a no-op context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_backend(runner):
    """Build a ``FullCudaGraphBackend`` without running ``__init__`` (which would
    touch CUDA), wiring just the attributes ``capture_one`` reads."""
    backend = FullCudaGraphBackend.__new__(FullCudaGraphBackend)
    backend._graphs = {}
    backend._outputs = {}
    backend._capture_inputs = {}
    backend._pool = None
    backend._capture_stream = None
    backend._precarve = SimpleNamespace(
        measure=contextlib.nullcontext, mint=mock.Mock()
    )
    backend._reuse_output_buffer = False
    backend._output_buffer = None
    backend._memory_saver_adapter = None
    backend._cuda_graph_runner = runner
    backend._device_module = runner.device_module
    backend._tp_group = SimpleNamespace(barrier=mock.Mock(name="barrier"))
    return backend


def _make_runner(*, enable_profile, profiler, num_tokens_per_bs=1, mode_name="DECODE"):
    device_module = SimpleNamespace(
        synchronize=mock.Mock(name="synchronize"),
        graph=mock.Mock(name="graph", side_effect=lambda **kw: _FakeGraphCtx()),
    )
    runner = SimpleNamespace(
        device_module=device_module,
        num_tokens_per_bs=num_tokens_per_bs,
        capture_forward_mode=SimpleNamespace(name=mode_name),
        enable_profile_cuda_graph=enable_profile,
    )
    if profiler is not _UNSET:
        runner._profiler = profiler
    return runner


class TestCaptureOneNoProfiling(CustomTestCase):
    def test_capture_inputs_stay_alive_until_graph_reset(self):
        backend = _make_backend(_make_runner(enable_profile=False, profiler=None))
        counts = torch.tensor([64, 64])
        reference = weakref.ref(counts)
        graph = mock.Mock()
        with mock.patch("torch.cuda.CUDAGraph", return_value=graph):
            backend.capture_one(
                ShapeKey(size=64),
                lambda: None,
                capture_inputs=SimpleNamespace(global_num_tokens_gpu=counts),
            )
        del counts
        self.assertIsNotNone(reference())
        graph.reset.side_effect = lambda: self.assertIsNotNone(reference())
        backend.cleanup()
        self.assertIsNone(reference())

    def test_prefill_shapes_share_one_output_storage(self):
        runner = _make_runner(enable_profile=False, profiler=None, mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True

        outputs = iter(
            [
                torch.ones((4, 2)),
                torch.ones((4, 2)),
                torch.ones((4, 2)),
                torch.ones((2, 2)),
                torch.ones((2, 2)),
                torch.ones((2, 2)),
            ]
        )
        with mock.patch("torch.cuda.CUDAGraph", side_effect=["GRAPH4", "GRAPH2"]):
            backend.capture_one(ShapeKey(size=4), lambda: next(outputs))
            backend.capture_one(ShapeKey(size=2), lambda: next(outputs))

        large = backend._outputs[ShapeKey(size=4)]
        small = backend._outputs[ShapeKey(size=2)]
        self.assertEqual(large.shape, (4, 2))
        self.assertEqual(small.shape, (2, 2))
        self.assertEqual(large.data_ptr(), small.data_ptr())
        self.assertEqual(backend._output_buffer.shape, (4, 2))

    def test_prefill_tuple_outputs_share_one_output_storage(self):
        # A model whose forward returns a tuple of row-major tensors shares one
        # buffer per leaf, and a later output that does not match the buffer's
        # structure keeps its own storage without disturbing the shared views.
        runner = _make_runner(enable_profile=False, profiler=None, mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True

        large_out = (torch.ones((4, 2)), torch.ones((4, 3)))
        small_out = (torch.full((2, 2), 2.0), torch.full((2, 3), 3.0))
        plain_out = torch.full((1, 2), 7.0)
        outputs = iter([large_out] * 3 + [small_out] * 3 + [plain_out] * 3)
        with mock.patch("torch.cuda.CUDAGraph", side_effect=["G4", "G2", "G1"]):
            backend.capture_one(ShapeKey(size=4), lambda: next(outputs))
            backend.capture_one(ShapeKey(size=2), lambda: next(outputs))
            backend.capture_one(ShapeKey(size=1), lambda: next(outputs))

        large = backend._outputs[ShapeKey(size=4)]
        small = backend._outputs[ShapeKey(size=2)]
        self.assertIsInstance(large, tuple)
        self.assertIsInstance(small, tuple)
        self.assertEqual([t.shape for t in large], [(4, 2), (4, 3)])
        self.assertEqual([t.shape for t in small], [(2, 2), (2, 3)])
        for large_leaf, small_leaf, buffer_leaf in zip(
            large, small, backend._output_buffer
        ):
            self.assertEqual(large_leaf.data_ptr(), small_leaf.data_ptr())
            self.assertEqual(large_leaf.data_ptr(), buffer_leaf.data_ptr())
        self.assertTrue(torch.equal(small[0], small_out[0]))
        self.assertTrue(torch.equal(small[1], small_out[1]))
        # The plain tensor does not fit a tuple buffer: it is kept as-is and
        # sharing is switched off for the rest of the capture.
        self.assertIs(backend._outputs[ShapeKey(size=1)], plain_out)
        self.assertFalse(backend._reuse_output_buffer)


class _FakeFoundry:
    """Enabled adapter that runs the handed forward once per shape, like SAVE."""

    enabled = True

    def __init__(self):
        self.shape_keys = []

    def capture_one(self, *, shape_key, forward_fn, pool, stream):
        self.shape_keys.append(shape_key)
        return f"G{shape_key.size}", forward_fn()


class TestFoundryCaptureOutputBuffer(CustomTestCase):
    def test_persisted_prefill_shapes_share_one_output_storage(self):
        """Persisted prefill graphs must write into one shared output buffer,
        sized by the first (largest) capture, with no warm-up forward."""
        runner = _make_runner(enable_profile=False, profiler=None, mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True
        foundry = _FakeFoundry()

        small_out = torch.full((2, 2), 2.0)
        forward = mock.Mock(side_effect=[torch.ones((4, 2)), small_out])
        with mock.patch.object(
            full_backend_module, "get_foundry_adapter", return_value=foundry
        ):
            backend.capture_one(ShapeKey(size=4), forward)
            backend.capture_one(ShapeKey(size=2), forward)

        self.assertEqual(forward.call_count, 2)
        self.assertEqual(foundry.shape_keys, [ShapeKey(size=4), ShapeKey(size=2)])
        self.assertEqual(backend._graphs[ShapeKey(size=2)], "G2")
        large = backend._outputs[ShapeKey(size=4)]
        small = backend._outputs[ShapeKey(size=2)]
        self.assertEqual(large.shape, (4, 2))
        self.assertEqual(small.shape, (2, 2))
        self.assertEqual(backend._output_buffer.shape, (4, 2))
        self.assertEqual(large.data_ptr(), small.data_ptr())
        self.assertEqual(large.data_ptr(), backend._output_buffer.data_ptr())
        self.assertTrue(torch.equal(small, small_out))

    def test_adapter_fallback_captures_natively(self):
        runner = _make_runner(enable_profile=False, profiler=None, mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True
        foundry = SimpleNamespace(
            enabled=True, capture_one=mock.Mock(return_value=None)
        )

        forward = mock.Mock(side_effect=lambda: torch.ones((4, 2)))
        with (
            mock.patch.object(
                full_backend_module, "get_foundry_adapter", return_value=foundry
            ),
            mock.patch("torch.cuda.CUDAGraph", return_value="NATIVE"),
        ):
            backend.capture_one(ShapeKey(size=4), forward)

        foundry.capture_one.assert_called_once()
        # Two warm-ups plus the native capture.
        self.assertEqual(forward.call_count, 3)
        self.assertEqual(backend._graphs[ShapeKey(size=4)], "NATIVE")
        self.assertEqual(
            backend._outputs[ShapeKey(size=4)].data_ptr(),
            backend._output_buffer.data_ptr(),
        )


class TestMemorySaverEnv(CustomTestCase):
    def test_every_declared_true_spelling_enables_the_adapter(self):
        """``SGLANG_MEMORY_SAVER_CUDA_GRAPH=yes`` puts the communicators on the
        memory-saver graph path; the graph backend must capture on it too."""
        runner = SimpleNamespace(device_module=object())
        with (
            envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.override("yes"),
            mock.patch.object(
                full_backend_module,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=None),
            ),
            # torch-memory-saver is an optional dependency.
            mock.patch.object(
                full_backend_module.TorchMemorySaverAdapter,
                "create",
                side_effect=lambda enable: SimpleNamespace(enabled=enable),
            ),
        ):
            backend = FullCudaGraphBackend(runner, enable_memory_saver=True)

        self.assertTrue(backend._memory_saver_adapter.enabled)


if __name__ == "__main__":
    unittest.main()

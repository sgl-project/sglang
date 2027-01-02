"""Unit tests for ``FullCudaGraphBackend`` capture and memory-saver wiring (CPU-only)."""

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

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeGraphCtx:
    """Stand-in for ``device_module.graph(...)`` — a no-op context manager."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _make_backend(runner, *, use_symmetric_memory_graph_pool=False, prime=False):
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
    backend._use_symmetric_memory_graph_pool = use_symmetric_memory_graph_pool
    backend._prime_symmetric_memory_graph = prime
    return backend


def _make_runner(*, mode_name="DECODE"):
    device_module = SimpleNamespace(
        synchronize=mock.Mock(name="synchronize"),
        graph=mock.Mock(name="graph", side_effect=lambda **kw: _FakeGraphCtx()),
    )
    return SimpleNamespace(
        device_module=device_module,
        num_tokens_per_bs=1,
        capture_forward_mode=SimpleNamespace(name=mode_name),
        enable_profile_cuda_graph=False,
        _profiler=None,
    )


class TestFullCudaGraphBackendCaptureOne(CustomTestCase):
    def test_capture_inputs_stay_alive_until_graph_reset(self):
        backend = _make_backend(_make_runner())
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

    def test_resets_state_after_disposable_prime(self):
        runner = _make_runner(enable_profile=False, profiler=None)
        backend = _make_backend(
            runner, use_symmetric_memory_graph_pool=True, prime=True
        )
        forward_fn = mock.Mock(return_value=object())
        post_warmup_hook = mock.Mock()

        with (
            mock.patch(
                "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend."
                "defer_symmetric_memory_graph_registration",
                return_value=contextlib.nullcontext(True),
            ),
            mock.patch("torch.cuda.CUDAGraph", return_value="GRAPH"),
        ):
            backend.capture_one(
                ShapeKey(size=4),
                forward_fn,
                post_warmup_hook=post_warmup_hook,
            )

        self.assertEqual(forward_fn.call_count, 4)
        self.assertEqual(post_warmup_hook.call_count, 3)

    def test_prefill_shapes_share_one_output_storage(self):
        runner = _make_runner(mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True

        outputs = iter(
            [
                torch.ones((4, 2)),
                torch.ones((4, 2)),
                torch.ones((4, 2)),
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
        runner = _make_runner(mode_name="EXTEND")
        backend = _make_backend(runner)
        backend._reuse_output_buffer = True

        large_out = (torch.ones((4, 2)), torch.ones((4, 3)))
        small_out = (torch.full((2, 2), 2.0), torch.full((2, 3), 3.0))
        plain_out = torch.full((1, 2), 7.0)
        outputs = iter([large_out] * 3 + [small_out] * 2 + [plain_out] * 2)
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


def _construct_backend(runner, *, reuse_output_buffer=False):
    with (
        mock.patch.object(
            full_backend_module,
            "get_parallel",
            return_value=SimpleNamespace(
                tp_group=SimpleNamespace(barrier=mock.Mock(name="barrier"))
            ),
        ),
        mock.patch.object(
            full_backend_module,
            "GraphPoolPrecarve",
            return_value=SimpleNamespace(
                measure=contextlib.nullcontext, mint=mock.Mock()
            ),
        ),
        mock.patch.object(
            full_backend_module.TorchMemorySaverAdapter,
            "create",
            return_value=None,
        ),
    ):
        return FullCudaGraphBackend(runner, reuse_output_buffer=reuse_output_buffer)


class TestCaptureWarmupPolicy(CustomTestCase):
    def test_reduces_later_warmups_by_default_and_resets_on_cleanup(self):
        """Subsequent uncompiled shapes run one warmup; persisted restores and cleanup preserve the initial two-warmup pass."""
        backend = _construct_backend(_make_runner(), reuse_output_buffer=True)

        # A restored persisted graph must not skip the initial two-warmup pass.
        backend._graphs[ShapeKey(size=8)] = mock.Mock()

        def capture(size, rows):
            step = [0]

            def forward():
                step[0] += 1
                return torch.full((rows, 2), float(step[0]))

            backend.capture_one(ShapeKey(size=size), forward)
            return step[0], backend._outputs[ShapeKey(size=size)]

        with (
            mock.patch.object(
                full_backend_module,
                "get_foundry_adapter",
                return_value=SimpleNamespace(enabled=False),
            ),
            mock.patch.object(
                full_backend_module, "sync_graph_pool_reader_events", mock.Mock()
            ),
            mock.patch.object(
                full_backend_module, "release_global_graph_memory_pool", mock.Mock()
            ),
            mock.patch("torch.cuda.CUDAGraph", side_effect=lambda: mock.Mock()),
        ):
            first_calls, first_out = capture(4, 4)
            second_calls, second_out = capture(2, 2)
            self.assertEqual(first_calls, 3)
            self.assertEqual(second_calls, 2)
            self.assertEqual(first_out.data_ptr(), second_out.data_ptr())
            self.assertTrue(torch.equal(second_out, torch.full((2, 2), 2.0)))

            backend.cleanup()
            recapture_calls, recapture_out = capture(2, 2)
            self.assertEqual(recapture_calls, 3)
            self.assertTrue(torch.equal(recapture_out, torch.full((2, 2), 3.0)))

    def test_compiled_forward_keeps_two_warmups_after_uncompiled_shapes(self):
        """Shapes wrapped by ``prepare_capture_forward(enable_compile=True)`` keep two warmups so the compiled wrapper executes once before capture."""
        backend = _construct_backend(_make_runner())

        def make_counter_fn(tag):
            step = [0]

            def fn():
                step[0] += 1
                return (tag, step[0])

            return fn

        @contextlib.contextmanager
        def fake_patch_model(mod, enable_compile, **kwargs):
            yield make_counter_fn("compiled" if enable_compile else "raw")

        model = SimpleNamespace(forward=None)
        with (
            mock.patch(
                "sglang.srt.compilation.torch_compile_decoration.patch_model",
                side_effect=fake_patch_model,
            ),
            mock.patch.object(
                full_backend_module,
                "get_foundry_adapter",
                return_value=SimpleNamespace(enabled=False),
            ),
            mock.patch("torch.cuda.CUDAGraph", side_effect=lambda: mock.Mock()),
        ):
            for size, compile_shape in (
                (128, False),
                (64, False),
                (32, True),
                (16, False),
            ):
                with backend.prepare_capture_forward(
                    model, enable_compile=compile_shape
                ) as fn:
                    backend.capture_one(ShapeKey(size=size), fn)

        self.assertEqual(backend._outputs[ShapeKey(size=128)], ("raw", 3))
        self.assertEqual(backend._outputs[ShapeKey(size=64)], ("raw", 2))
        self.assertEqual(backend._outputs[ShapeKey(size=32)], ("compiled", 3))
        self.assertEqual(backend._outputs[ShapeKey(size=16)], ("raw", 2))
        self.assertFalse(backend._capturing_compiled_forward)

    def test_per_shape_profiler_keeps_capture_in_active_window(self):
        """Active per-shape profiling keeps two warmups so the capture forward lands on ``wait=2``."""
        phase = [0]
        recorded = []
        runner = _make_runner()
        runner.enable_profile_cuda_graph = True
        runner._profiler = SimpleNamespace(
            step=lambda: phase.__setitem__(0, phase[0] + 1)
        )
        backend = _construct_backend(runner)
        backend._has_warmed_up = True
        output = object()

        def forward():
            if phase[0] == 2:
                recorded.append(output)
            return output

        with (
            mock.patch.object(
                full_backend_module,
                "get_foundry_adapter",
                return_value=SimpleNamespace(enabled=False),
            ),
            mock.patch("torch.cuda.CUDAGraph", return_value=mock.Mock()),
        ):
            backend.capture_one(ShapeKey(size=2), forward)
        self.assertEqual(recorded, [backend._outputs[ShapeKey(size=2)]])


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

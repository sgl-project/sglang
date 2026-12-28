"""Unit tests for NPUCudaGraphBackend capture plumbing."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.graph_runner import npu_cudagraph_backend as mod
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=25, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=25, suite="nightly-test-1-npu-a3", nightly=True)


class _Barrier:
    def __init__(self):
        self.calls = 0

    def barrier(self):
        self.calls += 1


def _new_backend(*, is_draft_worker=False):
    backend = object.__new__(NPUCudaGraphBackend)
    backend._graphs = {}
    backend._outputs = {}
    backend._replayed_graph_keys = set()
    backend._pool = None
    backend._device_module = torch.npu
    backend._device_id = torch.npu.current_device()
    backend._replay_order = None
    backend._capture_stream = None
    backend._memory_saver_adapter = None
    backend._tp_group = _Barrier()
    backend._decode_runner = SimpleNamespace(
        model_runner=SimpleNamespace(is_draft_worker=is_draft_worker),
        capture_forward_mode=ForwardMode.TARGET_VERIFY,
        backend=backend,
    )
    return backend


class TestCaptureSession(CustomTestCase):
    def test_allocates_pool_once_and_clears_stream(self):
        backend = _new_backend()
        stream = torch.npu.Stream()

        with backend.capture_session(stream):
            self.assertIsNotNone(backend._pool)
            self.assertIs(backend._capture_stream, stream)
        self.assertIsNone(backend._capture_stream)
        first_pool = backend._pool

        with backend.capture_session(torch.npu.Stream()):
            pass
        self.assertEqual(backend._pool, first_pool)

    def test_restores_stream_on_error(self):
        backend = _new_backend()
        with self.assertRaises(RuntimeError):
            with backend.capture_session(torch.npu.Stream()):
                raise RuntimeError("boom")
        self.assertIsNone(backend._capture_stream)


class TestPrepareCaptureForward(CustomTestCase):
    def test_yields_plain_forward_without_compile(self):
        model = torch.nn.Linear(4, 4).npu()

        with _new_backend().prepare_capture_forward(model, enable_compile=False) as fn:
            self.assertEqual(fn, model.forward)

    def test_yields_compiled_callable_with_compile(self):
        model = torch.nn.Linear(4, 4).npu()
        x = torch.zeros(2, 4, device="npu")

        with patch.object(mod, "get_compiler_backend", return_value="eager") as backend:
            with _new_backend().prepare_capture_forward(
                model, enable_compile=True
            ) as fn:
                out = fn(x)

        backend.assert_called_once_with("npugraph_ex")
        self.assertEqual(tuple(out.shape), (2, 4))


class TestCaptureProfileContext(CustomTestCase):
    def test_builds_profiler_context(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict("os.environ", {"SGLANG_TORCH_PROFILER_DIR": tmpdir}):
                ctx = _new_backend().capture_profile_context(options=None)

        self.assertTrue(hasattr(ctx, "__enter__"))


class TestCaptureOne(CustomTestCase):
    def test_dspark_target_consumes_draft_pool_output_across_buckets(self):
        target = _new_backend()
        draft = _new_backend(is_draft_worker=True)
        stream = torch.npu.Stream()
        draft._decode_runner.stream = stream
        draft._decode_runner.model_runner.decode_cuda_graph_runner = (
            draft._decode_runner
        )
        inputs = torch.zeros(12, 6, device="npu")

        def propose(bs):
            return (inputs[:bs] * 2) + 1

        def verify(bs):
            return (draft._outputs[(bs,)] * 3) + 2

        with torch.npu.stream(stream), draft.capture_session(stream):
            for bs in (12, 1):
                draft.capture_one((bs,), lambda bs=bs: propose(bs))
        with (
            get_forward().scoped(
                npu_dspark_graph_pair=(
                    draft._decode_runner.model_runner,
                    target._decode_runner.model_runner,
                )
            ),
            torch.npu.stream(stream),
            target.capture_session(stream),
        ):
            for bs in (12, 1):
                target.capture_one((bs,), lambda bs=bs: verify(bs))
        torch.npu.synchronize()
        self.assertEqual(draft._graphs[(1,)].pool(), target._graphs[(12,)].pool())

        for step, bs in enumerate((1, 12, 1, 12), start=1):
            inputs.fill_(step)
            with draft.replay_session():
                draft._graphs[(bs,)].replay()
            with target.replay_session():
                target._graphs[(bs,)].replay()
            expected = torch.full((bs, 6), float(2 * step + 1))
            torch.testing.assert_close(draft._outputs[(bs,)].cpu(), expected)
            torch.testing.assert_close(target._outputs[(bs,)].cpu(), expected * 3 + 2)

    def test_captures_and_stores_graph(self):
        backend = _new_backend()
        static_input = torch.tensor([1.0, 2.0], device="npu")

        def forward_fn():
            return static_input * 2

        shape_key = (2,)
        backend.capture_one(shape_key, forward_fn)

        self.assertIn(shape_key, backend._graphs)
        self.assertIn(shape_key, backend._outputs)
        self.assertEqual(backend._tp_group.calls, 2)
        # The warmup callbacks and the captured forward all wrote the same tensor.
        static_input.copy_(torch.tensor([3.0, 4.0], device="npu"))
        backend._graphs[shape_key].replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            backend._outputs[shape_key].cpu(), torch.tensor([6.0, 8.0])
        )

    def test_graph_saver_captures_replayable_graph(self):
        """The keyword-only saver must capture a graph that replays with fresh inputs."""
        backend = _new_backend()

        def capture(*, cuda_graph, tag, enable_cpu_backup, **kwargs):
            self.assertEqual(tag, mod.GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.assertTrue(enable_cpu_backup)
            return torch.npu.graph(cuda_graph, **kwargs)

        backend._memory_saver_adapter = SimpleNamespace(
            enabled=True, cuda_graph=capture
        )
        static_input = torch.tensor([1.0], device="npu")
        backend.capture_one((1,), lambda: static_input + 1)
        static_input.fill_(3)
        backend._graphs[(1,)].replay()
        torch.npu.synchronize()
        torch.testing.assert_close(backend._outputs[(1,)].cpu(), torch.tensor([4.0]))


if __name__ == "__main__":
    unittest.main()

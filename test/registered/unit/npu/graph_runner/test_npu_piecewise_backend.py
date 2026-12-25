"""Unit tests for sglang.srt.compilation.npu_piecewise_backend.

``torch.npu`` graph capture and replay are mocked, while the piecewise
shape/warmup/debug bookkeeping is asserted.
"""

import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

# ``weak_ref_tensor`` raises at import time on CPU-only machines, so the
# backend's import of ``weak_ref_tensors`` resolves to this fake; the tests
# patch that attribute per case.
_weak_ref_module = types.ModuleType(
    "sglang.srt.model_executor.runner_backend_utils.weak_ref_tensor"
)
_weak_ref_module.weak_ref_tensors = lambda value: value
maybe_stub_modules(modules={_weak_ref_module.__name__: _weak_ref_module})

from sglang.srt.compilation.compilation_config import CompilationConfig  # noqa: E402
from sglang.srt.compilation.compilation_counter import compilation_counter  # noqa: E402
from sglang.srt.compilation.npu_piecewise_backend import (  # noqa: E402
    NPUPiecewiseBackend,
)


class _FakeNPUGraph:
    pass


def _npu_patch():
    return patch.object(
        torch,
        "npu",
        SimpleNamespace(
            NPUGraph=_FakeNPUGraph,
            graph=lambda graph, pool=None: nullcontext(),
            empty_cache=MagicMock(),
        ),
        create=True,
    )


def _entry(**overrides):
    values = dict(
        runnable=None,
        cudagraph=None,
        num_finished_warmup=0,
        input_addresses=None,
        output=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _backend(entry, *, debug=False, first=True, last=True):
    backend = object.__new__(NPUPiecewiseBackend)
    backend.sym_shape_indices = [0]
    backend.concrete_size_entries = {4: entry}
    backend.compiled_graph_for_general_shape = MagicMock(return_value="general-output")
    backend.compile_config = SimpleNamespace(get_enable_debug_mode=lambda: debug)
    backend.is_first_graph = first
    backend.is_last_graph = last
    backend.graph_pool = "graph-pool"
    return backend


class TestInit(CustomTestCase):
    def test_delegates_to_cuda_piecewise_backend(self):
        graph = MagicMock()
        compiled = MagicMock()
        backend = NPUPiecewiseBackend(
            graph=graph,
            compile_config=CompilationConfig(capture_sizes=[4]),
            inductor_config={},
            graph_pool="pool",
            piecewise_compile_index=0,
            total_piecewise_compiles=2,
            sym_shape_indices=[0],
            compiled_graph_for_general_shape=compiled,
            sglang_backend=MagicMock(),
        )

        self.assertIs(backend.graph, graph)
        self.assertIs(backend.compiled_graph_for_general_shape, compiled)
        self.assertEqual(backend.cudagraph_capture_sizes, {4})
        self.assertIn(4, backend.concrete_size_entries)
        self.assertTrue(backend.is_first_graph)
        self.assertFalse(backend.is_last_graph)


class TestUnknownShape(CustomTestCase):
    def test_falls_back_to_general_shape(self):
        entry = _entry()
        backend = _backend(entry)
        self.assertEqual(backend(4, "x"), "general-output")
        backend.compiled_graph_for_general_shape.assert_called_once_with(4, "x")
        self.assertIsNone(entry.cudagraph)


class TestWarmup(CustomTestCase):
    def test_first_call_sets_runnable_and_skips_capture(self):
        entry = _entry(num_finished_warmup=0)
        backend = _backend(entry)
        backend.compiled_graph_for_general_shape.return_value = "general-output"
        self.assertEqual(backend(4), "general-output")
        self.assertIs(entry.runnable, backend.compiled_graph_for_general_shape)
        self.assertEqual(entry.num_finished_warmup, 1)
        self.assertIsNone(entry.cudagraph)


class TestCapture(CustomTestCase):
    def test_capture_sets_graph_and_weak_output(self):
        entry = _entry(runnable=MagicMock(return_value="output"), num_finished_warmup=1)
        backend = _backend(entry, first=True, last=True)
        before = compilation_counter.num_cudagraph_captured
        with (
            _npu_patch(),
            patch(
                "sglang.srt.compilation.npu_piecewise_backend.weak_ref_tensors",
                side_effect=lambda value: ("weak", value),
            ) as weak_ref,
        ):
            result = backend(4)
        # The last graph converts its output to a weak ref before returning.
        self.assertEqual(result, ("weak", "output"))
        self.assertIsInstance(entry.cudagraph, _FakeNPUGraph)
        # Last-graph output is wrapped once inside the capture and again for
        # the cached entry.
        self.assertEqual(entry.output, ("weak", ("weak", "output")))
        self.assertEqual(weak_ref.call_count, 2)
        self.assertEqual(compilation_counter.num_cudagraph_captured, before + 1)

    def test_non_first_graph_suppresses_gc_and_empty_cache(self):
        entry = _entry(runnable=MagicMock(return_value="output"), num_finished_warmup=1)
        backend = _backend(entry, first=False, last=False)
        with (
            _npu_patch(),
            patch(
                "sglang.srt.compilation.npu_piecewise_backend.weak_ref_tensors",
                side_effect=lambda value: ("weak", value),
            ),
            patch("gc.collect") as gc_collect,
            patch("torch.npu.empty_cache") as empty_cache,
        ):
            result = backend(4)
        self.assertEqual(result, "output")
        gc_collect.assert_not_called()
        empty_cache.assert_not_called()
        self.assertIsInstance(entry.cudagraph, _FakeNPUGraph)


class TestReplay(CustomTestCase):
    def test_replay_returns_cached_output(self):
        graph = MagicMock()
        entry = _entry(cudagraph=graph, output="cached-output")
        backend = _backend(entry, debug=False)
        self.assertEqual(backend(4), "cached-output")
        graph.replay.assert_called_once_with()

    def test_debug_mode_accepts_same_input_addresses(self):
        graph = MagicMock()
        tensor = torch.zeros(1)
        entry = _entry(
            cudagraph=graph,
            output="cached-output",
            input_addresses=[tensor.data_ptr()],
        )
        backend = _backend(entry, debug=True)
        self.assertEqual(backend(4, tensor), "cached-output")
        graph.replay.assert_called_once_with()

    def test_debug_mode_rejects_changed_input_addresses(self):
        graph = MagicMock()
        entry = _entry(
            cudagraph=graph,
            output="cached-output",
            input_addresses=[torch.zeros(1).data_ptr()],
        )
        backend = _backend(entry, debug=True)
        with self.assertRaisesRegex(AssertionError, "Input addresses"):
            backend(4, torch.ones(1))
        graph.replay.assert_not_called()


if __name__ == "__main__":
    unittest.main()

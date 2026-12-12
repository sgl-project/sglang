"""Unit tests for XPU ARC all-reduce graph capture guard — no GPU required."""

import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.xpu.graph_runner.arc_allreduce_guard import (
    ARC_LL256_MAX_BYTES,
    arc_allreduce_graph_capture,
    compute_arc_allreduce_pad_sizes,
    record_arc_allreduce,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _is_replay_safe(sizes):
    for bucket in (sizes[0::2], sizes[1::2]):
        if bucket and bucket.count(max(bucket)) < 2:
            return False
    return True


class TestArcAllReduceGuard(CustomTestCase):
    def test_compute_pad_sizes_invariant(self):
        cases = [
            [],
            [8192],
            [8192, 8192],
            [8192, 8192, 8192],
            [8192] * 4,
            [8192] * 64,
            [65536] + [8192] * 10,
            [8192, 65536] + [8192] * 10,
            [65536, 128, 8192],
            [65536, 128, 8192, 128, 8192],
            [2, 2, 2],
            [ARC_LL256_MAX_BYTES],
        ]
        for sizes in cases:
            pads = compute_arc_allreduce_pad_sizes(sizes)
            self.assertLessEqual(len(pads), 3, f"Too many pads for {sizes}: {pads}")
            self.assertTrue(
                _is_replay_safe(sizes + pads),
                f"Result not safe for {sizes} + {pads}",
            )

    def test_zero_overhead_for_homogeneous_multilayer(self):
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 4), [])
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 64), [])
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192] * 65), [])

    def test_exact_pad_counts(self):
        # N=1 -> 3 pads: [step, 8192, step]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192]), [2, 8192, 2])
        # N=2 -> 2 pads: [8192, 8192]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192, 8192]), [8192, 8192])
        # N=3 -> 1 pad: [8192]
        self.assertEqual(compute_arc_allreduce_pad_sizes([8192, 8192, 8192]), [8192])
        # Mixed 1x64KB + 10x8KB (N=11, odd next): [2, 65536]
        self.assertEqual(
            compute_arc_allreduce_pad_sizes([65536] + [8192] * 10), [2, 65536]
        )

    def test_disabled_when_env_not_1(self):
        group = MagicMock()
        t = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "0"}),
            patch("torch.distributed.all_reduce") as mock_ar,
        ):
            with arc_allreduce_graph_capture():
                record_arc_allreduce(group, t)
            mock_ar.assert_not_called()

    def test_flushes_padding_and_ignores_over_1mb(self):
        group = MagicMock()
        small = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        large = MagicMock(
            is_xpu=True, nbytes=ARC_LL256_MAX_BYTES + 2, device=torch.device("cpu")
        )
        recorded_bytes = []

        def fake_ar(tensor, group=None):
            recorded_bytes.append((group, tensor.nbytes))

        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce", side_effect=fake_ar),
        ):
            with arc_allreduce_graph_capture():
                record_arc_allreduce(group, small)
                record_arc_allreduce(group, large)
        self.assertEqual(recorded_bytes, [(group, 2), (group, 8192), (group, 2)])

    def test_exception_skips_flush_and_resets_state(self):
        group = MagicMock()
        small = MagicMock(is_xpu=True, nbytes=8192, device=torch.device("cpu"))
        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce") as mock_ar,
        ):
            with self.assertRaises(RuntimeError):
                with arc_allreduce_graph_capture():
                    record_arc_allreduce(group, small)
                    raise RuntimeError("boom")
            mock_ar.assert_not_called()
            # ContextVar was reset cleanly
            record_arc_allreduce(group, small)
            mock_ar.assert_not_called()


def _import_xpu_piecewise_backend():
    """Import xpu_piecewise_backend, stubbing weak_ref_tensor on CPU-only hosts."""
    try:
        from sglang.srt.compilation import xpu_piecewise_backend
    except (ImportError, NotImplementedError):
        stub = types.ModuleType(
            "sglang.srt.model_executor.runner_backend_utils.weak_ref_tensor"
        )
        stub.weak_ref_tensors = lambda x: x
        sys.modules[stub.__name__] = stub
        from sglang.srt.compilation import xpu_piecewise_backend
    return xpu_piecewise_backend


class TestXPUPiecewiseBackendArcGuardOrdering(CustomTestCase):
    """Regression: padding must flush while the captured output is still alive.

    On the last piecewise graph the output is weak-referenced inside the
    capture, which returns its block to the graph pool. If the ARC guard
    flushed after that, its dummy buffer could reuse the block and the graph
    would zero ``entry.output`` on every replay.
    """

    def _capture(self, is_last_graph: bool):
        mod = _import_xpu_piecewise_backend()
        from sglang.srt.compilation.cuda_piecewise_backend import ConcreteSizeEntry

        events = []
        group = MagicMock()
        output = torch.ones(4)

        def runnable(*args):
            events.append("runnable")
            record_arc_allreduce(
                group, MagicMock(is_xpu=True, nbytes=8192, device=output.device)
            )
            return output

        def fake_weak_ref(x):
            events.append("weak_ref")
            return x

        def fake_all_reduce(tensor, group=None):
            events.append("pad_all_reduce")

        @contextmanager
        def fake_graph(**kwargs):
            events.append("graph_enter")
            yield
            events.append("graph_exit")

        backend = object.__new__(mod.XPUPiecewiseBackend)
        backend.first_run_finished = True
        backend.sym_shape_indices = [0]
        backend.is_first_graph = True
        backend.is_last_graph = is_last_graph
        backend.graph_pool = None
        backend.compile_config = MagicMock()
        backend.compile_config.get_enable_debug_mode.return_value = False
        backend.concrete_size_entries = {
            4: ConcreteSizeEntry(
                runtime_shape=4,
                need_to_compile=False,
                use_cudagraph=True,
                runnable=runnable,
                num_finished_warmup=1,
            )
        }

        with (
            patch.dict(os.environ, {"CCL_SYCL_ALLREDUCE_ARC": "1"}),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
            patch.object(mod, "weak_ref_tensors", side_effect=fake_weak_ref),
            patch.object(mod, "get_pcg_capture_stream", return_value=object()),
            patch.object(mod, "is_in_torch_compile_warmup", return_value=False),
            patch.object(torch.xpu, "graph", fake_graph, create=True),
            patch.object(torch.xpu, "XPUGraph", MagicMock(), create=True),
        ):
            result = backend(4)

        self.assertIs(result, output)
        return events

    def test_last_graph_flushes_padding_before_weak_ref(self):
        events = self._capture(is_last_graph=True)
        # N=1 -> 3 dummy all-reduces, all recorded inside the capture and
        # before the output is weak-referenced.
        self.assertEqual(
            events,
            [
                "graph_enter",
                "runnable",
                "pad_all_reduce",
                "pad_all_reduce",
                "pad_all_reduce",
                "weak_ref",
                "graph_exit",
                "weak_ref",
            ],
        )

    def test_non_last_graph_flushes_padding_inside_capture(self):
        events = self._capture(is_last_graph=False)
        self.assertEqual(
            events,
            [
                "graph_enter",
                "runnable",
                "pad_all_reduce",
                "pad_all_reduce",
                "pad_all_reduce",
                "graph_exit",
                "weak_ref",
            ],
        )


if __name__ == "__main__":
    unittest.main()

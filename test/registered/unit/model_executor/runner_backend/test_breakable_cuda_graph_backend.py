"""CPU coverage for per-shape proxy metadata over shared BCG storage."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as bcg_module,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestBreakableProxyOutput(CustomTestCase):
    def test_capture_shapes_share_storage_but_keep_their_own_proxy_keys(self):
        for debug_eager in (False, True):
            with self.subTest(debug_eager=debug_eager):
                self._capture_two_shapes(debug_eager)

    def _capture_two_shapes(self, debug_eager):
        backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
        backend._cuda_graph_runner = SimpleNamespace(
            cuda_graph_output_capacity_rows=lambda _: 4,
            cuda_graph_output_rows=lambda _: None,
        )
        backend._device_module = SimpleNamespace(synchronize=lambda: None)
        backend._tp_group = SimpleNamespace(barrier=lambda: None)
        backend._precarve = SimpleNamespace(measure=nullcontext, mint=lambda: None)
        backend._hicache_graph_events = None
        backend._pool = None
        backend._capture_stream = None
        backend._segment_capture = None
        backend._debug_eager = debug_eager
        backend._shared_output_buffer = None
        backend._graphs, backend._outputs, backend._capture_inputs = {}, {}, {}

        def forward(rows, keys):
            topk = torch.arange(rows * 2).reshape(rows, 2)
            return PPProxyTensors({"topk_indices": topk}, keys), [
                PPProxyTensors({"topk_indices": topk + 1}, keys),
                None,
            ]

        key1, key2 = ShapeKey(size=2), ShapeKey(size=4)
        with (
            patch.object(bcg_module, "BreakableCUDAGraph"),
            patch.object(
                bcg_module,
                "BreakableCUDAGraphCapture",
                side_effect=lambda **_: nullcontext(),
            ),
            patch.object(bcg_module, "graph_pool_capture_scope", nullcontext),
            patch.object(bcg_module, "eager_on_graph", lambda fn: fn),
        ):
            backend.capture_one(key1, lambda: forward(2, ()))
            buffer = backend._shared_output_buffer
            keys = ("topk_indices",)
            # Exercise both metadata sources by making the last forward differ
            # from warmup. In debug-eager mode only the warmup determines metadata.
            outputs = iter(((), (), keys) if not debug_eager else (keys, keys, ()))
            backend.capture_one(key2, lambda: forward(4, next(outputs)))

        self.assertIs(backend._shared_output_buffer, buffer)
        for key, expected_keys in ((key1, ()), (key2, ("topk_indices",))):
            proxy, nested = backend._outputs[key]
            self.assertEqual(proxy.no_all_gather_keys, expected_keys)
            self.assertEqual(nested[0].no_all_gather_keys, expected_keys)
            self.assertIsNone(nested[1])
            self.assertEqual(proxy["topk_indices"].shape, (key.size, 2))
            self.assertEqual(
                proxy["topk_indices"].data_ptr(), buffer[0]["topk_indices"].data_ptr()
            )
            self.assertEqual(
                nested[0]["topk_indices"].data_ptr(),
                buffer[1][0]["topk_indices"].data_ptr(),
            )
            expected = torch.arange(key.size * 2).reshape(key.size, 2)
            torch.testing.assert_close(proxy["topk_indices"], expected)


if __name__ == "__main__":
    unittest.main()

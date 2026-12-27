"""CPU tests of ``BreakableCudaGraphBackend.capture_one`` with CUDA graph
persistence; segment capture and the device are faked."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed.parallel_state import _recv_buffer, _split_tensor_dict
from sglang.srt.layers.attention.dsa.dsa_metadata_manager import (
    DSAMetadataManagementMixin,
)
from sglang.srt.layers.attention.dsa.utils import shard_q_row_bounds
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as backend_module,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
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

    def test_shard_q_replay_after_replicated_prefill_capture(self):
        """A longer prefix can move this rank's last row past the TP slice."""
        for impl in ("prims_ts", "trtllm"):
            with self.subTest(impl=impl):
                self._check_shard_q_replay(impl)

    def _check_shard_q_replay(self, impl):
        backend = _make_backend()
        dsa = DSAMetadataManagementMixin()
        dsa.dsa_shards_index_k = False
        dsa._prims_ts_prefill_shard_q = impl == "prims_ts"
        dsa._trtllm_prefill_shard_q = impl == "trtllm"
        dsa._is_in_breakable_cuda_graph = is_in_breakable_cuda_graph
        key = ShapeKey(size=4096)

        def bounds_for(prefix):
            return shard_q_row_bounds(
                torch.tensor([prefix + key.size]),
                [key.size],
                key.size,
                parts=2,
                top_k=2048,
                try_even=dsa._trtllm_prefill_shard_q,
            )

        dsa.forward_metadata = SimpleNamespace(shard_q_bounds=bounds_for(0))
        self.assertIsNone(dsa.forward_metadata.shard_q_bounds)

        def forward():
            proxy = PPProxyTensors(
                {
                    "hidden_states": torch.zeros(key.size, 2),
                    "topk_indices": torch.zeros(key.size, 2, dtype=torch.int32),
                }
            )
            if dsa.pp_topk_is_rank_local(ForwardMode.EXTEND):
                proxy.mark_no_all_gather("topk_indices")
            return proxy

        # The cold batch is replicated. Replay refreshes attention metadata
        # but reuses the captured proxy for the same token bucket.
        with backend.replay_session():
            self._capture(backend, SimpleNamespace(enabled=False), key, forward)
            bounds = bounds_for(16384)
            self.assertIsNotNone(bounds)
            self.assertGreater(bounds[1], key.size // 2)
            dsa.forward_metadata = SimpleNamespace(shard_q_bounds=bounds)
            with mock.patch.object(backend._graphs[key], "replay"):
                proxy = backend.replay(key, static_forward_batch=None)

        metadata, _ = _split_tensor_dict(proxy.tensors, proxy.no_all_gather_keys)
        tp = SimpleNamespace(world_size=2, rank_in_group=0)
        received = {k: _recv_buffer(v, tp) for k, v in metadata}
        self.assertEqual(received["topk_indices"].shape, proxy["topk_indices"].shape)
        self.assertEqual(
            received["hidden_states"].numel(), proxy["hidden_states"].numel() // 2
        )

    def test_proxy_send_policy_is_per_shape_with_shared_storage(self):
        for mode in ("native", "debug_eager", "save"):
            with self.subTest(mode=mode):
                self._capture_proxy_shapes(mode)

    def _capture_proxy_shapes(self, mode):
        backend = _make_backend()
        backend._debug_eager = mode == "debug_eager"
        foundry = SimpleNamespace(
            enabled=mode == "save",
            capture_one_breakable=lambda **kwargs: kwargs["capture"](
                segment_graph_factory=mock.Mock()
            ),
        )

        def forward(rows, keys):
            topk = torch.arange(rows * 2).reshape(rows, 2)
            tensors = {"topk_indices": topk, "hidden_states": topk[: rows // 2]}
            return PPProxyTensors(tensors, keys), [
                PPProxyTensors({"topk_indices": topk + 1}, keys),
                None,
            ]

        large, small = ShapeKey(size=4), ShapeKey(size=2)
        keys = ("topk_indices",)
        with mock.patch.object(backend_module, "eager_on_graph", lambda fn: fn):
            self._capture(backend, foundry, large, lambda: forward(4, ()))
            buffer = backend._shared_output_buffer
            captures_before_small = len(_FakeSegmentCapture.calls)

            def small_forward():
                # Debug-eager uses warmup metadata. Native and SAVE use capture.
                capturing = len(_FakeSegmentCapture.calls) > captures_before_small
                use_keys = not capturing if mode == "debug_eager" else capturing
                return forward(2, keys if use_keys else ())

            self._capture(backend, foundry, small, small_forward)

        self.assertIs(backend._shared_output_buffer, buffer)
        for shape, expected_keys in ((large, ()), (small, keys)):
            proxy, nested = backend._outputs[shape]
            self.assertEqual(proxy.no_all_gather_keys, expected_keys)
            self.assertEqual(nested[0].no_all_gather_keys, expected_keys)
            self.assertIsNone(nested[1])
            self.assertEqual(proxy["hidden_states"].shape, (shape.size // 2, 2))
            self.assertEqual(
                proxy["topk_indices"].data_ptr(), buffer[0]["topk_indices"].data_ptr()
            )
            self.assertEqual(
                nested[0]["topk_indices"].data_ptr(),
                buffer[1][0]["topk_indices"].data_ptr(),
            )
            expected = torch.arange(shape.size * 2).reshape(shape.size, 2)
            torch.testing.assert_close(proxy["topk_indices"], expected)
            torch.testing.assert_close(nested[0]["topk_indices"], expected + 1)


if __name__ == "__main__":
    unittest.main()

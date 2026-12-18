# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import contextlib
import unittest
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
    eager_on_graph,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# CI Registration
register_cuda_ci(est_time=20, stage="base-a", runner_config="1-gpu-small")
register_amd_ci(est_time=20, suite="base-a-test-1-gpu-amd-mi35x")


class TestBreakableCudaGraphEmptyCacheBeforeCapture(CustomTestCase):
    """BreakableCUDAGraphCapture(..., empty_cache_before_capture=True) calls
    torch.cuda.empty_cache() right before graph.capture_begin() on the plain
    (non-XPU, no custom segment_capture, no segment_graph_factory) path. A
    capture segment's own pool cannot reuse blocks cached in a different
    pool; capture_one()/_capture_body() in breakable_cuda_graph_backend.py
    set this flag so prefill/decode CUDA-graph capture release that memory
    first. The flag defaults to False and row_bucket_graph_runner.py does
    not set it, so this is opt-in per caller, not a change to every
    BreakableCUDAGraphCapture user. A segment_graph_factory (Foundry's SAVE
    capture) also excludes it, for the same conservative reason as
    segment_capture: see the class's own comment.

    These tests only pin that ordering, scope, and default; they do not
    exercise or claim to reproduce any particular OOM, which needs a real
    multi-GPU launch.
    """

    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA not available")
        cls.device = torch.device("cuda:0")

    def _capture_with_an_eager_break(self, **capture_kwargs):
        """Captures one graph with two segments (an eager break in between),
        tracking the order of empty_cache()/capture_begin() calls."""
        order = []
        real_empty_cache = torch.cuda.empty_cache
        real_capture_begin = torch.cuda.CUDAGraph.capture_begin

        def _tracking_empty_cache():
            order.append("empty_cache")
            real_empty_cache()

        def _tracking_capture_begin(self_graph, *args, **kwargs):
            order.append("capture_begin")
            return real_capture_begin(self_graph, *args, **kwargs)

        @eager_on_graph(enable=True)
        def eager_break(src, out):
            out.copy_(src + 1.0)

        with (
            patch("torch.cuda.empty_cache", side_effect=_tracking_empty_cache),
            patch.object(
                torch.cuda.CUDAGraph, "capture_begin", _tracking_capture_begin
            ),
        ):
            graph = BreakableCUDAGraph()
            stream = torch.cuda.Stream(self.device)
            x = torch.ones(4, device=self.device)
            with BreakableCUDAGraphCapture(
                graph,
                pool=torch.cuda.graph_pool_handle(),
                stream=stream,
                **capture_kwargs,
            ):
                t1 = x + 1.0
                t2 = torch.empty_like(t1)
                eager_break(t1, t2)  # forces begin_next_segment() -> a 2nd segment
                y = t2 * 2.0
            del x, y, t1, t2
        return order

    def test_empty_cache_runs_before_capture_begin_for_every_segment(self):
        order = self._capture_with_an_eager_break(empty_cache_before_capture=True)
        self.assertEqual(
            order,
            ["empty_cache", "capture_begin", "empty_cache", "capture_begin"],
            "with empty_cache_before_capture=True, torch.cuda.empty_cache() "
            "must run before capture_begin() for every segment, not just "
            "the first.",
        )

    def test_empty_cache_not_called_by_default(self):
        order = self._capture_with_an_eager_break()  # empty_cache_before_capture unset
        self.assertNotIn(
            "empty_cache",
            order,
            "empty_cache_before_capture defaults to False: callers other "
            "than capture_one() (e.g. row_bucket_graph_runner.py) must see "
            "no behavior change from this flag's existence.",
        )
        self.assertEqual(order.count("capture_begin"), 2)

    def test_empty_cache_not_called_when_a_custom_segment_capture_is_used(self):
        # The memory saver's pauseable capture (segment_capture=...) drives
        # capture_begin/capture_end itself; the flag must stay scoped to the
        # plain path even when set. This only checks that our call does not
        # also fire on that branch -- it is not a claim that the real
        # memory-saver integration needs no fix of its own; that path is
        # untested here.
        order = []
        real_empty_cache = torch.cuda.empty_cache

        def _tracking_empty_cache():
            order.append("empty_cache")
            real_empty_cache()

        @contextlib.contextmanager
        def fake_segment_capture(cuda_graph, pool, stream, capture_error_mode):
            order.append("segment_capture_entered")
            cuda_graph.capture_begin(pool=pool, capture_error_mode=capture_error_mode)
            try:
                yield
            finally:
                cuda_graph.capture_end()

        with patch("torch.cuda.empty_cache", side_effect=_tracking_empty_cache):
            graph = BreakableCUDAGraph()
            stream = torch.cuda.Stream(self.device)
            x = torch.ones(4, device=self.device)
            with BreakableCUDAGraphCapture(
                graph,
                pool=torch.cuda.graph_pool_handle(),
                stream=stream,
                segment_capture=fake_segment_capture,
                empty_cache_before_capture=True,
            ):
                y = x * 2.0
            del x, y

        self.assertIn(
            "segment_capture_entered",
            order,
            "the fake segment_capture must actually have run, or this test "
            "would pass vacuously even if the plain path were never reached "
            "at all.",
        )
        self.assertNotIn(
            "empty_cache",
            order,
            "empty_cache_before_capture must not fire when a custom "
            "segment_capture is managing capture_begin/capture_end itself, "
            "even when the flag is set to True.",
        )

    def test_empty_cache_not_called_when_a_segment_graph_factory_is_used(self):
        # segment_graph_factory (Foundry's SAVE capture) supplies its own
        # per-segment graph object, but still drives capture_begin/
        # capture_end through this class's own plain path (see
        # _begin_new_segment()): segment_graph_factory only changes how the
        # graph object is built, not the capture_begin dispatch. The flag
        # must not fire there either -- we have not verified that releasing
        # cached blocks here is safe alongside Foundry's own persisted
        # memory layout, so excluding it is the conservative choice, the
        # same reasoning as the segment_capture exclusion above.
        order = []
        real_empty_cache = torch.cuda.empty_cache
        factory_calls = []

        def _tracking_empty_cache():
            order.append("empty_cache")
            real_empty_cache()

        def segment_graph_factory():
            factory_calls.append(1)
            return torch.cuda.CUDAGraph()

        with patch("torch.cuda.empty_cache", side_effect=_tracking_empty_cache):
            graph = BreakableCUDAGraph()
            stream = torch.cuda.Stream(self.device)
            x = torch.ones(4, device=self.device)
            with BreakableCUDAGraphCapture(
                graph,
                pool=torch.cuda.graph_pool_handle(),
                stream=stream,
                segment_graph_factory=segment_graph_factory,
                empty_cache_before_capture=True,
            ):
                y = x * 2.0
            del x, y

        self.assertEqual(
            factory_calls,
            [1],
            "the segment_graph_factory must actually have been used to "
            "build the segment's graph, or this test would pass vacuously "
            "even if the plain capture_begin path were never reached.",
        )
        self.assertNotIn(
            "empty_cache",
            order,
            "empty_cache_before_capture must not fire when a "
            "segment_graph_factory is supplied, even when the flag is set "
            "to True.",
        )


if __name__ == "__main__":
    unittest.main()

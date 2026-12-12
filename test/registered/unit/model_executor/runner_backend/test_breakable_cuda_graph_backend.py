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
"""Unit tests for releasing Breakable CUDA graphs on cleanup — CPU-only.

Recapturing after cleanup needs a GPU; see TestBreakableCudaGraphRecapture in
test/registered/cuda_graph/breakable/test_breakable_cuda_graph.py.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import (
    breakable_cuda_graph_backend as backend_module,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
    DedupedCudaGraph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
)
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.model_executor.runner_utils.pool import (
    get_global_graph_memory_pool,
    get_or_create_global_graph_memory_pool,
    set_global_graph_memory_pool,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Graph:
    """A captured segment graph that records whether it was reset."""

    def __init__(self):
        self.was_reset = False

    def reset(self):
        self.was_reset = True


class TestBreakableCudaGraphRelease(CustomTestCase):
    def tearDown(self):
        set_global_graph_memory_pool(None)

    def test_reset_releases_plain_and_deduped_segments(self):
        """A deduped segment keeps its graph as original_graph, which the dedup
        registry may already have reset and dropped."""
        plain_graph, deduped_graph = _Graph(), _Graph()
        plain = BreakableCUDAGraph()
        plain._segments = [plain_graph]
        deduped = BreakableCUDAGraph(deduped_cuda_graph=object())
        deduped._segments = [
            DedupedCudaGraph(raw_graph=1, original_graph=deduped_graph, registry=None),
            DedupedCudaGraph(raw_graph=2, original_graph=None, registry=None),
        ]

        plain.reset()
        deduped.reset()

        self.assertTrue(plain_graph.was_reset)
        self.assertTrue(deduped_graph.was_reset)
        self.assertEqual(plain._segments, [])
        self.assertEqual(deduped._segments, [])

    def test_cleanup_resets_its_graphs_and_releases_the_pool_on_cuda_like_devices(
        self,
    ):
        """On a frozen heap the graphs would outlive cleanup() and keep the
        pool in use; on other devices cleanup() leaves both as it did."""
        for cuda_like in (True, False):
            with (
                self.subTest(cuda_like=cuda_like),
                mock.patch.object(
                    backend_module, "is_cuda_alike", return_value=cuda_like
                ),
                mock.patch.object(pool, "is_cuda_alike", return_value=cuda_like),
            ):
                set_global_graph_memory_pool(None)
                segment = _Graph()
                graph = BreakableCUDAGraph()
                graph._segments = [segment]
                backend = BreakableCudaGraphBackend.__new__(BreakableCudaGraphBackend)
                backend._graphs = {ShapeKey(size=4): graph}
                backend._outputs = {}
                backend._capture_inputs = {}
                backend._shared_output_buffer = None
                backend._pool = get_or_create_global_graph_memory_pool(
                    SimpleNamespace(graph_pool_handle=lambda: (1, 1)), holder=backend
                )

                backend.cleanup()

                self.assertEqual(segment.was_reset, cuda_like)
                self.assertEqual(get_global_graph_memory_pool() is None, cuda_like)


if __name__ == "__main__":
    unittest.main()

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
"""CPU tests for graph pool ownership and breakable graph cleanup.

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
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
)
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.model_executor.runner_utils.pool import (
    get_global_graph_memory_pool,
    set_global_graph_memory_pool,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBreakableCudaGraphRelease(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.runner = SimpleNamespace(model_runner=None, device_module=mock.Mock())
        enter_scope(self, get_parallel().override(tp_group=mock.Mock()))

    def tearDown(self):
        set_global_graph_memory_pool(None)

    def test_failed_first_warmup_releases_the_pool(self):
        for cls in (FullCudaGraphBackend, BreakableCudaGraphBackend):
            with (
                self.subTest(backend=cls),
                mock.patch.object(pool, "is_cuda_alike", return_value=True),
            ):
                self.runner.device_module.graph_pool_handle.side_effect = [
                    (0, 1),
                    (0, 2),
                ]
                backend = cls(self.runner)
                forward = mock.Mock(side_effect=ValueError("warmup failed"))
                with (
                    self.assertRaisesRegex(ValueError, "warmup failed"),
                    backend.capture_session(object()),
                ):
                    backend.capture_one(ShapeKey(size=4), forward)

                self.assertIsNone(get_global_graph_memory_pool())
                with backend.capture_session(object()):
                    self.assertEqual(backend._pool, (0, 2))

    def test_reset_releases_plain_and_deduped_segments(self):
        """A deduped segment keeps its graph as original_graph, which the dedup
        registry may already have reset and dropped."""
        plain_graph, deduped_graph = mock.Mock(), mock.Mock()
        plain = BreakableCUDAGraph()
        plain._segments = [plain_graph]
        deduped = BreakableCUDAGraph(deduped_cuda_graph=object())
        deduped._segments = [
            DedupedCudaGraph(raw_graph=1, original_graph=deduped_graph, registry=None),
            DedupedCudaGraph(raw_graph=2, original_graph=None, registry=None),
        ]

        plain.reset()
        deduped.reset()

        plain_graph.reset.assert_called_once_with()
        deduped_graph.reset.assert_called_once_with()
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
                segment = mock.Mock()
                graph = BreakableCUDAGraph()
                graph._segments = [segment]
                backend = BreakableCudaGraphBackend(self.runner)
                with backend.capture_session(object()):
                    backend._graphs[ShapeKey(size=4)] = graph
                self.assertIsNotNone(get_global_graph_memory_pool())

                backend.cleanup()

                self.assertEqual(segment.reset.call_count, int(cuda_like))
                self.assertEqual(get_global_graph_memory_pool() is None, cuda_like)


if __name__ == "__main__":
    unittest.main()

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
"""CPU tests for shared graph pool ownership and breakable graph cleanup."""

import gc
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend import breakable_cuda_graph_backend as bcg
from sglang.srt.model_executor.runner_backend.cuda_graph_dedup_mixin import (
    DedupedCudaGraph,
)
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph as raw,
)
from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBreakableCudaGraphRelease(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = Mock()
        self.device.graph_pool_handle.side_effect = [(0, i) for i in range(1, 5)]
        self.runner = SimpleNamespace(model_runner=None, device_module=self.device)
        self.shape = ShapeKey(size=4)
        enter_scope(self, get_parallel().override(tp_group=Mock()))
        enter_scope(
            self,
            get_resources().override(
                graph_memory_pool=None,
                graph_memory_pool_holders=None,
                graph_pool_had_bcg_cleanup=False,
                graph_pool_borrow=None,
            ),
        )
        self.cuda_like = enter_scope(
            self, patch.object(pool, "is_cuda_alike", return_value=True)
        )
        enter_scope(self, patch.object(bcg, "is_cuda_alike", self.cuda_like))

    def capture(self, backend, graph=None):
        # Stand in for the GPU work while exercising the real session and cleanup.
        with backend.capture_session(object()):
            backend._graphs[self.shape] = graph if graph is not None else Mock()
            backend._outputs[self.shape] = None
        return backend._pool

    def test_replay_skips_holders_but_rejects_active_borrow(self):
        holders = MagicMock()
        holders.__bool__.side_effect = AssertionError("checked holders during replay")
        for cls in (FullCudaGraphBackend, bcg.BreakableCudaGraphBackend):
            backend = cls(self.runner)
            graph = Mock()
            self.capture(backend, graph)
            with (
                self.subTest(backend=cls),
                envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.override(True),
                patch.object(pool, "is_cuda", return_value=True),
                get_resources().override(graph_memory_pool_holders=holders),
            ):
                backend.replay(self.shape, None)
                with (
                    pool.graph_pool_user_scope("borrow"),
                    self.assertRaisesRegex(RuntimeError, "already has live user"),
                ):
                    backend.replay(self.shape, None)
                graph.replay.assert_called_once()
            backend.cleanup()

    def test_prefill_flushes_each_shape_only_when_recapturing_in_decode_pool(self):
        self.runner.cuda_graph_output_capacity_rows = lambda out: None
        self.runner.cuda_graph_output_rows = lambda out: None

        def capture_prefill(expected_pool):
            backend = bcg.BreakableCudaGraphBackend(self.runner)
            with backend.capture_session(None):
                self.assertEqual(backend._pool, expected_pool)
                for size in (4, 2):
                    backend.capture_one(ShapeKey(size=size), lambda: None)
            backend.cleanup()

        with (
            patch.object(raw, "get_device_module", return_value=self.device),
            patch.object(raw, "_device_graph_cls", return_value=Mock),
            patch.object(raw, "is_cuda_alike", self.cuda_like),
            patch.object(raw.torch._C, "_host_emptyCache", create=True) as host,
        ):
            decode = FullCudaGraphBackend(self.runner)
            shared = self.capture(decode)
            capture_prefill(shared)
            self.device.empty_cache.assert_not_called()
            host.assert_not_called()
            capture_prefill(shared)
            self.assertEqual(self.device.empty_cache.call_count, 2)
            self.assertEqual(host.call_count, 2)
            decode.cleanup()

            fresh = self.capture(decode)
            self.assertNotEqual(fresh, shared)
            pool.release_global_graph_memory_pool(shared, holder=decode)
            capture_prefill(fresh)
            self.assertEqual(self.device.empty_cache.call_count, 2)
            self.assertEqual(host.call_count, 2)
            decode.cleanup()

    def test_failed_first_warmup_releases_only_the_failed_backend(self):
        decode = FullCudaGraphBackend(self.runner)
        for cls in (FullCudaGraphBackend, bcg.BreakableCudaGraphBackend):
            with self.subTest(backend=cls):
                shared = self.capture(decode)
                backend = cls(self.runner)
                forward = Mock(side_effect=ValueError("warmup failed"))
                with (
                    self.assertRaisesRegex(ValueError, "warmup failed"),
                    backend.capture_session(object()),
                ):
                    backend.capture_one(self.shape, forward)
                self.assertEqual(pool.get_global_graph_memory_pool(), shared)
                decode.cleanup()
                self.assertIsNone(pool.get_global_graph_memory_pool())
                self.assertNotEqual(self.capture(backend), shared)
                backend.cleanup()

    def test_untracked_user_keeps_pool_across_backend_releases(self):
        backend = FullCudaGraphBackend(self.runner)
        shared = self.capture(backend)
        self.assertEqual(
            pool.get_or_create_global_graph_memory_pool(self.device), shared
        )
        for _ in range(2):
            backend.cleanup()
            self.assertIs(backend._cuda_graph_runner, self.runner)
            self.assertEqual(self.capture(backend), shared)

    def test_collection_retires_the_pool_before_the_next_borrow(self):
        old = self.capture(FullCudaGraphBackend(self.runner))
        gc.collect()
        self.assertIsNone(pool.get_global_graph_memory_pool())
        self.assertNotEqual(self.capture(FullCudaGraphBackend(self.runner)), old)

    def test_last_release_retires_only_dynamic_borrows(self):
        decode = FullCudaGraphBackend(self.runner)
        prefill = bcg.BreakableCudaGraphBackend(self.runner)
        for runs in (None, [(4096, 8192)]):
            state = pool.GraphPoolBorrowState(static_runs=runs)
            with (
                self.subTest(static_runs=runs),
                get_resources().override(graph_pool_borrow=state),
                patch.object(pool.torch.cuda, "synchronize"),
                patch.object(pool.torch, "empty"),
            ):
                self.capture(decode)
                self.capture(prefill)
                arena = state.mem_pool = Mock()
                prefill.cleanup()
                self.assertIs(state.mem_pool, arena)
                decode.cleanup()
                self.assertIs(state.mem_pool, None if runs is None else arena)

    def test_reset_handles_already_closed_deduped_segments(self):
        original = Mock()
        graph = bcg.BreakableCUDAGraph(deduped_cuda_graph=object())
        graph._segments = [
            DedupedCudaGraph(raw_graph=1, original_graph=original, registry=None),
            DedupedCudaGraph(raw_graph=2, original_graph=None, registry=None),
        ]
        graph.reset()
        original.reset.assert_called_once_with()
        self.assertFalse(graph._segments)

    def test_cleanup_resets_segments_and_releases_pool_only_on_cuda_like(self):
        for cuda_like in (True, False):
            with self.subTest(cuda_like=cuda_like):
                self.cuda_like.return_value = cuda_like
                segment = Mock()
                graph = bcg.BreakableCUDAGraph()
                graph._segments = [segment]
                backend = bcg.BreakableCudaGraphBackend(self.runner)
                shared = self.capture(backend, graph)
                backend.cleanup()
                self.assertIs(backend._cuda_graph_runner, self.runner)
                self.assertEqual(segment.reset.call_count, int(cuda_like))
                self.assertEqual(graph._segments, [] if cuda_like else [segment])
                self.assertEqual(
                    pool.get_global_graph_memory_pool(), None if cuda_like else shared
                )


if __name__ == "__main__":
    unittest.main()

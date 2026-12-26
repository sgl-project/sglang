"""CPU-only regression tests for CUDA IPC multimodal pool budgeting."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.positional_embeds_transport import PositionalEmbedsTransport
from sglang.srt.multimodal.transport import feature_transport
from sglang.srt.multimodal.transport.cuda_ipc import (
    get_mm_feature_pool_size_per_worker,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestCudaIpcPoolBudget(unittest.TestCase):
    def test_budget_is_not_multiplied_by_tokenizer_workers(self):
        budget = 1_024 * 1024 * 1024
        worker_num = 16

        per_worker = get_mm_feature_pool_size_per_worker(budget, worker_num)

        self.assertEqual(per_worker, 64 * 1024 * 1024)
        self.assertLessEqual(per_worker * worker_num, budget)

    def test_remainder_is_not_overallocated(self):
        self.assertEqual(get_mm_feature_pool_size_per_worker(1_001, 8), 125)
        self.assertLessEqual(get_mm_feature_pool_size_per_worker(1_001, 8) * 8, 1_001)

    def test_rejects_invalid_budget_or_worker_count(self):
        with self.assertRaisesRegex(ValueError, "total_pool_size"):
            get_mm_feature_pool_size_per_worker(0, 1)
        with self.assertRaisesRegex(ValueError, "tokenizer_worker_num"):
            get_mm_feature_pool_size_per_worker(1, 0)


class TestResolvedIpcBudget(CustomTestCase):
    def test_pool_uses_resolved_budget_and_reports_allocated_capacity(self):
        """Late model defaults must reach the lazy pool and its chunking limit."""

        def host_pool(size, *_):
            return SimpleNamespace(
                memory_pool=torch.empty(size, dtype=torch.uint8, device="meta")
            )

        self.enterContext(get_parallel().override(attn_dp_enabled=False, tp_size=1))
        self.enterContext(
            patch.object(
                feature_transport,
                "get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=3),
            )
        )
        self.enterContext(
            patch.object(feature_transport, "MmItemMemoryPool", host_pool)
        )
        self.enterContext(patch.object(feature_transport, "_create_cuda_context"))
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=False
        )
        self.assertEqual(transport.device_feature_budget_bytes(), 0)
        with envs.SGLANG_MM_FEATURE_CACHE_MB.override(17):
            pool = transport.get_cuda_ipc_pool()
        self.assertEqual(pool.memory_pool.nbytes, (17 << 20) // 3)
        self.assertEqual(
            transport.device_feature_budget_bytes(), pool.memory_pool.nbytes
        )


class _RecordingPool:
    def __init__(self):
        self.wrapped = []

    def wrap_tensor(self, tensor, *, use_pool_handle_cache):
        self.wrapped.append(tensor)
        return ("proxy", len(self.wrapped))


class _Processor:
    def __init__(self, transport):
        self._feature_transport = transport

    def get_cuda_ipc_pool(self):
        return self._feature_transport.get_cuda_ipc_pool()


class TestCudaIpcPoolAllocation(CustomTestCase):
    def setUp(self):
        self.pool = _RecordingPool()
        self.allocated_on = []

        def allocate(base_gpu_id):
            self.allocated_on.append(base_gpu_id)
            return self.pool

        patcher = patch.object(
            feature_transport, "_create_cuda_ipc_pool", side_effect=allocate
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.context_created_on = []
        patcher = patch.object(
            feature_transport,
            "_create_cuda_context",
            side_effect=self.context_created_on.append,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_pool_is_allocated_by_the_first_feature_not_at_construction(self):
        """KV sizing reserves the pool as memory allocated after it reads the GPU's
        free memory; a pool that already exists then is charged to the KV cache twice."""
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=3, skip_mm_pool=False
        )
        self.assertEqual(self.allocated_on, [])
        self.assertIsNone(transport.cudaipc_mmfeature_pool)

        features = [SimpleNamespace(is_cuda=True), SimpleNamespace(is_cuda=True)]
        proxies = [transport._wrap_tensor_for_cuda_ipc(f) for f in features]

        self.assertEqual(self.allocated_on, [3])
        self.assertEqual(self.pool.wrapped, features)
        self.assertEqual(proxies, [("proxy", 1), ("proxy", 2)])

    def test_cuda_context_is_created_at_construction_ahead_of_the_pool(self):
        """KV sizing reserves the pool, not the worker's CUDA context:
        the context has to exist when sizing reads the GPU's free memory."""
        MultimodalFeatureTransport("cuda_ipc", base_gpu_id=3, skip_mm_pool=False)
        self.assertEqual(self.context_created_on, [3])
        self.assertEqual(self.allocated_on, [])

    def test_embed_overrides_share_the_pool_they_find_unallocated(self):
        """A tokenizer worker holds one pool: an embedding override sent before any
        feature allocates the processor's pool, not a second one."""
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=False
        )
        self.enterContext(get_parallel().override(nnodes=1, pp_size=1))
        embeds_transport = PositionalEmbedsTransport(0, _Processor(transport))
        self.assertEqual(self.allocated_on, [])

        self.assertIs(embeds_transport._get_pool(), self.pool)
        self.assertIs(transport.get_cuda_ipc_pool(), self.pool)
        self.assertEqual(self.allocated_on, [0])

    def test_processor_built_without_a_pool_never_allocates_one(self):
        transport = MultimodalFeatureTransport(
            "cuda_ipc", base_gpu_id=0, skip_mm_pool=True
        )
        self.assertIsNone(transport.get_cuda_ipc_pool())
        self.assertEqual(self.allocated_on, [])
        self.assertEqual(self.context_created_on, [])


if __name__ == "__main__":
    unittest.main()

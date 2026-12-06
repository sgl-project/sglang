"""Batch execution follows KV storage even when its bookkeeping stays on CPU."""

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_scope,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestScheduleBatchExecutionDevice(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_bookkeeping_device_does_not_override_kv_device(self):
        # Only the KV storage's device declaration is simulated. Both actual
        # bookkeeping constructors allocate on CPU; no accelerator is required.
        for cache_device in ("cpu", "mtia:2", torch.device("cuda:3")):
            with self.subTest(cache_device=cache_device):
                req_pool = ReqToTokenPool(
                    size=2, row_width=8, device="cpu", enable_memory_saver=False
                )
                allocator = TokenToKVPoolAllocator(
                    size=8,
                    dtype=torch.float32,
                    device="cpu",
                    kvcache=SimpleNamespace(device=cache_device),
                    need_sort=False,
                )
                req = Req("req", "", array("q", [1, 2]), SamplingParams())

                batch = ScheduleBatch.init_new(
                    reqs=[req],
                    req_to_token_pool=req_pool,
                    token_to_kv_pool_allocator=allocator,
                    tree_cache=None,
                    model_config=SimpleNamespace(token_id_vocab_size=16),
                    enable_overlap=False,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                )

                self.assertEqual(torch.device(batch.device), torch.device(cache_device))
                self.assertEqual(req_pool.req_to_token.device.type, "cpu")
                self.assertEqual(allocator.free_pages.device.type, "cpu")

    def test_same_device_cuda_declarations_preserve_selection(self):
        # CUDA is a device declaration here. The allocator's actual metadata
        # tensors remain on CPU, and this construction launches no CUDA work.
        for device in ("cuda", "cuda:3", torch.device("cuda:3")):
            with self.subTest(device=device):
                req_pool = SimpleNamespace(device=device)
                allocator = TokenToKVPoolAllocator(
                    size=8,
                    dtype=torch.float32,
                    device="cpu",
                    kvcache=SimpleNamespace(device=device),
                    need_sort=False,
                )
                req = Req("req", "", array("q", [1, 2]), SamplingParams())

                batch = ScheduleBatch.init_new(
                    reqs=[req],
                    req_to_token_pool=req_pool,
                    token_to_kv_pool_allocator=allocator,
                    tree_cache=None,
                    model_config=SimpleNamespace(token_id_vocab_size=16),
                    enable_overlap=False,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                )

                self.assertEqual(batch.device, req_pool.device)
                self.assertEqual(batch.device, allocator.get_kvcache().device)
                self.assertEqual(allocator.free_pages.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()

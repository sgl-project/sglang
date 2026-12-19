"""Batch forward inputs follow the caller's execution device, even when request
bookkeeping stays on CPU."""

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

from sglang.srt.managers.overlap_utils import resolve_forward_inputs
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cpu_pools():
    req_pool = ReqToTokenPool(
        size=2, row_width=8, device="cpu", enable_memory_saver=False
    )
    allocator = TokenToKVPoolAllocator(
        size=8,
        dtype=torch.float32,
        device="cpu",
        kvcache=SimpleNamespace(device="cpu"),
        need_sort=False,
    )
    return req_pool, allocator


def _model_config():
    return SimpleNamespace(
        token_id_vocab_size=16, vocab_size=16, is_encoder_decoder=False
    )


class TestScheduleBatchExecutionDevice(CustomTestCase):
    def setUp(self):
        super().setUp()
        enter_scope(self, published_topology())

    def test_explicit_device_overrides_bookkeeping_device(self):
        # The execution devices are declarations only; no accelerator is needed.
        for device in ("xpu:2", torch.device("cuda:3"), "meta"):
            with self.subTest(device=device):
                req_pool, allocator = _cpu_pools()

                batch = ScheduleBatch.init_new(
                    reqs=[Req("req", "", array("q", [1, 2]), SamplingParams())],
                    req_to_token_pool=req_pool,
                    token_to_kv_pool_allocator=allocator,
                    tree_cache=None,
                    model_config=_model_config(),
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    device=device,
                )

                self.assertEqual(torch.device(batch.device), torch.device(device))
                self.assertEqual(req_pool.req_to_token.device.type, "cpu")

    def test_omitted_device_keeps_request_pool_device(self):
        req_pool, _ = _cpu_pools()

        batch = ScheduleBatch.init_new(
            reqs=[],
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            model_config=_model_config(),
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )

        self.assertEqual(batch.device, req_pool.device)

    def test_forward_inputs_follow_execution_device(self):
        # `meta` stands in for an accelerator: tensors built for the forward pass
        # must land there while the request and slot bookkeeping stays on CPU.
        req_pool, allocator = _cpu_pools()
        cache = RadixCache.create_simulated(page_size=1)
        cache.req_to_token_pool = req_pool
        cache.token_to_kv_pool_allocator = allocator
        req = Req("req", "", array("q", [1, 2, 3]), SamplingParams())
        req.init_next_round_input(cache)
        req.extend_end = 3

        batch = ScheduleBatch.init_new(
            reqs=[req],
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            tree_cache=cache,
            model_config=_model_config(),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            device="meta",
        )
        batch.prepare_for_extend()
        resolve_forward_inputs(batch, None)

        for name in ("input_ids", "seq_lens", "orig_seq_lens", "req_pool_indices"):
            with self.subTest(name=name):
                self.assertEqual(getattr(batch, name).device.type, "meta")
        self.assertEqual(req_pool.req_to_token.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()

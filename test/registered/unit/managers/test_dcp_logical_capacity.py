"""Logical DCP capacities must agree across validation, admission and telemetry."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.mem_cache.allocator.page_interleave import PageInterleavePoolAllocator
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.demand import PrefillWrite
from sglang.srt.mem_cache.kv.layout.mla import MLASubPoolSpec
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope, published_topology
from sglang.test.unified_allocator_fixtures import arena_of, stand_in_views

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

PHYSICAL = 690240
CONTEXT = 1048576


def make_configurator(*, is_hybrid_swa=False, is_draft_worker=False):
    configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
    configurator.is_hybrid_swa = is_hybrid_swa
    configurator.is_draft_worker = is_draft_worker
    configurator.token_to_kv_pool = None
    configurator.use_mla_backend = False
    configurator.model_config = NS(hf_config=NS(architectures=["LlamaForCausalLM"]))
    return configurator


def make_unified_mamba_allocator(*, n_full_tokens, n_mamba_slots):
    full = MLASubPoolSpec(
        name="full",
        layer_num=3,
        kv_lora_rank=6,
        qk_rope_head_dim=2,
        store_dtype=torch.bfloat16,
        grow_direction="down",
    )
    mamba = MambaSubPoolSpec(
        name="mamba",
        layer_num=2,
        conv_state_shapes=((4, 3),),
        conv_dtype=torch.float32,
        temporal_state_shape=(2, 2, 2),
        temporal_dtype=torch.float32,
        grow_direction="up",
    )
    pool = arena_of(
        total_bytes=full.entry_bytes() * n_full_tokens
        + mamba.entry_bytes() * n_mamba_slots,
        sub_pool_specs=[full, mamba],
        device="cpu",
        enable_memory_saver=False,
        page_size=1,
    )
    kvcache = NS(
        full_kv_pool=NS(buf=torch.empty(pool.num_entries("full"))),
        mamba_pool=NS(buf=torch.empty(pool.num_entries("mamba"))),
    )
    return ChainAllocator(
        roles=ChainRoles(owner="full", state="mamba"),
        arena=pool,
        kvcache=kvcache,
        views=stand_in_views(
            ChainRoles(owner="full", state="mamba"), kvcache, kvcache.mamba_pool
        ),
        device="cpu",
        page_size=1,
    )


def make_worker(dcp_size):
    kv = NS(size=PHYSICAL, mem_usage=8.89)
    runner = ModelRunner.__new__(ModelRunner)
    runner.enable_hisparse = False
    runner.server_args = NS(dcp_size=dcp_size)
    runner.kv_loc_space_scale = make_configurator().loc_space_scale
    runner.is_hybrid_swa = False
    runner.max_total_num_tokens = PHYSICAL
    runner.max_running_requests = 64
    runner.token_to_kv_pool = kv
    runner.token_to_kv_pool_allocator = None
    runner.req_to_token_pool = ReqToTokenPool.__new__(ReqToTokenPool)
    runner.req_to_token_pool.size = 96
    runner.req_to_token_pool.req_to_token = torch.empty(0, CONTEXT, dtype=torch.int32)
    runner.req_to_token_pool._aux_cache = None
    runner.forward_stream = None
    return NS(
        model_runner=runner,
        model_config=NS(
            context_len=CONTEXT, hf_config=NS(architectures=["LlamaForCausalLM"])
        ),
        random_seed=0,
        device="cpu",
        dllm_algorithm=None,
    )


class TestDcpLogicalCapacity(CustomTestCase):
    def make_worker(self, dcp_size):
        enter_scope(self, published_topology(tp_size=dcp_size, dcp_size=dcp_size))
        return make_worker(dcp_size)

    def setUp(self):
        for config in (
            patch(
                "sglang.srt.managers.tp_worker.get_schedule",
                return_value=NS(max_prefill_tokens=16384, max_queued_requests=None),
            ),
        ):
            config.start()
            self.addCleanup(config.stop)

    def test_sharded_worker_request_limits(self):
        worker = self.make_worker(1)
        runner = worker.model_runner
        runner.max_total_num_tokens = 64
        allocator = PageInterleavePoolAllocator.__new__(PageInterleavePoolAllocator)
        allocator.shard_size = 3
        runner.token_to_kv_pool_allocator = allocator

        info = TpModelWorker.get_worker_info(worker)

        self.assertEqual(info[0], 64)
        self.assertEqual(info[4], 64 * 3)
        self.assertEqual(info[5], 64 * 3 - 6)

    def test_decision_worker_reserves_one_output_token(self):
        """Decision keeps full context when KV fits and stays schedulable on a fixed pool."""
        from sglang.srt.mem_cache.allocator import (
            PagedTokenToKVPoolAllocator,
            TokenToKVPoolAllocator,
        )
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        worker = self.make_worker(1)
        worker.model_config.hf_config.architectures = ["NemotronForDecision"]
        worker.model_config.context_len = 131_073

        for kv_capacity, page_size, expected in (
            (262_144, 1, (131_073, 131_072)),
            (65_536, 1, (65_536, 65_534)),
            (4_096, 16, (4_096, 4_079)),
            (4_100, 16, (4_100, 4_079)),
        ):
            with self.subTest(kv_capacity=kv_capacity, page_size=page_size):
                allocator_args = dict(
                    size=kv_capacity,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=None,
                    need_sort=False,
                )
                if page_size == 1:
                    allocator = TokenToKVPoolAllocator(**allocator_args)
                else:
                    allocator = PagedTokenToKVPoolAllocator(
                        page_size=page_size, **allocator_args
                    )
                worker.model_runner.max_total_num_tokens = kv_capacity
                worker.model_runner.token_to_kv_pool_allocator = allocator
                info = TpModelWorker.get_worker_info(worker)
                budget = PrefillBudget(
                    allocator,
                    NS(evictable_size=lambda: 0, supports_mamba=lambda: False),
                )
                admitted, _ = budget.check_prefill(
                    extend_input_len=info[5],
                    total_tokens=info[5] + page_size,
                    max_new_tokens=0,
                    input_tokens=info[5],
                    chunk_limit=None,
                )
                self.assertTrue(admitted, "The advertised prompt limit must fit")
                self.assertEqual(info[4:6], expected)
                self.assertTrue(
                    budget.can_allocate_prefill(
                        budget.price(
                            PrefillWrite(
                                extend_input_len=info[5],
                                max_new_tokens=0,
                                chunk_limit=None,
                            )
                        )
                    )
                )

    def test_logical_capacity(self):
        for dcp_size in (1, 2, 8):
            with self.subTest(dcp_size=dcp_size):
                info = TpModelWorker.get_worker_info(self.make_worker(dcp_size))
                self.assertEqual(info[0], PHYSICAL * dcp_size)
                self.assertEqual(info[4], min(CONTEXT, PHYSICAL * dcp_size))

        # Unified Mamba's allocator.size also counts Mamba state bytes, so
        # capacity must come from the configured rows.
        runner = self.make_worker(8).model_runner
        runner.max_total_num_tokens = 64
        runner.token_to_kv_pool_allocator = make_unified_mamba_allocator(
            n_full_tokens=64, n_mamba_slots=8
        )
        self.assertGreater(runner.token_to_kv_pool_allocator.size, 64 * 8)
        self.assertEqual(runner.logical_max_total_num_tokens, 64 * 8)

        # Draft sizes already carry loc_space_scale; SWA never widens.
        runner.kv_loc_space_scale = make_configurator(
            is_draft_worker=True
        ).loc_space_scale
        self.assertEqual(runner.logical_max_total_num_tokens, 64)
        runner.is_hybrid_swa = True
        runner.kv_loc_space_scale = make_configurator(
            is_hybrid_swa=True
        ).loc_space_scale
        runner.full_max_total_num_tokens = 32
        runner.swa_max_total_num_tokens = 16
        self.assertEqual(runner.logical_max_total_num_tokens, 64)
        self.assertEqual(runner.effective_logical_max_total_num_tokens, 32)


if __name__ == "__main__":
    unittest.main()

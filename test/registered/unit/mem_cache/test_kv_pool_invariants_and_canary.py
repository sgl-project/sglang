"""Unit tests for HiCache LayerDoneCounter stream-wait guard, Mamba slot invariants, and MLA kv_canary."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import unittest
from array import array
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.pool_patcher.api import attach_canary_buffers
from sglang.srt.managers.cache_controller import LayerDoneCounter
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import PoolStats
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.managers.scheduler_components.state_check import (
    FailureReporter,
    StateCheckError,
)
from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import (
    MambaPool,
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.observability.scheduler_stage_metrics import (
    SchedulerStageMetricsRecorder,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestKvPoolInvariantsAndCanary(CustomTestCase):
    def test_hicache_delegated_layer_wait_guard(self):
        """Guard #38217: reading a composite inner KV pool before _wait_for_layer raises."""
        with (
            get_context().override_server_args(),
            envs.SGLANG_IS_IN_CI.override(True),
            envs.SGLANG_MAMBA_SSM_DTYPE.override("float32"),
        ):
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=16,
                n_groups=1,
                num_heads=2,
                head_dim=8,
                state_size=4,
                conv_kernel=4,
            )
            mamba = MambaPool(
                size=4,
                spec_state_size=0,
                cache_params=Mamba2CacheParams(shape=shape, layers=[0, 2]),
                mamba_layer_ids=[0, 2],
                device="cpu",
                enable_memory_saver=False,
            )
            qsa = QSATokenToKVPool(
                size=16,
                dtype=torch.float16,
                page_size=4,
                head_num=2,
                head_dim=8,
                full_attention_layer_ids=[1, 3],
                device="cpu",
                mamba_pool=mamba,
                qsa_index_kv_heads=2,
                qsa_index_head_dim=8,
                qsa_compress_ratio=2,
                qsa_token_topk=4,
                num_request_slots=4,
                enable_memory_saver=False,
                enable_kv_cache_copy=False,
            )
            counter = LayerDoneCounter(num_layers=4)
            qsa.register_layer_transfer_counter(counter)
            counter.set_consumer(0)

            with self.assertRaises(RuntimeError):
                qsa.full_kv_pool.get_key_buffer(1)
            qsa._wait_for_layer(3)
            self.assertEqual(qsa.full_kv_pool.get_key_buffer(1).shape[0], 20)
            counter.set_consumer(-1)

    def test_non_radix_mamba_leak_busy_uaf_and_empty_radix_flatten(self):
        """Guard #41451 Mamba slot leak under disabled radix cache and busy-step Mamba UAF."""
        with get_context().override_server_args():
            pool = MHATokenToKVPool(
                size=16,
                page_size=1,
                dtype=torch.float16,
                head_num=2,
                head_dim=8,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            alloc = TokenToKVPoolAllocator(16, torch.float16, "cpu", pool, False)
            mamba_alloc = MambaSlotAllocator(size=4, device="cpu")
            alloc.state = SimpleNamespace(ckpt_pool=None, slots=mamba_alloc)
            rpool = ReqToTokenPool(4, 32, "cpu", False)
            disabled_cache = RadixCache(
                CacheInitParams(True, rpool, alloc, page_size=1)
            )
            self.assertEqual(disabled_cache.all_values_flatten().numel(), 0)

            req = Req(
                "r_mamba", "", array("q", [1, 2, 3]), SamplingParams(max_new_tokens=2)
            )
            slot = mamba_alloc.alloc(1)
            assert slot is not None
            req.kv.mamba_pool_idx = slot

            active_lists = {ListKind.DECODING: [req]}
            checker = SchedulerInvariantChecker(
                page_size=1,
                tree_cache=disabled_cache,
                token_to_kv_pool_allocator=alloc,
                req_to_token_pool=rpool,
                pool_stats_observer=SimpleNamespace(
                    session_held_tokens=lambda: 0,
                    session_held_mamba_slots=lambda: 0,
                ),
                scheduler_stage_metrics=SchedulerStageMetricsRecorder(enabled=False),
                get_request_lists=lambda: active_lists,
                reporter=FailureReporter(),
            )

            mamba_alloc.free(slot)
            with self.assertRaises(StateCheckError):
                checker._check_mamba_slot_invariants()

            _taken = mamba_alloc.alloc(1)
            active_lists.clear()
            ps = PoolStats(
                full_num_used=0,
                full_token_usage=0.0,
                full_available_size=16,
                full_evictable_size=0,
                full_capacity=16,
                is_hybrid_ssm=True,
                mamba_capacity=4,
                mamba_num_used=1,
                mamba_usage=0.25,
                mamba_available_size=mamba_alloc.available_size(),
                mamba_evictable_size=0,
            )
            leak, messages = checker._check_all_pools(ps)
            self.assertTrue(leak)
            self.assertIn("leaked_mamba_pages={2}", "\n".join(messages))

    def test_mha_and_mla_boundary_layer_canary_sources(self):
        """Ensure kv_canary samples both first and last layers and supports MLATokenToKVPool."""
        with get_context().override_server_args():
            cfg = CanaryConfig(
                mode=CanaryMode.RAISE,
                ring_capacity=16,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.PARTIAL,
                enable_write_input_assert=False,
                enable_verify_token_assert=False,
                stats_print_every_n_steps=0,
            )
            mha = MHATokenToKVPool(
                size=16,
                page_size=1,
                dtype=torch.float16,
                head_num=2,
                head_dim=8,
                layer_num=4,
                device="cpu",
                enable_memory_saver=False,
            )
            mha_groups = attach_canary_buffers(
                pool=mha,
                config=cfg,
                device=torch.device("cpu"),
                kv_token_id_vs_position_offset=0,
            )
            self.assertEqual(len(mha_groups[0].real_kv_sources_k), 2)
            self.assertEqual(
                mha_groups[0].real_kv_sources_k[0].tensor.data_ptr(),
                mha.k_buffer[0].data_ptr(),
            )
            self.assertEqual(
                mha_groups[0].real_kv_sources_k[1].tensor.data_ptr(),
                mha.k_buffer[-1].data_ptr(),
            )

            mla = MLATokenToKVPool(
                size=16,
                page_size=1,
                dtype=torch.float16,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                layer_num=4,
                device="cpu",
                enable_memory_saver=False,
            )
            mla_groups = attach_canary_buffers(
                pool=mla,
                config=cfg,
                device=torch.device("cpu"),
                kv_token_id_vs_position_offset=0,
            )
            self.assertEqual(len(mla_groups[0].real_kv_sources_k), 2)
            self.assertFalse(mla_groups[0].has_v_half)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config

from sglang.srt.configs.model_config import ModelConfig, ModelImpl
from sglang.srt.distributed import parallel_state
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestDSparkPrefillCPDraftPool(unittest.TestCase):
    def test_hosted_dense_draft_construction_and_allocation(self):
        for width in (2, 4, 8):
            with self.subTest(cp=width):
                self.check_draft_pool(width)

    def check_draft_pool(self, width):
        hf = Qwen3Config(
            architectures=["Qwen3DSparkModel"],
            num_hidden_layers=1,
            hidden_size=128,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=8,
            max_position_embeddings=32,
            vocab_size=64,
            markov_rank=4,
            markov_head_type="vanilla",
            mask_token_id=63,
            block_size=4,
        )
        draft = ModelConfig.__new__(ModelConfig)
        draft.hf_config = draft.hf_text_config = hf
        draft.head_dim = draft.v_head_dim = hf.head_dim
        draft.is_draft_model = True
        draft.model_impl = ModelImpl.SGLANG
        draft.quantization = None

        full_tp = SimpleNamespace(world_size=width, rank_in_group=0)
        target_attn_tp = SimpleNamespace(world_size=1, rank_in_group=0)
        pp = SimpleNamespace(world_size=1, rank_in_group=0, is_last_rank=True)
        target_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=hf,
                hf_text_config=hf,
                vocab_size=hf.vocab_size,
                linear_attn_registry_result=None,
            ),
            spec_aux_config=SimpleNamespace(draft_model_config=draft),
            spec_algorithm=SpeculativeAlgorithm.DSPARK,
        )
        target = SimpleNamespace(model_runner=target_runner, device="cpu", random_seed=0)
        runner = SimpleNamespace(model_config=draft, device="cpu")

        def build_draft(**kwargs):
            # The projections are real. This test does not execute rotary kernels.
            with patch(
                "sglang.srt.models.dflash.get_rope", return_value=torch.nn.Identity()
            ):
                attention = DFlashAttention(hf, layer_id=0)
            self.assertEqual(get_parallel().tp_size, width)
            self.assertEqual(get_parallel().attn_tp_size, width, "draft construction")
            self.assertIs(get_parallel().attn_tp_group, full_tp)
            self.assertEqual(attention.num_kv_heads, hf.num_key_value_heads // width)
            model = SimpleNamespace(
                attention=attention,
                uses_own_vocab_modules=True,
                sample_from_anchor=True,
                markov_head=None,
            )
            return SimpleNamespace(
                draft_worker=SimpleNamespace(alloc_memory_pool=allocate_pool),
                draft_model=model,
                draft_model_runner=runner,
                resolved_attention_backend="fa3",
            )

        def allocate_pool(**kwargs):
            # Let the real allocator derive the head count from the active topology.
            config = SimpleNamespace(
                model_config=draft,
                device="cpu",
                kv_cache_dtype=torch.float8_e4m3fn,
                kv_cache_dtype_str="fp8_e4m3",
                pool_page_size=1,
                post_capture_kv_active=False,
                kv_shard_rank=None,
                layer_info=SimpleNamespace(
                    num_effective_layers=1, start_layer=0, end_layer=0
                ),
            )
            runner.token_to_kv_pool = KVCacheConfigurator._build_mha_kv_pool(
                config, max_total_num_tokens=4, mha_pool_class=MHATokenToKVPool
            )

            self.assertEqual(get_parallel().tp_size, width)
            self.assertEqual(
                runner.token_to_kv_pool.head_num,
                hf.num_key_value_heads // width,
                "draft KV allocation",
            )
            self.assertEqual(get_parallel().attn_tp_size, width)
            self.assertIs(get_parallel().attn_tp_group, full_tp)

        def assert_target_topology():
            parallel = get_parallel()
            self.assertIs(parallel.tp_group, full_tp)
            self.assertIs(parallel.attn_tp_group, target_attn_tp)
            self.assertIs(parallel.attn_cp_group, full_tp)
            self.assertEqual(
                (parallel.tp_size, parallel.attn_tp_size, parallel.attn_cp_size),
                (width, 1, width),
            )
            self.assertTrue(parallel.enable_prefill_cp)

        with (
            published_topology(
                tp_size=width,
                attn_cp_size=width,
                enable_prefill_cp=True,
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.DISABLED)
                ),
            ) as args,
            get_parallel().override(
                pp_group=pp,
                tp_group=full_tp,
                attn_tp_group=target_attn_tp,
                attn_cp_group=full_tp,
            ),
            patch.object(parallel_state, "_SELF_PP", pp),
            patch.object(
                dspark_worker_v2, "build_draft_tp_worker", side_effect=build_draft
            ),
        ):
            assert_target_topology()
            worker = dspark_worker_v2.DSparkWorkerV2(args, 0, 0, target)
            assert_target_topology()
            worker.alloc_memory_pool()
            pool = runner.token_to_kv_pool
            expected = (worker.draft_model.attention.num_kv_heads, hf.head_dim)
            self.assertEqual(pool.k_buffer[0].shape[1:], expected, "draft K allocation")
            self.assertEqual(pool.v_buffer[0].shape[1:], expected, "draft V allocation")
            assert_target_topology()


if __name__ == "__main__":
    unittest.main()

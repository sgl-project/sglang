import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import memory_pool_npu
from sglang.srt.hardware_backend.npu.attention import dsa_index_k
from sglang.srt.layers.dcp import layout as dcp_layout
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuDcpIndexK(unittest.TestCase):
    @patch.object(kv_cache_configurator, "_is_npu", True)
    @patch.object(
        kv_cache_configurator.KVCacheConfigurator,
        "_resolve_kv_shard",
        lambda self: None,
    )
    def test_kimi_k31_index_k_pool_shards_only_dcp_target(self):
        configurator = kv_cache_configurator.KVCacheConfigurator
        hf_config = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        hf_config.get_text_config = lambda: hf_config
        model_config = SimpleNamespace(
            hf_config=hf_config, linear_attn_registry_result=None
        )
        cases = (
            (1, False, False, {}),
            (2, False, False, {"shard_index_k": True}),
            (2, True, False, {}),
            (2, True, True, {}),
        )
        for dcp_size, is_draft, target_sharded, pool_kwargs in cases:
            kvc = configurator.__new__(configurator)
            kvc.model_config = model_config
            kvc.model = kvc.spec_aux_config = None
            kvc.use_mla_backend = True
            kvc.is_draft_worker = is_draft
            kvc.spec_algorithm = SpeculativeAlgorithm.NONE
            kvc.layer_info = SimpleNamespace(draft_owns_its_depth=False)
            with (
                self.subTest(dcp_size=dcp_size, draft=is_draft, target=target_sharded),
                get_parallel().override(
                    attn_dcp_size=dcp_size, enable_dsa_cache_layer_split=False
                ),
                patch.object(dcp_layout, "_dsa_shards_index_k", target_sharded),
                patch.object(memory_pool_npu, "NPUDSATokenToKVPool") as pool,
            ):
                kvc.__post_init__()
                self.assertEqual(
                    dcp_layout._dsa_shards_index_k, target_sharded or bool(pool_kwargs)
                )
                pool_class = kvc._hybrid_full_attention_pool_class(
                    mha_pool_class=object, mla_pool_class=object, dsa_pool_class=object
                )
                pool_class(size=256)
                pool.assert_called_once_with(size=256, **pool_kwargs)

    def test_verify_preserves_fp32_scores_and_each_query_frontier(self):
        seq_lens = torch.tensor([1, 2], dtype=torch.int32)
        local_indices = torch.tensor([[[0, 1]], [[1, 0]]], dtype=torch.int32)
        # All valid scores would round to 1.0 in FP16 or BF16.
        local_scores = torch.tensor([[[1.0002, 2.0]], [[1.0004, 1.0003]]])
        peer_scores = torch.tensor([[1.0001, 0.0]] * 2)
        peer_indices = torch.tensor([[0, 1]] * 2, dtype=torch.int32)
        peer_candidates = torch.stack(
            (peer_scores.view(torch.int32), peer_indices), dim=1
        )

        def all_gather(local, dim):
            expected = torch.tensor([[1.0002, -torch.inf], [1.0004, 1.0003]])
            self.assertTrue(torch.equal(local[:, 0].view(torch.float32), expected))
            return torch.cat((peer_candidates, local), dim=dim)

        group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=all_gather)
        scored_indexer = Mock(return_value=(local_indices, local_scores))
        with patch.dict(
            "sys.modules",
            {
                "sgl_kernel_npu.operators.indexer": SimpleNamespace(
                    lightning_indexer_v2=scored_indexer
                )
            },
        ):
            result = dsa_index_k.score_sharded_index_k(
                torch.zeros((2, 1, 128), dtype=torch.bfloat16),
                torch.zeros((1, 4, 1, 128), dtype=torch.bfloat16),
                torch.zeros((2, 1), dtype=torch.bfloat16),
                2,
                seq_lens,
                torch.zeros((2, 1), dtype=torch.int32),
                group,
            )
        self.assertEqual(result.tolist(), [[4, 0], [5, 4]])
        kwargs = scored_indexer.call_args.kwargs
        self.assertIs(kwargs["seqused_k"], seq_lens)
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

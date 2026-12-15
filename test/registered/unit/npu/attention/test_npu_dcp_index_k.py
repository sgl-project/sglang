import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import disaggregation, memory_pool_npu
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
        hf_config = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        hf_config.get_text_config = lambda: hf_config
        kvc = object.__new__(kv_cache_configurator.KVCacheConfigurator)
        kvc.model_config = SimpleNamespace(
            hf_config=hf_config, linear_attn_registry_result=None
        )
        kvc.model = kvc.spec_aux_config = None
        kvc.use_mla_backend = True
        kvc.spec_algorithm = SpeculativeAlgorithm.NONE
        kvc.layer_info = SimpleNamespace(draft_owns_its_depth=False)

        pool_types = dict(
            mha_pool_class=object, mla_pool_class=object, dsa_pool_class=object
        )
        for dcp_size, is_draft in ((1, False), (2, False), (2, True)):
            kvc.is_draft_worker = is_draft
            kwargs = (
                {"shard_index_k": dcp_size > 1, "pd_index_k_with_kv": True}
                if not is_draft
                else {}
            )
            with (
                self.subTest(dcp_size=dcp_size, draft=is_draft),
                get_parallel().override(
                    attn_dcp_size=dcp_size, enable_dsa_cache_layer_split=False
                ),
                # The draft may share the process after the target enabled sharding.
                patch.object(dcp_layout, "_dsa_shards_index_k", is_draft),
                patch.object(memory_pool_npu, "NPUDSATokenToKVPool") as pool,
            ):
                kvc.__post_init__()
                self.assertEqual(dcp_layout.dsa_shards_index_k(), dcp_size > 1)
                kvc._hybrid_full_attention_pool_class(**pool_types)()
                pool.assert_called_once_with(**kwargs)

    def test_sharded_index_k_pool_uses_rank_local_slots(self):
        with get_parallel().override(attn_dcp_size=2, attn_dcp_rank=1):
            pool = memory_pool_npu.NPUDSATokenToKVPool(
                size=256,
                page_size=128,
                kv_lora_rank=512,
                dtype=torch.bfloat16,
                qk_rope_head_dim=64,
                layer_num=2,
                device="cpu",
                index_head_dim=128,
                enable_memory_saver=False,
                skip_topk_layers=[False, True],
                shard_index_k=True,
                pd_index_k_with_kv=True,
            )
        self.assertEqual(pool.index_k_buffer.shape, (1, 3, 128, 1, 128))
        ptrs, _, item_lens = pool.get_contiguous_buf_infos()
        self.assertEqual(ptrs[-1], pool.index_k_buffer[0].data_ptr())
        self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1, 0])
        self.assertEqual(item_lens[-1], pool.index_k_buffer[0, 0].nbytes)
        register_state = Mock()
        disaggregation.register_npu_indexer_state(register_state, pool, None, 2)
        register_state.assert_not_called()

        buffer = pool.index_k_buffer.fill_(-1)
        # Global slots 511, 513 and 515 are rank 1's rows 255, 256 and 257.
        buffer[0].flatten(0, 1)[255:258].fill_(2)
        expected = buffer.clone()
        indices = torch.arange(510, 516)
        saved = pool._get_index_cache_cpu_copy(indices)
        torch.testing.assert_close(saved[0][0][0], expected[0].flatten(0, 1)[255:258])
        buffer.fill_(-1)
        pool._load_index_cache_cpu_copy(saved, indices)
        torch.testing.assert_close(buffer, expected)

    def test_prefill_interleaves_rank_rows_before_building_paged_keys(self):
        pages, block_table = dsa_index_k.plan_index_k_prefill_gather(
            torch.tensor([[2, 0], [3, 0]]), torch.tensor([11, 3]), 4, 2
        )
        self.assertEqual(pages.tolist(), [2, 0, 3])
        self.assertEqual(block_table.tolist(), [[0, 1, 2, 0], [4, 0, 0, 0]])
        local_keys = torch.tensor(
            [[8, 10, 12, 14], [-1, -1, -1, -1], [0, 2, 4, 6], [16, 18, 20, 22]]
        ).reshape(4, 4, 1, 1)
        peer_keys = torch.arange(1, 24, 2).reshape(3, 4, 1, 1)
        group = SimpleNamespace(
            all_gather=lambda rows, dim: torch.cat((rows, peer_keys), dim=dim)
        )
        gathered = dsa_index_k.gather_index_k_prefill(local_keys, pages, group)
        self.assertEqual(gathered.shape, (6, 4, 1, 1))
        self.assertEqual(gathered.flatten().tolist(), list(range(24)))

    def test_verify_preserves_fp32_scores_and_each_query_frontier(self):
        seq_lens = torch.tensor([1, 2], dtype=torch.int32)
        local_indices = torch.tensor([[[0, 1]], [[1, 0]]], dtype=torch.int32)
        # All valid scores would round to 1.0 in FP16 or BF16.
        local_scores = torch.tensor([[[1.0002, 2.0]], [[1.0004, 1.0003]]])
        peer_scores = torch.tensor([[1.0001, 0.0]] * 2)
        peer_indices = torch.tensor([[0, 2]] * 2, dtype=torch.int32)
        peer_candidates = torch.stack(
            (peer_scores.view(torch.int32), peer_indices), dim=1
        )

        def all_gather(local, dim):
            expected = torch.tensor([[1.0002, -torch.inf], [1.0004, 1.0003]])
            self.assertTrue(torch.equal(local[:, 0].view(torch.float32), expected))
            return torch.cat((peer_candidates, local), dim=dim)

        group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=all_gather)
        scored_indexer = Mock(return_value=(local_indices, local_scores))
        indexer_ops = SimpleNamespace(lightning_indexer_v2=scored_indexer)
        with patch.dict(
            "sys.modules", {"sgl_kernel_npu.operators.indexer": indexer_ops}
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
        self.assertEqual(result.tolist(), [[1, 0], [3, 1]])
        kwargs = scored_indexer.call_args.kwargs
        self.assertIs(kwargs["seqused_k"], seq_lens)
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import disaggregation
from sglang.srt.hardware_backend.npu.attention import dsa_index_k
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuDcpIndexK(unittest.TestCase):
    @patch.object(kv_cache_configurator, "_is_npu", True)
    def _pool(self, dcp_size, *, rank=0, is_draft=False):
        hf_config = SimpleNamespace(
            architectures=["KimiK31ForConditionalGeneration"], index_topk=2048
        )
        kvc = object.__new__(kv_cache_configurator.KVCacheConfigurator)
        kvc.model_config = SimpleNamespace(hf_config=hf_config)
        kvc.use_mla_backend = True
        kvc.is_draft_worker = is_draft
        with get_parallel().override(
            attn_dcp_size=dcp_size,
            attn_dcp_rank=rank,
            enable_dsa_cache_layer_split=False,
        ):
            pool_class = kvc._hybrid_full_attention_pool_class(
                mha_pool_class=object, mla_pool_class=object, dsa_pool_class=object
            )
            return pool_class(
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
            )

    def test_kimi_k31_target_pool_follows_mla_kv_layout(self):
        # P1 and D2 register the same buffers, but only D2 shards Index-K.
        for dcp_size in (1, 2):
            pool = self._pool(dcp_size)
            self.assertEqual(pool.shard_index_k, dcp_size == 2)
            ptrs, _, item_lens = pool.get_contiguous_buf_infos()
            self.assertEqual(ptrs[-1], pool.index_k_buffer[0].data_ptr())
            self.assertEqual(pool.get_kv_layer_ids(), [0, 1, 0, 1, 0])
            self.assertEqual(item_lens[-1], pool.index_k_buffer[0, 0].nbytes)
            register_state = Mock()
            disaggregation.register_npu_indexer_state(register_state, pool, None, 2)
            register_state.assert_not_called()

        draft = self._pool(2, is_draft=True)
        self.assertFalse(draft.shard_index_k)
        self.assertFalse(draft.pd_index_k_with_kv)

    def test_sharded_index_k_pool_uses_rank_local_slots(self):
        pool = self._pool(2, rank=1)
        self.assertEqual(pool.index_k_buffer.shape, (1, 3, 128, 1, 128))
        buffer = pool.index_k_buffer.fill_(-1)
        # Rank 1 owns slots 515 and 511, in that order. Slot 512 belongs to rank 0.
        indices = torch.tensor([515, 512, 511])
        rows = buffer[0].flatten(0, 1)
        rows[257].fill_(2)
        rows[255].fill_(1)
        expected = buffer.clone()
        saved = pool._get_index_cache_cpu_copy(indices)
        torch.testing.assert_close(saved[0][0][0], rows[[257, 255]])
        buffer.fill_(-1)
        pool._load_index_cache_cpu_copy(saved, indices)
        torch.testing.assert_close(buffer, expected)

    def test_prefill_plan_skips_empty_requests_and_counts_full_cycles(self):
        pages, table = dsa_index_k.plan_index_k_prefill_gather(
            torch.tensor([[0, 0], [2, 5], [3, 0]]), torch.tensor([0, 11, 3]), 4, 2
        )
        self.assertEqual(pages.tolist(), [2, 5, 3])
        # The 11-token request uses three pages but occupies two full DCP cycles.
        self.assertEqual(table.tolist(), [[0, 0, 0, 0], [0, 1, 2, 0], [4, 0, 0, 0]])

    def test_verify_restores_each_dcp_rank_after_overlapping_tp_slices(self):
        parallel = SimpleNamespace(attn_tp_size=16, attn_dcp_size=2)
        rows = torch.arange(20)
        plans, parts = [], []
        with patch.object(dsa_index_k, "get_parallel", return_value=parallel):
            for rank in range(16):
                parallel.attn_tp_rank = rank
                parallel.attn_dcp_rank = rank % 2
                plan = dsa_index_k.DcpVerify((None, None, None), len(rows), "cpu")
                plans.append(plan)
                # Encode row and DCP owner to catch cross-rank mixups.
                parts.append(rows[plan.part] * 2 + rank % 2)
            small = dsa_index_k.DcpVerify((None, None, None), 5, "cpu")
            self.assertIsNone(small.part)

        self.assertEqual({part.numel() for part in parts}, {3})
        gathered = torch.cat(parts)
        for rank, plan in enumerate(plans):
            restored = gathered.index_select(0, plan.restore)
            torch.testing.assert_close(restored, rows * 2 + rank % 2)

    def test_verify_preserves_fp32_scores_and_each_query_frontier(self):
        for arch35 in (False, True):
            with (
                self.subTest(arch35=arch35),
                patch.object(dsa_index_k, "is_npu_arch35", return_value=arch35),
            ):
                self._check_verify(arch35)

    def _check_verify(self, arch35):
        # Rank 1's local index 4 (global token 9) is visible only to query 2.
        seq_lens = torch.tensor([4, 5], dtype=torch.int32)
        local_indices = torch.tensor([[[3, 4]], [[4, 3]]], dtype=torch.int32)
        # The competing scores near 1.0 would tie in FP16 or BF16.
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
        metadata = Mock()
        indexer_ops = SimpleNamespace(
            lightning_indexer_v2=scored_indexer, lightning_indexer_v2_metadata=metadata
        )
        with patch.dict(
            "sys.modules", {"sgl_kernel_npu.operators.indexer": indexer_ops}
        ):
            result = dsa_index_k.score_sharded_index_k(
                torch.zeros((2, 32, 128), dtype=torch.bfloat16),
                torch.zeros((3, 4, 1, 128), dtype=torch.bfloat16),
                torch.zeros((2, 32), dtype=torch.bfloat16),
                2,
                seq_lens,
                torch.tensor([[1, 2], [1, 2]], dtype=torch.int32),
                group,
            )
        self.assertEqual(result.tolist(), [[7, 0], [9, 7]])
        kwargs = scored_indexer.call_args.kwargs
        self.assertIs(kwargs["seqused_k"], seq_lens)
        self.assertEqual(kwargs["cu_seqlens_q"].tolist(), [0, 1, 2])
        self.assertEqual(kwargs["return_value"], 1)
        if arch35:
            metadata.assert_called_once_with(
                32,
                1,
                128,
                2,
                batch_size=2,
                cu_seqlens_q=kwargs["cu_seqlens_q"],
                seqused_k=seq_lens,
                layout_q="TND",
                layout_k="PA_BBND",
            )
            self.assertIs(kwargs["metadata"], metadata.return_value)
        else:
            metadata.assert_not_called()
            self.assertNotIn("metadata", kwargs)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import disaggregation
from sglang.srt.hardware_backend.npu.attention import dsa_index_k
from sglang.srt.mem_cache import kv_cache_configurator
from sglang.srt.model_executor import model_runner
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.pool_configurator_fixtures import make_model_runner

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestNpuDcpIndexK(unittest.TestCase):
    @patch.object(kv_cache_configurator, "_is_npu", True)
    def _pool(
        self, dcp_size, *, rank=0, is_draft=False, indexer_dtype=None, role="null"
    ):
        runner = make_model_runner(
            self,
            num_layers=2,
            page_size=128,
            use_mla_backend=True,
            disaggregation_mode=role,
        )
        runner.pp_group.world_size = runner.pp_size
        runner.device = "cpu"
        runner.kv_cache_dtype = torch.bfloat16
        runner.is_draft_worker = is_draft
        hf_config = runner.model_config.hf_config
        hf_config.architectures = ["KimiK31ForConditionalGeneration"]
        hf_config.index_topk = 2048
        hf_config.index_head_dim = 128
        hf_config.indexer_types = ["full", "shared"]
        with (
            get_model().override(indexer_kv_cache_dtype=indexer_dtype),
            get_parallel().override(
                attn_dcp_size=dcp_size,
                attn_dcp_rank=rank,
                enable_dsa_cache_layer_split=False,
            ),
            patch.object(model_runner, "is_post_capture_kv_active", return_value=False),
        ):
            model_runner.ModelRunner.init_kv_cache_configurator(runner)
            cfg = runner.kv_cache_configurator
            cfg.mambaish_config = SimpleNamespace(full_attention_layer_ids=[0, 1])
            return cfg._build_hybrid_linear_kv_pool(
                max_total_num_tokens=256,
                req_to_token_pool=None,
                state_pool=None,
                mha_pool_class=object,
                mla_pool_class=object,
                dsa_pool_class=object,
            ).full_kv_pool

    def test_hybrid_pool_indexer_dtype(self):
        for recipe, dtype, width, scale_dtype, scales_per_token in (
            (None, torch.bfloat16, 128, None, 0),
            ("int8", torch.int8, 128, torch.float16, 1),
            ("fp8_e4m3", torch.float8_e4m3fn, 128, torch.float32, 1),
            ("mxfp8", torch.float8_e4m3fn, 128, torch.uint8, 4),
            ("fp4_e2m1", torch.uint8, 64, torch.uint8, 4),
        ):
            with self.subTest(recipe=recipe):
                if recipe == "fp4_e2m1" and not hasattr(torch, "float4_e2m1fn_x2"):
                    self.skipTest("MXFP4 requires torch.float4_e2m1fn_x2")
                pool = self._pool(1, indexer_dtype=recipe)
                self.assertEqual(pool.k_buffer.dtype, torch.bfloat16)
                self.assertEqual(pool.index_k_buffer.dtype, dtype)
                self.assertEqual(pool.index_k_buffer.shape[-1], width)
                if scale_dtype is None:
                    self.assertIsNone(pool.index_k_scale_buffer)
                else:
                    scales = pool.index_k_scale_buffer[0, 0, 0]
                    self.assertEqual(scales.dtype, scale_dtype)
                    self.assertEqual(scales.numel(), scales_per_token)

    def test_quantized_index_k_rejects_layouts_missing_scales(self):
        for dcp, role in ((2, "null"), (1, "prefill"), (1, "decode")):
            with (
                self.subTest(dcp=dcp, role=role),
                self.assertRaisesRegex(ValueError, "indexer scales"),
            ):
                self._pool(dcp, role=role, indexer_dtype="int8")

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

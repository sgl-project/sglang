"""Unit tests for NPU fused QSA KV FP4 fake-quant, indexer prep, and slot mapping (#55405)."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuQsaFusedPrep(unittest.TestCase):
    def test_use_fused_compress_gates_on_actual_source_key_dtype(self):
        """Regression test: FP16 source keys must not enter BF16 NPU fused compression."""
        from sglang.srt.layers.attention.qsa import qsa_indexer as idx_mod

        indexer = idx_mod.QSAIndexer.__new__(idx_mod.QSAIndexer)
        torch.nn.Module.__init__(indexer)
        indexer.layer_id = 0
        indexer.index_head_dim = 128

        bf16_pool_buf = torch.zeros(16, 1, 128, dtype=torch.bfloat16)
        pool = SimpleNamespace(
            index_state_dtype=torch.bfloat16,
            qsa_rope_position_buffer=torch.zeros(16, 3, dtype=torch.int32),
            get_qsa_key_state_buffer=lambda lid: bf16_pool_buf,
        )
        fp16_source_keys = torch.zeros(8, 1, 128, dtype=torch.float16)
        bf16_source_keys = torch.zeros(8, 1, 128, dtype=torch.bfloat16)

        with (
            patch.object(idx_mod, "_is_npu", True),
            patch.object(
                idx_mod.QSAIndexer, "_use_fused_prep", return_value=True
            ) as mock_prep,
        ):
            self.assertFalse(
                indexer._use_fused_compress(pool, source_keys=fp16_source_keys)
            )
            mock_prep.assert_not_called()

            self.assertTrue(
                indexer._use_fused_compress(pool, source_keys=bf16_source_keys)
            )
            mock_prep.assert_called_once_with(bf16_source_keys, pool)

            # Default source_keys=None reads the pool's pending ring buffer.
            mock_prep.reset_mock()
            self.assertTrue(indexer._use_fused_compress(pool))
            mock_prep.assert_called_once_with(bf16_pool_buf, pool)

    def test_fp4_fake_quant_npu_delegates_and_falls_back(self):
        from sglang.kernels.ops.quantization import fp4_fake_quant as fq_mod

        fake_npu_x = MagicMock()
        fake_npu_x.device = SimpleNamespace(type="npu", index=0)
        fake_npu_x.dtype = torch.bfloat16
        fake_npu_x.ndim = 2
        fake_npu_x.shape = (4, 32)

        expected = torch.ones((4, 32), dtype=torch.bfloat16)
        fake_single = MagicMock(return_value=expected)
        fake_pair = MagicMock(return_value=(expected, expected))

        with (
            patch.object(fq_mod, "_npu_fake_quant_compressed_kv", fake_single),
            patch.object(fq_mod, "_npu_fake_quant_compressed_kv_pair", fake_pair),
        ):
            out = fq_mod.fake_quant_compressed_kv(fake_npu_x)
            self.assertIs(out, expected)
            fake_single.assert_called_once_with(fake_npu_x)

            out_k, out_v = fq_mod.fake_quant_compressed_kv_pair(
                fake_npu_x, fake_npu_x
            )
            self.assertIs(out_k, expected)
            self.assertIs(out_v, expected)
            fake_pair.assert_called_once_with(fake_npu_x, fake_npu_x)

            # CPU tensor cleanly falls back to pure-torch implementation.
            fake_single.reset_mock()
            cpu_x = torch.randn(4, 32, dtype=torch.bfloat16)
            cpu_out = fq_mod.fake_quant_compressed_kv(cpu_x)
            fake_single.assert_not_called()
            self.assertEqual(cpu_out.shape, cpu_x.shape)

    def test_qsa_logical_to_physical_delegates_to_npu_kernel(self):
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_mod

        fake_indices = MagicMock()
        fake_indices.device = SimpleNamespace(type="npu", index=0)
        fake_indices.shape = (2, 8)
        seq_ids = torch.tensor([0, 1], dtype=torch.int32)
        seq_lens = torch.tensor([16, 20], dtype=torch.int32)
        slot_table = torch.zeros(2, 32, dtype=torch.int32)
        fake_out = torch.zeros(2, 8, dtype=torch.int32)
        mock_op = MagicMock(return_value=fake_out)

        with (
            patch.object(qsa_mod, "_is_npu", True),
            patch.object(qsa_mod, "_npu_qsa_logical_to_physical", mock_op),
        ):
            res = qsa_mod.QwenSparseAttnBackend._logical_to_physical(
                fake_indices,
                SimpleNamespace(
                    token_to_batch_idx=seq_ids,
                    sequence_lengths=seq_lens,
                    is_cuda_graph=False,
                    token_slot_table=slot_table,
                    req_to_token=None,
                    row_req_pool_indices=None,
                ),
            )

        self.assertIs(res, fake_out)
        mock_op.assert_called_once()

        # Forwarding dense prefix & fused block expansion kwargs
        mock_op.reset_mock()
        qpos = torch.tensor([10, 20], dtype=torch.int32)
        with (
            patch.object(qsa_mod, "_is_npu", True),
            patch.object(qsa_mod, "_npu_qsa_logical_to_physical", mock_op),
        ):
            qsa_mod.QwenSparseAttnBackend._logical_to_physical(
                fake_indices,
                SimpleNamespace(
                    token_to_batch_idx=seq_ids,
                    sequence_lengths=seq_lens,
                    is_cuda_graph=False,
                    token_slot_table=slot_table,
                    req_to_token=None,
                    row_req_pool_indices=None,
                ),
                query_positions=qpos,
                dense_prefix_limit=2048,
                block_compress_ratio=4,
            )
        mock_op.assert_called_once_with(
            fake_indices,
            seq_ids,
            seq_lens,
            slot_table,
            row_req_pool_indices=None,
            query_positions=qpos,
            dense_prefix_limit=2048,
            block_compress_ratio=4,
        )

    def test_skip_scoring_projects_k_only_and_uses_fused_k_store(self):
        from sglang.srt.layers.attention.qsa import qsa_indexer as idx_mod
        from sglang.srt.model_executor.forward_mode import ForwardMode

        indexer = idx_mod.QSAIndexer.__new__(idx_mod.QSAIndexer)
        torch.nn.Module.__init__(indexer)
        indexer.layer_id = 0
        indexer.index_n_heads = 4
        indexer.index_kv_heads = 1
        indexer.index_head_dim = 16
        # (4 + 1) * 16 = 80 output rows; K slice is last 16 rows
        proj = torch.nn.Linear(32, 80, bias=False, dtype=torch.bfloat16)
        indexer.index_qk_proj = proj
        indexer.q_layernorm = SimpleNamespace(
            weight=torch.nn.Parameter(torch.ones(16, dtype=torch.bfloat16)),
            variance_epsilon=1e-6,
        )
        indexer.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.ones(32, 16, dtype=torch.bfloat16),
            rotary_dim=16,
            is_neox_style=True,
        )
        indexer._rope_axis_map = lambda dev: torch.zeros(3, dtype=torch.int32)

        key_state_buf = torch.zeros(16, 1, 16, dtype=torch.bfloat16)
        pool = SimpleNamespace(
            qsa_rope_position_buffer=torch.zeros(16, 3, dtype=torch.int32),
            qsa_compressed_dtype=torch.bfloat16,
            get_qsa_key_state_buffer=lambda lid: key_state_buf,
        )
        hidden = torch.randn(4, 32, dtype=torch.bfloat16)
        positions = torch.arange(4, dtype=torch.int64)
        logical_pos = torch.arange(4, dtype=torch.int32)
        state_slots = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        meta = SimpleNamespace(
            token_to_batch_idx=torch.arange(4, dtype=torch.int32),
            get_token_to_batch_idx=lambda: torch.arange(4, dtype=torch.int32),
            decode_logical_positions=logical_pos,
            pending_ring_slots=state_slots,
            compress_member_rows=None,
            token_to_kv_pool=pool,
            prefill_tp_layout=None,
        )
        fb = SimpleNamespace(forward_mode=ForwardMode.DECODE)

        store_calls = []
        compress_calls = []

        def fake_store(*args, **kwargs):
            store_calls.append((args[8], kwargs.get("q_heads_padded")))

        def fake_update(
            token_k, lpos, pos, imeta, *, state_slots=None, state_stored=False
        ):
            compress_calls.append((tuple(token_k.shape), state_stored))

        with (
            patch.object(idx_mod, "_is_npu", True),
            patch.object(
                idx_mod, "_npu_qsa_index_q_norm_rope_store", side_effect=fake_store
            ),
            patch.object(indexer, "_use_fused_prep", return_value=True),
            patch.object(
                indexer, "update_key_state_and_compress", side_effect=fake_update
            ),
            patch.object(
                indexer,
                "project_qk",
                side_effect=AssertionError("project_qk must not run when skip_scoring=True"),
            ),
        ):
            out = indexer._forward_impl(
                hidden, positions, fb, meta, skip_scoring=True
            )

        self.assertEqual(tuple(out.shape), (4, 0))
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(store_calls, [(0, 0)])
        self.assertEqual(compress_calls, [((4, 1, 16), True)])

    def test_qsa_mqa_decode_forwards_min_scored_len_on_npu(self):
        import sys
        import types

        from sglang.srt.layers.attention.qsa import mqa as mqa_mod

        fake_q = MagicMock()
        fake_q.device = SimpleNamespace(type="npu", index=0)
        fake_q.is_cuda = False
        fake_q.shape = (2, 4, 128)
        fake_q.ndim = 3
        fake_q.dtype = torch.bfloat16
        fake_k = MagicMock()
        fake_table = MagicMock()
        fake_lens = MagicMock()
        expected = torch.zeros(2, 64, dtype=torch.float32)

        calls = []

        def fake_mqa_paged(q, k, t, l, w, *, min_scored_len=0):
            calls.append((w, min_scored_len))
            return expected

        fake_mod = types.ModuleType("sgl_kernel_npu.operators.indexer")
        fake_mod.qsa_mqa_paged = fake_mqa_paged

        with (
            patch.object(mqa_mod, "_is_npu", True),
            patch.object(mqa_mod, "_validate_q", return_value=None),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.indexer": fake_mod}),
        ):
            out = mqa_mod.qsa_mqa_decode(
                fake_q, fake_k, fake_table, fake_lens, 64, min_scored_len=512
            )

        self.assertIs(out, expected)
        self.assertEqual(calls, [(64, 512)])

        # Legacy sgl-kernel-npu wheel without min_scored_len kwarg must not raise TypeError.
        legacy_calls = []

        def legacy_mqa_paged(q, k, t, l, w):
            legacy_calls.append(w)
            return expected

        fake_legacy_mod = types.ModuleType("sgl_kernel_npu.operators.indexer")
        fake_legacy_mod.qsa_mqa_paged = legacy_mqa_paged
        with (
            patch.object(mqa_mod, "_is_npu", True),
            patch.object(mqa_mod, "_validate_q", return_value=None),
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.indexer": fake_legacy_mod}
            ),
        ):
            out_legacy = mqa_mod.qsa_mqa_decode(
                fake_q, fake_k, fake_table, fake_lens, 64, min_scored_len=512
            )

        self.assertIs(out_legacy, expected)
        self.assertEqual(legacy_calls, [64])


if __name__ == "__main__":
    unittest.main()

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
        fake_npu_x.device = torch.device("npu:0")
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
        fake_indices.device = torch.device("npu:0")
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


if __name__ == "__main__":
    unittest.main()

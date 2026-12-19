import unittest
from types import SimpleNamespace

import torch
from sglang.kernels.ops.lora.dense.embedding_lora_a import (
    embedding_lora_a_fwd,
    embedding_lora_a_tokens_fwd,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestEmbeddingLoraAEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def _make_batch_info(
        self,
        seg_lens: list[int],
        seg_indptr: list[int],
        weight_indices: list[int],
        lora_ranks: list[int],
        max_len: int,
    ):
        return SimpleNamespace(
            bs=len(seg_lens),
            max_len=max_len,
            seg_lens=torch.tensor(seg_lens, dtype=torch.int32, device=self.device),
            seg_indptr=torch.tensor(seg_indptr, dtype=torch.int32, device=self.device),
            weight_indices=torch.tensor(
                weight_indices, dtype=torch.int32, device=self.device
            ),
            lora_ranks=torch.tensor(lora_ranks, dtype=torch.int32, device=self.device),
        )

    def test_negative_and_oob_adapter_indices(self):
        torch.manual_seed(0)
        num_loras, rank, vocab = 2, 16, 64
        weights = torch.randn(
            (num_loras, rank, vocab), dtype=torch.bfloat16, device=self.device
        )
        input_ids = torch.tensor([1, 2, 3], dtype=torch.int32, device=self.device)
        binfo = self._make_batch_info(
            seg_lens=[1, 1, 1],
            seg_indptr=[0, 1, 2],
            weight_indices=[-1, 0, num_loras],
            lora_ranks=[16, 8],
            max_len=1,
        )
        out = embedding_lora_a_fwd(input_ids, weights, binfo, vocab_size=vocab)
        self.assertTrue(torch.all(out[0] == 0))
        self.assertTrue(torch.all(out[2] == 0))
        torch.testing.assert_close(out[1], weights[0, :, 2])

        tok_map = torch.tensor(
            [-1, 0, num_loras], dtype=torch.int32, device=self.device
        )
        ranks = torch.tensor([16, 8], dtype=torch.int32, device=self.device)
        out2 = embedding_lora_a_tokens_fwd(
            input_ids, weights, tok_map, ranks, vocab_size=vocab
        )
        self.assertTrue(torch.all(out2[0] == 0))
        self.assertTrue(torch.all(out2[2] == 0))
        torch.testing.assert_close(out2[1], weights[0, :, 2])

    def test_negative_token_and_oob_extra_embeddings(self):
        torch.manual_seed(1)
        num_loras, rank, vocab, n_extra = 2, 16, 64, 4
        weights = torch.randn(
            (num_loras, rank, vocab), dtype=torch.bfloat16, device=self.device
        )
        extra = torch.randn(
            (num_loras, n_extra, rank), dtype=torch.bfloat16, device=self.device
        )
        input_ids = torch.tensor(
            [-5, 7, vocab + 2, vocab + n_extra + 5],
            dtype=torch.int32,
            device=self.device,
        )
        binfo = self._make_batch_info(
            seg_lens=[4],
            seg_indptr=[0],
            weight_indices=[1],
            lora_ranks=[16, 16],
            max_len=4,
        )
        out = embedding_lora_a_fwd(
            input_ids, weights, binfo, vocab_size=vocab, extra_embeddings=extra
        )
        self.assertTrue(torch.all(out[0] == 0))
        self.assertTrue(torch.all(out[3] == 0))
        torch.testing.assert_close(out[1], weights[1, :, 7])
        torch.testing.assert_close(out[2], extra[1, 2, :])

        tok_map = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=self.device)
        ranks = torch.tensor([16, 16], dtype=torch.int32, device=self.device)
        out2 = embedding_lora_a_tokens_fwd(
            input_ids, weights, tok_map, ranks, vocab_size=vocab, extra_embeddings=extra
        )
        self.assertTrue(torch.all(out2[0] == 0))
        self.assertTrue(torch.all(out2[3] == 0))
        torch.testing.assert_close(out2[1], weights[1, :, 7])
        torch.testing.assert_close(out2[2], extra[1, 2, :])

    def test_rank_val_clamped_without_row_corruption(self):
        num_loras, rank, vocab = 2, 16, 64
        weights = torch.ones(
            (num_loras, rank, vocab), dtype=torch.bfloat16, device=self.device
        )
        weights[0] = 3.0
        weights[1] = 5.0
        input_ids = torch.tensor([1, 2], dtype=torch.int32, device=self.device)
        binfo = self._make_batch_info(
            seg_lens=[1, 1],
            seg_indptr=[0, 1],
            weight_indices=[0, 1],
            lora_ranks=[32, 0],
            max_len=1,
        )
        out = embedding_lora_a_fwd(input_ids, weights, binfo, vocab_size=vocab)
        self.assertTrue(torch.all(out[0] == 3.0))
        self.assertTrue(torch.all(out[1] == 0))

        tok_map = torch.tensor([0, 1], dtype=torch.int32, device=self.device)
        ranks = torch.tensor([32, 0], dtype=torch.int32, device=self.device)
        out2 = embedding_lora_a_tokens_fwd(
            input_ids, weights, tok_map, ranks, vocab_size=vocab
        )
        self.assertTrue(torch.all(out2[0] == 3.0))
        self.assertTrue(torch.all(out2[1] == 0))

    def test_empty_batch_and_grid_dim_y_above_65535(self):
        weights = torch.ones((2, 16, 64), dtype=torch.bfloat16, device=self.device)
        empty_ids = torch.empty((0,), dtype=torch.int32, device=self.device)
        binfo_empty = self._make_batch_info([], [], [], [16, 16], max_len=0)
        out_empty = embedding_lora_a_fwd(empty_ids, weights, binfo_empty, vocab_size=64)
        self.assertEqual(out_empty.shape, (0, 16))

        bs = 65536
        ids = torch.zeros((bs,), dtype=torch.int32, device=self.device)
        binfo_wide = SimpleNamespace(
            bs=bs,
            max_len=1,
            seg_lens=torch.ones((bs,), dtype=torch.int32, device=self.device),
            seg_indptr=torch.arange(bs, dtype=torch.int32, device=self.device),
            weight_indices=torch.zeros((bs,), dtype=torch.int32, device=self.device),
            lora_ranks=torch.tensor([16, 16], dtype=torch.int32, device=self.device),
        )
        out_wide = embedding_lora_a_fwd(ids, weights, binfo_wide, vocab_size=64)
        self.assertEqual(out_wide.shape, (bs, 16))
        self.assertTrue(torch.all(out_wide[-1] == 1.0))

    def test_int64_offsets_above_2pow31_weight_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if free_bytes < 12 * (1024**3):
            self.skipTest("Requires >= 12 GiB free GPU memory for >2^31 weights test")
        num_loras, rank, vocab = 3, 8192, 131073
        weights = torch.zeros(
            (num_loras, rank, vocab), dtype=torch.bfloat16, device=self.device
        )
        weights[2, :16, 131072] = 7.5
        input_ids = torch.tensor([131072], dtype=torch.int32, device=self.device)
        binfo = self._make_batch_info([1], [0], [2], [16, 16, 16], max_len=1)
        out = embedding_lora_a_fwd(input_ids, weights, binfo, vocab_size=vocab)
        self.assertTrue(torch.all(out[0, :16] == 7.5))
        self.assertTrue(torch.all(out[0, 16:] == 0))

        tok_map = torch.tensor([2], dtype=torch.int32, device=self.device)
        ranks = torch.tensor([16, 16, 16], dtype=torch.int32, device=self.device)
        out2 = embedding_lora_a_tokens_fwd(
            input_ids, weights, tok_map, ranks, vocab_size=vocab
        )
        self.assertTrue(torch.all(out2[0, :16] == 7.5))
        self.assertTrue(torch.all(out2[0, 16:] == 0))


if __name__ == "__main__":
    unittest.main()

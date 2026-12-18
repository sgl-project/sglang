from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.lora.dense.embedding_lora_a import (
    embedding_lora_a_fwd,
    embedding_lora_a_tokens_fwd,
)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestEmbeddingLoraA(unittest.TestCase):
    def test_rank_val_clamped_no_row_corruption(self):
        weights = torch.ones((2, 16, 64), dtype=torch.bfloat16, device="cuda")
        weights[0] = 3.0
        weights[1] = 5.0
        ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        binfo = SimpleNamespace(
            bs=2,
            max_len=1,
            seg_lens=torch.tensor([1, 1], dtype=torch.int32, device="cuda"),
            seg_indptr=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            weight_indices=torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            lora_ranks=torch.tensor([32, 0], dtype=torch.int32, device="cuda"),
        )
        out = embedding_lora_a_fwd(ids, weights, binfo, vocab_size=64)
        self.assertTrue(torch.all(out[0] == 3.0))
        self.assertTrue(torch.all(out[1] == 0.0))

        # Token-level path also clamps rank_val > rank and negative rank_val.
        out_tok = embedding_lora_a_tokens_fwd(
            ids,
            weights,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([32, -4], dtype=torch.int32, device="cuda"),
            vocab_size=64,
        )
        self.assertTrue(torch.all(out_tok[0] == 3.0))
        self.assertTrue(torch.all(out_tok[1] == 0.0))

    def test_negative_and_oob_adapter_token_and_extra_indices(self):
        weights = torch.ones((2, 16, 32), dtype=torch.bfloat16, device="cuda")
        weights[0] = 2.0
        weights[1] = 4.0
        extra = torch.full((2, 4, 12), 7.0, dtype=torch.bfloat16, device="cuda")

        # Token IDs: valid base (5), negative (-1), valid extra (33), OOB extra (40)
        ids = torch.tensor([5, -1, 33, 40, 5, 5], dtype=torch.int32, device="cuda")
        # Adapter slots: valid (0, 0, 1, 1), negative (-1), OOB (5)
        slots = torch.tensor([0, 0, 1, 1, -1, 5], dtype=torch.int32, device="cuda")
        ranks = torch.tensor([8, 16], dtype=torch.int32, device="cuda")

        out_tok = embedding_lora_a_tokens_fwd(
            ids, weights, slots, ranks, vocab_size=32, extra_embeddings=extra
        )
        # Row 0: adapter 0, rank 8, base token 5 -> first 8 cols = 2.0, rest = 0.0
        self.assertTrue(torch.all(out_tok[0, :8] == 2.0))
        self.assertTrue(torch.all(out_tok[0, 8:] == 0.0))
        # Row 1: negative token_id -> all 0.0
        self.assertTrue(torch.all(out_tok[1] == 0.0))
        # Row 2: valid extra token 33 (extra idx 1), extra_rank=12 -> first 12 cols = 7.0, rest = 0.0
        self.assertTrue(torch.all(out_tok[2, :12] == 7.0))
        self.assertTrue(torch.all(out_tok[2, 12:] == 0.0))
        # Row 3: OOB extra token 40 (extra idx 8 >= 4) -> all 0.0
        self.assertTrue(torch.all(out_tok[3] == 0.0))
        # Row 4: negative adapter slot (-1) -> all 0.0
        self.assertTrue(torch.all(out_tok[4] == 0.0))
        # Row 5: OOB adapter slot (5 >= 2) -> all 0.0
        self.assertTrue(torch.all(out_tok[5] == 0.0))

        # Segment-level path with matching inputs.
        binfo = SimpleNamespace(
            bs=6,
            max_len=1,
            seg_lens=torch.ones(6, dtype=torch.int32, device="cuda"),
            seg_indptr=torch.arange(6, dtype=torch.int32, device="cuda"),
            weight_indices=slots,
            lora_ranks=ranks,
        )
        out_seg = embedding_lora_a_fwd(
            ids, weights, binfo, vocab_size=32, extra_embeddings=extra
        )
        self.assertTrue(torch.equal(out_seg, out_tok))

    def test_large_batch_grid_y_non_contiguous_metadata_and_oob_segments(self):
        weights = torch.ones((2, 8, 16), dtype=torch.bfloat16, device="cuda")
        weights[0] = 3.0
        weights[1] = 6.0

        # Exceeds CUDA gridDim.y limit of 65535 (bs = 65536).
        bs = 65536
        ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        seg_lens = torch.zeros(bs, dtype=torch.int32, device="cuda")
        seg_indptr = torch.zeros(bs, dtype=torch.int32, device="cuda")
        weight_indices = torch.full((bs,), -1, dtype=torch.int32, device="cuda")
        # First segment writes row 0 with adapter 0; last segment (idx 65535) writes row 1 with adapter 1.
        seg_lens[0] = 1
        seg_indptr[0] = 0
        weight_indices[0] = 0
        seg_lens[bs - 1] = 1
        seg_indptr[bs - 1] = 1
        weight_indices[bs - 1] = 1
        # Also include an OOB segment pointer (seg_start = 10 >= S=2) to verify bounds guard.
        seg_lens[100] = 1
        seg_indptr[100] = 10
        weight_indices[100] = 0

        binfo = SimpleNamespace(
            bs=bs,
            max_len=1,
            seg_lens=seg_lens,
            seg_indptr=seg_indptr,
            weight_indices=weight_indices,
            lora_ranks=torch.tensor([8, 8], dtype=torch.int32, device="cuda"),
        )
        out = embedding_lora_a_fwd(ids, weights, binfo, vocab_size=16)
        self.assertTrue(torch.all(out[0] == 3.0))
        self.assertTrue(torch.all(out[1] == 6.0))

        # Non-contiguous metadata slices (stride 2).
        binfo_strided = SimpleNamespace(
            bs=2,
            max_len=1,
            seg_lens=torch.tensor([1, 99, 1, 99], dtype=torch.int32, device="cuda")[
                ::2
            ],
            seg_indptr=torch.tensor([0, 99, 1, 99], dtype=torch.int32, device="cuda")[
                ::2
            ],
            weight_indices=torch.tensor(
                [0, 99, 1, 99], dtype=torch.int32, device="cuda"
            )[::2],
            lora_ranks=torch.tensor([8, 99, 8, 99], dtype=torch.int32, device="cuda")[
                ::2
            ],
        )
        out_strided = embedding_lora_a_fwd(ids, weights, binfo_strided, vocab_size=16)
        self.assertTrue(torch.equal(out_strided, out))

        # Non-contiguous token_lora_mapping / lora_ranks on token path.
        out_tok_strided = embedding_lora_a_tokens_fwd(
            ids,
            weights,
            torch.tensor([0, 99, 1, 99], dtype=torch.int32, device="cuda")[::2],
            torch.tensor([8, 99, 8, 99], dtype=torch.int32, device="cuda")[::2],
            vocab_size=16,
        )
        self.assertTrue(torch.equal(out_tok_strided, out))

    def test_empty_inputs_and_zero_rank(self):
        weights = torch.ones((2, 8, 16), dtype=torch.bfloat16, device="cuda")
        empty_ids = torch.empty((0,), dtype=torch.int32, device="cuda")
        empty_binfo = SimpleNamespace(
            bs=0,
            max_len=0,
            seg_lens=torch.empty((0,), dtype=torch.int32, device="cuda"),
            seg_indptr=torch.empty((0,), dtype=torch.int32, device="cuda"),
            weight_indices=torch.empty((0,), dtype=torch.int32, device="cuda"),
            lora_ranks=torch.tensor([8, 8], dtype=torch.int32, device="cuda"),
        )
        out_empty = embedding_lora_a_fwd(empty_ids, weights, empty_binfo, vocab_size=16)
        self.assertEqual(out_empty.shape, (0, 8))

        zero_rank_w = torch.empty((2, 0, 16), dtype=torch.bfloat16, device="cuda")
        ids = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
        out_zr = embedding_lora_a_fwd(ids, zero_rank_w, empty_binfo, vocab_size=16)
        self.assertEqual(out_zr.shape, (2, 0))

        out_tok_empty = embedding_lora_a_tokens_fwd(
            empty_ids,
            weights,
            torch.empty((0,), dtype=torch.int32, device="cuda"),
            torch.tensor([8, 8], dtype=torch.int32, device="cuda"),
            vocab_size=16,
        )
        self.assertEqual(out_tok_empty.shape, (0, 8))

        out_tok_zr = embedding_lora_a_tokens_fwd(
            ids,
            zero_rank_w,
            torch.tensor([0, 1], dtype=torch.int32, device="cuda"),
            torch.tensor([0, 0], dtype=torch.int32, device="cuda"),
            vocab_size=16,
        )
        self.assertEqual(out_tok_zr.shape, (2, 0))


if __name__ == "__main__":
    unittest.main()

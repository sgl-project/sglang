import unittest

import torch
from sglang.kernels.ops.lora.dense.chunked_embedding_lora_a import (
    chunked_embedding_lora_a_forward,
)
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestChunkedEmbeddingLoraAEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def _make_batch_info(
        self,
        seg_indptr: list[int],
        weight_indices: list[int],
        lora_ranks: list[int],
        permutation: list[int],
    ) -> LoRABatchInfo:
        return LoRABatchInfo(
            bs=len(weight_indices),
            use_cuda_graph=False,
            num_segments=len(weight_indices),
            max_len=max(
                (seg_indptr[i + 1] - seg_indptr[i] for i in range(len(weight_indices))),
                default=0,
            ),
            seg_lens=None,
            seg_indptr=torch.tensor(seg_indptr, dtype=torch.int32, device=self.device),
            weight_indices=torch.tensor(
                weight_indices, dtype=torch.int32, device=self.device
            ),
            lora_ranks=torch.tensor(lora_ranks, dtype=torch.int32, device=self.device),
            scalings=torch.ones(
                len(lora_ranks), dtype=torch.float32, device=self.device
            ),
            permutation=torch.tensor(
                permutation, dtype=torch.int32, device=self.device
            ),
        )

    def test_negative_and_oob_lora_index_skipped(self):
        weights = torch.full((2, 8, 64), 2.0, dtype=torch.bfloat16, device=self.device)
        input_ids = torch.tensor(
            [1, 2, 3, 4, 5, 6], dtype=torch.int64, device=self.device
        )
        info = self._make_batch_info(
            seg_indptr=[0, 2, 4, 6],
            weight_indices=[-1, 1, 2],  # -1 (base model) and 2 (>= num_loras)
            lora_ranks=[8, 8],
            permutation=[0, 1, 2, 3, 4, 5],
        )
        out = chunked_embedding_lora_a_forward(input_ids, weights, info, vocab_size=64)
        torch.cuda.synchronize()
        self.assertTrue((out[:2] == 0.0).all())
        self.assertTrue((out[2:4] == 2.0).all())
        self.assertTrue((out[4:] == 0.0).all())

    def test_oob_and_negative_token_ids_leave_zero(self):
        vocab_size = 64
        weights = torch.full(
            (1, 8, vocab_size), 3.5, dtype=torch.bfloat16, device=self.device
        )
        input_ids = torch.tensor(
            [5, 64, 500000, -1], dtype=torch.int64, device=self.device
        )
        info = self._make_batch_info(
            seg_indptr=[0, 4],
            weight_indices=[0],
            lora_ranks=[8],
            permutation=[0, 1, 2, 3],
        )
        out = chunked_embedding_lora_a_forward(
            input_ids, weights, info, vocab_size=vocab_size
        )
        torch.cuda.synchronize()
        self.assertTrue((out[0] == 3.5).all())
        self.assertTrue((out[1:] == 0.0).all())

    def test_rank_val_clamped_and_empty_batch(self):
        weights = torch.ones((2, 8, 64), dtype=torch.bfloat16, device=self.device)
        # Empty batch
        empty_ids = torch.empty((0,), dtype=torch.int64, device=self.device)
        empty_info = self._make_batch_info([0], [], [8, 8], [])
        out0 = chunked_embedding_lora_a_forward(
            empty_ids, weights, empty_info, vocab_size=64
        )
        self.assertEqual(out0.shape, (0, 8))

        # rank_val > weights.shape[1] must be clamped to avoid OOB write into row 1
        ids = torch.tensor([1, 2], dtype=torch.int64, device=self.device)
        info = self._make_batch_info([0, 1], [0], [16, 0], [0])
        out = chunked_embedding_lora_a_forward(ids, weights, info, vocab_size=64)
        torch.cuda.synchronize()
        self.assertTrue((out[0] == 1.0).all())
        self.assertTrue((out[1] == 0.0).all())

    def test_int64_offsets_above_2pow31_weight_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 8 * 1024**3:
            self.skipTest("Requires >= 8 GiB free GPU memory")
        num_loras, rank, vocab_size = 257, 64, 131072  # 256 * 64 * 131072 == 2^31
        weights = torch.zeros(
            (num_loras, rank, vocab_size), dtype=torch.bfloat16, device=self.device
        )
        weights[256, :, 12345] = 7.5
        input_ids = torch.tensor([12345], dtype=torch.int64, device=self.device)
        info = self._make_batch_info([0, 1], [256], [rank] * num_loras, [0])
        out = chunked_embedding_lora_a_forward(
            input_ids, weights, info, vocab_size=vocab_size
        )
        torch.cuda.synchronize()
        self.assertTrue((out[0] == 7.5).all())


if __name__ == "__main__":
    unittest.main()

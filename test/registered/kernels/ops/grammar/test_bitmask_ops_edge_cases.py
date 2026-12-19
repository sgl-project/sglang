import unittest

import torch
from sglang.kernels.ops.grammar.bitmask_ops import apply_token_bitmask_inplace_triton
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestBitmaskOpsEdgeCases(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.device = torch.device("cuda")

    def tearDown(self):
        torch.cuda.empty_cache()
        super().tearDown()

    def test_strided_logits_and_bitmask_views(self):
        logits_backing = torch.ones((4, 256), dtype=torch.float32, device=self.device)
        logits = logits_backing[:, :128]
        bitmask_backing = torch.full((4, 8), -1, dtype=torch.int32, device=self.device)
        bitmask = bitmask_backing[:, :4]
        bitmask[0, 0] = 0
        bitmask[2, 1] = 0

        apply_token_bitmask_inplace_triton(logits, bitmask)
        torch.cuda.synchronize()

        self.assertTrue((logits_backing[:, 128:] == 1.0).all())
        self.assertTrue(torch.isneginf(logits[0, :32]).all())
        self.assertTrue((logits[0, 32:] == 1.0).all())
        self.assertTrue((logits[1] == 1.0).all())
        self.assertTrue((logits[2, :32] == 1.0).all())
        self.assertTrue(torch.isneginf(logits[2, 32:64]).all())
        self.assertTrue((logits[2, 64:] == 1.0).all())
        self.assertTrue((logits[3] == 1.0).all())

    def test_float64_num_warps_clamped(self):
        logits = torch.ones((2, 128), dtype=torch.float64, device=self.device)
        bitmask = torch.zeros((2, 4), dtype=torch.int32, device=self.device)
        apply_token_bitmask_inplace_triton(logits, bitmask)
        torch.cuda.synchronize()
        self.assertTrue(torch.isneginf(logits).all())

    def test_negative_and_oob_indices_guarded(self):
        backing = torch.ones((6, 128), dtype=torch.float32, device=self.device)
        logits = backing[2:4]
        bitmask = torch.zeros((2, 4), dtype=torch.int32, device=self.device)
        indices = torch.tensor([-1, 0, 2], dtype=torch.int32, device=self.device)
        apply_token_bitmask_inplace_triton(logits, bitmask, indices=indices)
        torch.cuda.synchronize()
        self.assertTrue((backing[:2] == 1.0).all())
        self.assertTrue((backing[4:] == 1.0).all())
        self.assertTrue(torch.isneginf(logits[0]).all())
        self.assertTrue((logits[1] == 1.0).all())

    def test_empty_inputs(self):
        logits = torch.ones((2, 128), dtype=torch.float32, device=self.device)
        bitmask = torch.zeros((2, 4), dtype=torch.int32, device=self.device)
        apply_token_bitmask_inplace_triton(logits, bitmask, indices=[])
        torch.cuda.synchronize()
        self.assertTrue((logits == 1.0).all())

        empty_logits = torch.empty((0, 128), dtype=torch.float32, device=self.device)
        empty_bm = torch.empty((0, 4), dtype=torch.int32, device=self.device)
        apply_token_bitmask_inplace_triton(empty_logits, empty_bm)
        torch.cuda.synchronize()

    def test_int64_offsets_above_2pow31_logits_elements(self):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 8 * 1024**3:
            self.skipTest("Requires >= 8 GiB free GPU memory")
        rows, vocab = 8193, 262144  # 8192 * 262144 == 2^31
        logits = torch.ones((rows, vocab), dtype=torch.bfloat16, device=self.device)
        bitmask = torch.full(
            (rows, vocab // 32), -1, dtype=torch.int32, device=self.device
        )
        bitmask[8192, 0] = 0
        apply_token_bitmask_inplace_triton(
            logits,
            bitmask,
            indices=torch.tensor([8192], dtype=torch.int32, device=self.device),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.isneginf(logits[8192, :32]).all())
        self.assertTrue((logits[8192, 32:64] == 1.0).all())


if __name__ == "__main__":
    unittest.main()

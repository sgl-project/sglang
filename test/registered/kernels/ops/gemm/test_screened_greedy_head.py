import unittest

import torch

from sglang.kernels.ops.gemm.screened_greedy_head import ScreenedGreedyHead
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-large")


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestScreenedGreedyHead(CustomTestCase):
    def setUp(self):
        policy = torch.backends.cuda.matmul
        old = policy.allow_bf16_reduced_precision_reduction
        self.addCleanup(setattr, policy, "allow_bf16_reduced_precision_reduction", old)
        policy.allow_bf16_reduced_precision_reduction = False
        self.w = torch.zeros((509, 2048), device="cuda", dtype=torch.bfloat16)
        self.x = torch.ones_like(self.w[:1])

    def test_clear_and_tied_winners(self):
        for offset in (1, 91):
            self.w[offset, 0] = 4
            head = ScreenedGreedyHead.prepare(self.w)
            self.assertEqual(
                head.try_token(self.x), (self.x @ self.w.T).argmax().item()
            )

    def test_cancellation_defers_to_native_matmul(self):
        self.w[0, 0] = 0.5
        self.w[1, :3] = self.w.new_tensor([2**26, 1, -(2**26)])
        head = ScreenedGreedyHead.prepare(self.w)
        self.assertIsNone(head.try_token(self.x))

    def test_invalid_inputs_and_candidate_overflow(self):
        head = ScreenedGreedyHead.prepare(self.w)
        self.assertIsNone(head.try_token(self.x))
        self.w[11, 0] = 1
        head = ScreenedGreedyHead.prepare(self.w)
        self.x[0, 1] = float("nan")
        self.assertIsNone(head.try_token(self.x))
        self.x[0, 1] = 1
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        self.assertIsNone(head.try_token(self.x))
        self.w[11, 0] = float("inf")
        self.assertIsNone(ScreenedGreedyHead.prepare(self.w))


if __name__ == "__main__":
    unittest.main()

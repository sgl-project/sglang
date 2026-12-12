"""Unit tests for wide_row_softmax_triton and UNO candidate LSE kernels."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-large")


class TestWideRowSoftmaxAndUnoLse(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA required for Triton kernel tests")
        cls.device = "cuda"

    def test_wide_row_softmax_all_neg_inf_block_no_nan(self):
        from sglang.kernels.ops.speculative.multi_layer_eagle import (
            wide_row_softmax_triton,
        )

        # First 4096-element block is all -inf; second block has finite logits.
        logits = torch.full(
            (2, 8192), -float("inf"), device=self.device, dtype=torch.float32
        )
        logits[:, 4096:4100] = torch.tensor([1.0, 2.0, 3.0, 4.0], device=self.device)
        out = torch.empty_like(logits)

        wide_row_softmax_triton(logits, None, out)
        expected = torch.softmax(logits, dim=-1)
        self.assertFalse(torch.isnan(out).any().item())
        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-5))

    def test_wide_row_softmax_non_contiguous_logits_stride(self):
        from sglang.kernels.ops.speculative.multi_layer_eagle import (
            wide_row_softmax_triton,
        )

        full = torch.randn((3, 10000), device=self.device, dtype=torch.float32)
        logits = full[:, :8192]
        out = torch.empty((3, 8192), device=self.device, dtype=torch.float32)

        wide_row_softmax_triton(logits, None, out)
        expected = torch.softmax(logits, dim=-1)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6, rtol=1e-5))

    def test_uno_candidate_lse_all_neg_inf_block_no_nan(self):
        import triton

        from sglang.kernels.ops.speculative.uno_tree import _build_candidate_log_probs

        vocab_size = 16384
        block_vocab = 8192
        num_blocks = triton.cdiv(vocab_size, block_vocab)
        logits = torch.full(
            (1, 1, vocab_size), -float("inf"), device=self.device, dtype=torch.float32
        )
        logits[:, :, 8192:8194] = torch.tensor([2.0, 4.0], device=self.device)
        top_values = torch.tensor(
            [[[4.0, 2.0]]], device=self.device, dtype=torch.float32
        )

        partial_max = torch.empty(
            (1, num_blocks), device=self.device, dtype=torch.float32
        )
        partial_sum = torch.empty(
            (1, num_blocks), device=self.device, dtype=torch.float32
        )
        top_log_probs = torch.empty_like(top_values)

        _build_candidate_log_probs(
            logits,
            top_values,
            top_log_probs,
            partial_max,
            partial_sum,
            1.0,
        )

        expected = torch.log_softmax(logits[0, 0], dim=-1)[8192:8194].flip(0)
        self.assertFalse(torch.isnan(top_log_probs).any().item())
        self.assertTrue(
            torch.allclose(top_log_probs[0, 0], expected, atol=1e-5, rtol=1e-4)
        )


if __name__ == "__main__":
    unittest.main()

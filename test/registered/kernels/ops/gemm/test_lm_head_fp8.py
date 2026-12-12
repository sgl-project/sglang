"""lm_head block-FP8: the opt-in head must stay numerically close to bf16.

The path exists to halve the lm_head weight read, so the only thing worth
asserting is that the statistics the sampler sees are preserved: float32
logits, same shape, small relative error, and the same argmax for the decode
widths this path is meant for (M=1 draft step, M=64 at c=16).
"""

import unittest

import torch
from sglang.srt.layers.quantization.lm_head_fp8 import (
    LmHeadFp8Method,
    per_block_cast,
    per_token_group_cast,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

VOCAB = 16384  # 128 blocks of BLOCK_N, a 32 MB bf16 head: fast to build in CI
HIDDEN = 2048
BLOCK = [128, 128]


class TestLmHeadFp8(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.weight = (torch.randn(VOCAB, HIDDEN, device="cuda") / HIDDEN**0.5).to(
            torch.bfloat16
        )
        cls.weight_fp8, cls.weight_scale = per_block_cast(cls.weight, *BLOCK)

    def _layer(self):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(self.weight_fp8, requires_grad=False)
        layer.weight_scale = self.weight_scale
        return layer

    def test_cast_layout(self):
        self.assertEqual(self.weight_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(self.weight_fp8.shape), (VOCAB, HIDDEN))
        self.assertEqual(
            tuple(self.weight_scale.shape), (VOCAB // BLOCK[0], HIDDEN // BLOCK[1])
        )
        x = torch.randn(4, HIDDEN, device="cuda").to(torch.bfloat16)
        xq, xs = per_token_group_cast(x, BLOCK[1])
        self.assertEqual(xq.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(xq.shape), (4, HIDDEN))
        self.assertEqual(tuple(xs.shape), (4, HIDDEN // BLOCK[1]))

    def test_logits_match_bf16(self):
        method = LmHeadFp8Method(*BLOCK)
        layer = self._layer()
        for m in (1, 64):
            with self.subTest(m=m):
                x = torch.randn(m, HIDDEN, device="cuda").to(torch.bfloat16)
                ref = torch.matmul(x.float(), self.weight.float().T)
                out = method.apply(layer, x)
                self.assertEqual(out.dtype, torch.float32)
                self.assertEqual(tuple(out.shape), (m, VOCAB))
                self.assertTrue(torch.isfinite(out).all())
                rel = ((out - ref).norm() / ref.norm()).item()
                self.assertLess(rel, 5e-2, f"relative L2 {rel} at M={m}")
                agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
                self.assertGreaterEqual(
                    agree, 0.9, f"argmax agreement {agree} at M={m}"
                )


if __name__ == "__main__":
    unittest.main()

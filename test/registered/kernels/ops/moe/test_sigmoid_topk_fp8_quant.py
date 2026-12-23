"""Fused sigmoid top-k + fp8 quant: bitwise parity with the AOT-numerics Triton router
and the standalone fp8 group-128 quant it replaces."""

import unittest

import pytest
import torch

from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.sigmoid_topk_fp8_quant import sigmoid_topk_fp8_quant
from sglang.kernels.ops.quantization.fp8_kernel import per_token_group_quant_fp8
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

H, N, K, SCALE = 6144, 256, 8, 2.5


def _bits(t):
    return t.contiguous().view(torch.uint8)


class TestSigmoidTopkFp8Quant(CustomTestCase):
    def _check(self, scores, bias, x, renorm, apply_scale):
        rw, ri = moe_fused_gate(
            scores,
            bias,
            K,
            scoring_func="sigmoid",
            renormalize=renorm,
            routed_scaling_factor=SCALE,
            apply_routed_scaling_factor_on_output=apply_scale,
            aot_gate_numerics=True,
        )
        rq, rs = per_token_group_quant_fp8(x, 128, column_major_scales=True)
        fw, fi, fq, fs = sigmoid_topk_fp8_quant(
            scores,
            bias,
            x,
            renormalize=renorm,
            routed_scaling_factor=SCALE,
            apply_scale=apply_scale,
        )
        self.assertTrue(torch.equal(ri, fi))
        self.assertTrue(torch.equal(_bits(rw), _bits(fw)))
        self.assertTrue(torch.equal(_bits(rq), _bits(fq)))
        self.assertTrue(torch.equal(_bits(rs), _bits(fs)))
        self.assertEqual(rs.stride(), fs.stride())

    def test_parity(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        for sdt in (torch.float32, torch.bfloat16):
            for m in (1, 4, 9, 32, 256):
                for ties in (False, True):
                    scores = torch.randn(m, N, device="cuda", generator=g) * 3
                    bias = torch.randn(N, device="cuda", generator=g) * 0.05
                    if ties:
                        scores = scores.mul(2).round().div(2)
                        bias = bias.mul(20).round().div(20)
                    x = torch.randn(m, H, device="cuda", generator=g)
                    x = x.mul(1000 if ties else 1).to(torch.bfloat16)
                    for renorm, apply_scale in (
                        (True, True),
                        (False, True),
                        (True, False),
                    ):
                        with self.subTest(
                            dtype=sdt, m=m, ties=ties, renorm=renorm, scale=apply_scale
                        ):
                            self._check(scores.to(sdt), bias, x, renorm, apply_scale)


if __name__ == "__main__":
    unittest.main()

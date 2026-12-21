"""Exactness of the int_exact SiLU-and-mul: bit-equal to the same operations in torch,
and its fused int8 codes equal to int_exact_quant8 of its output."""

import unittest

import torch

from sglang.kernels.ops.activation.int_exact_silu_and_mul import (
    FUSED_CODES_MAX_WIDTH,
    int_exact_silu_and_mul,
)
from sglang.kernels.ops.quantization.int_exact_quant import int_exact_quant8
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


def _exp(v):
    t = v * 1.4426950408889634
    n = (t + 12582912.0) - 12582912.0
    f = t - n
    p = f * 0.0 + 1.525273380405984e-05
    for c in (
        0.00015403530393381606,
        0.0013333558146428443,
        0.009618129107628477,
        0.05550410866482158,
        0.2402265069591007,
        0.6931471805599453,
        1.0,
    ):
        p = p * f + c
    return p * ((n.to(torch.int32) + 127) << 23).view(torch.float32)


def _reference(x):
    i = x.shape[-1] // 2
    g, u = x[:, :i].float(), x[:, i:].float()
    e = _exp(torch.clamp(-g, -80.0, 80.0))
    return ((g / (1.0 + e)) * u).to(x.dtype)


class TestIntExactSiluAndMul(CustomTestCase):
    def test_matches_reference_with_and_without_codes(self):
        torch.manual_seed(0)
        for rows, width in ((1, 768), (64, 1408), (9, 12288)):
            x = (torch.randn(rows, 2 * width, device="cuda") * 3).bfloat16()
            ref = _reference(x)
            a, q, s = int_exact_silu_and_mul(x, quant=True)
            self.assertTrue(torch.equal(a.view(torch.int16), ref.view(torch.int16)))
            if width <= FUSED_CODES_MAX_WIDTH:
                q_ref, s_ref = int_exact_quant8(ref)
                self.assertTrue(torch.equal(q, q_ref))
                self.assertTrue(
                    torch.equal(s.view(torch.int32), s_ref.view(torch.int32))
                )
            else:
                self.assertIsNone(q)
            a_plain, _, _ = int_exact_silu_and_mul(x)
            self.assertTrue(
                torch.equal(a_plain.view(torch.int16), ref.view(torch.int16))
            )


if __name__ == "__main__":
    unittest.main()

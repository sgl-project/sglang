"""``kda_onorm_oproj_hip`` (gated per-head RMSNorm fused into the o_proj GEMM)
must match the unfused norm followed by a bf16 GEMM."""

import unittest

import torch

from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
from sglang.kernels.ops.gemm.k3_norm_gemm import (
    hip_onorm_supported,
    kda_onorm_oproj_hip,
    onorm_oproj_supported,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

HEADS, D, EPS = 12, 128, 1e-6


def _reference(x, gate, norm_weight, w):
    x32 = x.float().view(x.shape[0], HEADS, D)
    rstd = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + EPS)
    o = x32 * rstd * norm_weight.float() * torch.sigmoid(gate.float().view_as(x32))
    return o.to(torch.bfloat16).view(x.shape[0], -1) @ w.t()


def _production(x, gate, norm_weight, w):
    """The replaced path: KimiK3DeltaAttention.o_norm, then the bf16 o_proj GEMM."""
    norm = FusedRMSNormGated(D, eps=EPS, activation="sigmoid", device="cuda")
    norm.weight.data = norm_weight
    o = norm(x.view(x.shape[0], HEADS, D), gate.unflatten(-1, (HEADS, D)))
    return torch.nn.functional.linear(o.reshape(x.shape[0], -1), w)


class TestK3NormGemm(CustomTestCase):
    def test_matches_unfused(self):
        K = HEADS * D
        for M in (1, 3, 8, 16):
            for N in (1024, 7168):
                with self.subTest(M=M, N=N):
                    self.assertTrue(hip_onorm_supported(M, K, N, D))
                    torch.manual_seed(M * N)
                    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                    # gate is a column slice of a wider projection output
                    gate = torch.randn(M, 2 * K, device="cuda", dtype=torch.bfloat16)[
                        :, K:
                    ]
                    norm_weight = (torch.rand(D, device="cuda") + 0.5).bfloat16()
                    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) / 32

                    out = kda_onorm_oproj_hip(x, gate, norm_weight, w, eps=EPS)

                    for ref in (_reference, _production):
                        torch.testing.assert_close(
                            out, ref(x, gate, norm_weight, w), rtol=2e-2, atol=2e-2
                        )

    def test_normalized_operand_bit_identical(self):
        # With W = I the GEMM adds exact zeros, so out is the normalized operand.
        K = HEADS * D
        w = torch.eye(K, device="cuda", dtype=torch.bfloat16)
        for M in (1, 5, 16):
            with self.subTest(M=M):
                torch.manual_seed(M)
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 4
                gate = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
                norm_weight = (torch.rand(D, device="cuda") + 0.5).bfloat16()
                out = kda_onorm_oproj_hip(x, gate, norm_weight, w, eps=EPS)
                norm = FusedRMSNormGated(
                    D, eps=EPS, activation="sigmoid", device="cuda"
                )
                norm.weight.data = norm_weight
                ref = norm(x.view(M, HEADS, D), gate.view(M, HEADS, D)).view(M, K)
                self.assertTrue(torch.equal(out, ref))

    def test_rejects_unsupported_operands(self):
        K = HEADS * D
        x = torch.randn(4, K, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(4, K, device="cuda", dtype=torch.bfloat16)
        nw = torch.ones(D, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(1024, K, device="cuda", dtype=torch.bfloat16)
        self.assertTrue(onorm_oproj_supported(x, gate, nw, w))
        self.assertFalse(onorm_oproj_supported(x.float(), gate, nw, w))
        self.assertFalse(onorm_oproj_supported(x, gate, nw.float(), w))
        self.assertFalse(onorm_oproj_supported(x, gate, nw, w.t().contiguous().t()))
        self.assertFalse(onorm_oproj_supported(x.t().contiguous().t(), gate, nw, w))
        self.assertFalse(onorm_oproj_supported(x, gate[:, 1:].contiguous(), nw, w))

    def test_rejects_unsupported_shapes(self):
        self.assertFalse(hip_onorm_supported(17, HEADS * D, 1024, D))
        self.assertFalse(hip_onorm_supported(4, HEADS * D, 1000, D))
        self.assertFalse(hip_onorm_supported(4, 8 * D, 1024, D))


if __name__ == "__main__":
    unittest.main()

"""Tests for the DeepGEMM fused BF16 linears (gate/up + SwiGLU, linear + residual add + RMSNorm)."""

import unittest

import torch

from sglang.kernels.ops.gemm.deepgemm_fused_linear import fused_linear_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HIDDEN, INTER = 1024, 2816


def _randn(*shape, scale=1.0):
    return (torch.randn(*shape, device="cuda", dtype=torch.float32) * scale).bfloat16()


def _rmsnorm(x, weight):
    x = x.double()
    scaled = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    return (scaled * weight.double()).bfloat16()


@unittest.skipUnless(
    torch.cuda.is_available() and fused_linear_supported(HIDDEN, INTER),
    "needs SM10x and a DeepGEMM build that exports deep_gemm.experimental",
)
class TestDeepGemmFusedLinear(CustomTestCase):
    def test_linear_add_rmsnorm(self):
        """The residual is rounded to BF16 once, in place, and the norm reads the
        rounded rows. M covers one row, a partial tile and several tiles."""
        from sglang.kernels.ops.gemm import linear_add_rmsnorm

        torch.manual_seed(0)
        for in_features, has_bias in ((INTER, False), (HIDDEN, True)):
            weight = _randn(HIDDEN, in_features, scale=in_features**-0.5)
            bias = _randn(HIDDEN) if has_bias else None
            norm_weight = _randn(HIDDEN)
            for m in (1, 137, 1536):
                with self.subTest(in_features=in_features, m=m):
                    x, residual = _randn(m, in_features), _randn(m, HIDDEN)
                    expected = residual.double() + x.double() @ weight.double().T
                    if has_bias:
                        expected = expected + bias.double()
                    expected = expected.bfloat16()
                    out = linear_add_rmsnorm(
                        x=x,
                        weight=weight,
                        bias=bias,
                        norm_weight=norm_weight,
                        residual=residual,
                    )
                    torch.testing.assert_close(
                        residual.float(), expected.float(), rtol=1e-2, atol=1e-2
                    )
                    torch.testing.assert_close(
                        out.float(),
                        _rmsnorm(expected, norm_weight).float(),
                        rtol=1e-2,
                        atol=1e-2,
                    )

    def test_dual_gemm_swiglu_above_16_rows(self):
        """The merged weight is [gate; up]. The CuTe DSL kernel stops at 16 rows,
        so these row counts only pass through the DeepGEMM kernel."""
        from sglang.kernels.ops.gemm import dual_gemm_swiglu

        torch.manual_seed(0)
        weight = _randn(2 * INTER, HIDDEN, scale=HIDDEN**-0.5)
        for m in (17, 300, 2049):
            with self.subTest(m=m):
                x = _randn(m, HIDDEN)
                gate, up = (x.double() @ weight.double().T).chunk(2, dim=-1)
                expected = (torch.nn.functional.silu(gate) * up).bfloat16()
                out = dual_gemm_swiglu(x, weight)
                torch.testing.assert_close(
                    out.float(), expected.float(), rtol=1e-2, atol=1e-2
                )


if __name__ == "__main__":
    unittest.main()

"""Vendored gfx950 rmsnorm_gate against the Muse Spark Triton norm-gate it replaces: bitwise equal."""

import unittest

import torch

from sglang.kernels.ops.layernorm.tlx import rmsnorm_gate, rmsnorm_gate_supported
from sglang.srt.rocm_muse_spark.fused_norm_gate import FusedRMSNormGate
from sglang.srt.rocm_muse_spark.layers import MuseSpark1xRMSNorm
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

HQ, HK, D, EPS = 16, 2, 64, 1e-6


@unittest.skipUnless(
    torch.cuda.is_available() and is_gfx95_supported(), "gfx950 kernel"
)
class TestTlxRmsnormGate(CustomTestCase):
    @torch.inference_mode()
    def test_bitwise_equal_to_triton_norm_gate(self):
        incumbent = FusedRMSNormGate(
            MuseSpark1xRMSNorm(D, eps=EPS, has_weight=False),
            use_o_gate=True,
            head_dim=D,
        )
        for rows in (1, 7, 64, 512, 2048):
            with self.subTest(rows=rows):
                g = torch.Generator(device="cuda").manual_seed(rows)
                x = torch.randn(
                    rows, HQ * D, device="cuda", dtype=torch.bfloat16, generator=g
                )
                # The gate is a column slice of the QKV + gate projection, as in the model.
                qkv = torch.randn(
                    rows,
                    (2 * HQ + 2 * HK) * D,
                    device="cuda",
                    dtype=torch.bfloat16,
                    generator=g,
                )
                gate = qkv[:, (HQ + 2 * HK) * D :]
                self.assertTrue(rmsnorm_gate_supported(x, gate))
                actual = rmsnorm_gate(x, gate, EPS)
                expected = incumbent.forward_triton(x, gate)
                self.assertTrue(torch.equal(actual, expected))

    def test_rejects_unsupported_operands(self):
        x = torch.empty(4, HQ * D, device="cuda", dtype=torch.bfloat16)
        self.assertFalse(rmsnorm_gate_supported(x, x.float()))
        self.assertFalse(rmsnorm_gate_supported(x[:, : 4 * D], x[:, : 4 * D]))
        self.assertFalse(rmsnorm_gate_supported(x[:0], x[:0]))


if __name__ == "__main__":
    unittest.main()

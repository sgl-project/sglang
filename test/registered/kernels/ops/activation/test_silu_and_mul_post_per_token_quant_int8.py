"""Tests for SAIL fused SiLU-and-mul with per-token RNE INT8 quantization."""

import unittest

import torch

from sglang.kernels.ops.activation.silu_mul_quant import (
    can_fuse_silu_mul_int8,
    silu_and_mul_post_per_token_quant_int8,
)
from sglang.kernels.ops.moe.ep_moe_kernels import (
    silu_and_mul_masked_post_quant_fwd_sail,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.int8_quant_ref import swiglu_fp32_ref
from sglang.test.test_utils import CustomTestCase

# backend-specific: SAIL JIT __ppu_sgmdf + __float2int_rn and masked EP RNE lowering.
register_ppu_ci(est_time=85, suite="extra-test-1-gpu-ppu")

_RNE_HALFWAY_TIES = (
    127.0,
    0.5,
    -0.5,
    1.5,
    -1.5,
    2.5,
    -2.5,
    3.5,
    -3.5,
    126.5,
    -126.5,
)
_RNE_HALFWAY_EXPECTED = [127, 0, 0, 2, -2, 2, -2, 4, -4, 126, -126]


@unittest.skipUnless(is_sail(), "requires a SAIL device")
class TestSiluAndMulPostPerTokenQuantInt8(CustomTestCase):
    def test_rne_halfway_ties_across_specializations(self):
        """Pin RNE ties across 64/128/256 single-round and shared-memory multi-round paths."""
        raw_ties = torch.tensor(_RNE_HALFWAY_TIES, device="cuda", dtype=torch.float32)
        n_ties = len(_RNE_HALFWAY_EXPECTED)

        # For gate=32.0, __ppu_sgmdf(32.0) == 1.0 in FP32, so silu(32.0) * (k / 32.0) == k.
        for h in (16, 768, 1368, 4128, 14336, 24576):
            with self.subTest(h=h):
                gate = torch.full((1, h), 32.0, device="cuda", dtype=torch.bfloat16)
                up = torch.zeros((1, h), device="cuda", dtype=torch.bfloat16)
                start = h - n_ties
                up[0, start:] = (raw_ties / 32.0).to(torch.bfloat16)
                fused_q, fused_s = silu_and_mul_post_per_token_quant_int8(
                    torch.cat([gate, up], dim=-1)
                )
                self.assertEqual(fused_q[0, start:].tolist(), _RNE_HALFWAY_EXPECTED)
                torch.testing.assert_close(
                    fused_s,
                    torch.ones((1, 1), device="cuda", dtype=torch.float32),
                    rtol=0,
                    atol=0,
                )

    def test_representative_shapes_clamp_and_fp32_precision(self):
        empty_q, empty_s = silu_and_mul_post_per_token_quant_int8(
            torch.empty((0, 64), device="cuda", dtype=torch.bfloat16)
        )
        self.assertEqual(tuple(empty_q.shape), (0, 32))
        self.assertEqual(tuple(empty_s.shape), (0, 1))

        for h in (32, 4128):
            zero_q, zero_s = silu_and_mul_post_per_token_quant_int8(
                torch.zeros((2, 2 * h), device="cuda", dtype=torch.bfloat16)
            )
            self.assertTrue(torch.equal(zero_q, torch.zeros_like(zero_q)))
            torch.testing.assert_close(
                zero_s,
                torch.full_like(zero_s, 1e-10 / 127.0),
                rtol=1e-5,
                atol=0,
            )

        for m, h in ((4, 512), (5, 1368), (4, 4128), (2, 16384), (1, 24576)):
            for swiglu_limit in (None, 10.0):
                with self.subTest(m=m, h=h, swiglu_limit=swiglu_limit):
                    torch.manual_seed(m * 10000 + h)
                    gateup = (
                        torch.randn((m, 2 * h), device="cuda", dtype=torch.bfloat16)
                        * 5.0
                    )
                    out_q, out_s = silu_and_mul_post_per_token_quant_int8(
                        gateup, swiglu_limit=swiglu_limit
                    )
                    self.assertEqual(tuple(out_q.shape), (m, h))
                    self.assertEqual(out_q.dtype, torch.int8)
                    self.assertEqual(tuple(out_s.shape), (m, 1))
                    self.assertEqual(out_s.dtype, torch.float32)

                    ref_act = swiglu_fp32_ref(gateup, swiglu_limit)
                    ref_amax = ref_act.abs().amax(dim=-1, keepdim=True).clamp(min=1e-10)
                    ref_s = ref_amax / 127.0
                    ref_q = torch.round(ref_act * (127.0 / ref_amax)).to(torch.int8)
                    torch.testing.assert_close(out_s, ref_s, rtol=1e-5, atol=1e-7)
                    self.assertLessEqual(
                        (out_q.int() - ref_q.int()).abs().max().item(), 1
                    )
                    self.assertGreaterEqual(
                        (out_q == ref_q).float().mean().item(), 0.999
                    )

        # gate=[0.5, 0.5, 0..], up=[137.0, 1.625, 0..] gives FP32 scaled ratio
        # 127*1.625/137 = 1.50639 (-> 2), whereas BF16 staging rounds to 1.49698 (-> 1).
        witness = torch.zeros((1, 16), device="cuda", dtype=torch.bfloat16)
        witness[0, :2] = 0.5
        witness[0, 8:10] = torch.tensor([137.0, 1.625], dtype=torch.bfloat16)
        wq, _ = silu_and_mul_post_per_token_quant_int8(witness)
        self.assertEqual(wq[0, :2].tolist(), [127, 2])

    def test_rejects_unsupported_width(self):
        self.assertTrue(can_fuse_silu_mul_int8(24576))
        for h, err_re in (
            (12, "divisible by 16"),
            (24584, "exceeds maximum shared-memory cached width"),
        ):
            self.assertFalse(can_fuse_silu_mul_int8(h))
            with self.assertRaisesRegex(RuntimeError, err_re):
                silu_and_mul_post_per_token_quant_int8(
                    torch.empty((2, 2 * h), device="cuda", dtype=torch.bfloat16)
                )


@unittest.skipUnless(is_sail(), "requires a SAIL device")
class TestSailMaskedSiluAndMulPostQuantInt8(CustomTestCase):
    def test_masked_ep_int8_rne_halfway_ties(self):
        """Verify plain-SiLU and alpha-SwiGLU INT8 RNE branches on SAIL masked EP."""
        raw_ties = torch.tensor(_RNE_HALFWAY_TIES, device="cuda", dtype=torch.float32)
        masked_m = torch.tensor([1], device="cuda", dtype=torch.int32)

        # -126.5 / 32 - 1 = -317 / 64 exceeds 8-bit BF16 significand, so alpha=1.0
        # checks the first 10 ties (all exact in BF16).
        for alpha, up_vals, expected, pad_val in (
            (0.0, raw_ties / 32.0, _RNE_HALFWAY_EXPECTED, 0.0),
            (1.0, raw_ties[:-1] / 32.0 - 1.0, _RNE_HALFWAY_EXPECTED[:-1], -1.0),
        ):
            with self.subTest(alpha=alpha):
                m_gu = torch.full(
                    (1, 1, 32), pad_val, device="cuda", dtype=torch.bfloat16
                )
                m_gu[0, 0, :16] = 32.0
                m_gu[0, 0, 16 : 16 + len(expected)] = up_vals.to(torch.bfloat16)
                m_q = torch.empty((1, 1, 16), device="cuda", dtype=torch.int8)
                m_s = torch.empty((1, 1, 1), device="cuda", dtype=torch.float32)
                silu_and_mul_masked_post_quant_fwd_sail(
                    m_gu,
                    m_q,
                    m_s,
                    quant_group_size=16,
                    masked_m=masked_m,
                    gemm1_alpha=alpha,
                    gemm1_clamp_limit=256.0 if alpha > 0.0 else 0.0,
                    use_int8=True,
                    use_fp8=False,
                )
                self.assertEqual(m_q[0, 0, : len(expected)].tolist(), expected)
                torch.testing.assert_close(m_s, torch.ones_like(m_s), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

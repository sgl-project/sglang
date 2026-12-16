"""gfx950 HIP FFN boundary kernel and M<=32 (8192, 4096) unpooler row-major GEMM parity."""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")


def _ulp_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ai = a.contiguous().view(torch.int32)
    bi = b.contiguous().view(torch.int32)
    zero_both = (a == 0) & (b == 0)
    ao = torch.where(ai < 0, (0x80000000 - ai).to(torch.int64), ai.to(torch.int64))
    bo = torch.where(bi < 0, (0x80000000 - bi).to(torch.int64), bi.to(torch.int64))
    return torch.where(zero_both, torch.zeros_like(ao), (ao - bo).abs())


def _ulp_bf16(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ai = a.contiguous().view(torch.int16)
    bi = b.contiguous().view(torch.int16)
    zero_both = (a == 0) & (b == 0)
    ao = torch.where(ai < 0, 0x8000 - ai.to(torch.int32), ai.to(torch.int32))
    bo = torch.where(bi < 0, 0x8000 - bi.to(torch.int32), bi.to(torch.int32))
    return torch.where(zero_both, torch.zeros_like(ao), (ao - bo).abs())


def _ulp_fp8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_u8 = a.contiguous().view(torch.uint8).to(torch.int32)
    b_u8 = b.contiguous().view(torch.uint8).to(torch.int32)
    zero_both = ((a_u8 & 0x7F) == 0) & ((b_u8 & 0x7F) == 0)
    ao = torch.where((a_u8 & 0x80) != 0, -(a_u8 & 0x7F), a_u8 & 0x7F)
    bo = torch.where((b_u8 & 0x80) != 0, -(b_u8 & 0x7F), b_u8 & 0x7F)
    return torch.where(zero_both, torch.zeros_like(ao), (ao - bo).abs())


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 (MI35x) only")
class TestMuseHipFfnBoundary(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.rocm_muse_spark import ffn_boundary as ffn_mod
        from sglang.srt.rocm_muse_spark.fused_norm_residual import (
            FusedPostNormResidualPreNorm,
        )
        from sglang.srt.rocm_muse_spark.layers import (
            MuseSpark1xNormPreservingResidualConnection,
            MuseSpark1xRMSNorm,
            MuseSpark1xRMSNormWithInputScale,
        )

        cls.ffn_mod = ffn_mod
        cls.device = torch.device("cuda:0")
        cls.H = 8192

        torch.manual_seed(123)
        post_norm = MuseSpark1xRMSNormWithInputScale(
            cls.H,
            eps=1e-6,
            has_weight=True,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
        ).to(device=cls.device, dtype=torch.bfloat16)
        post_norm.weight.data.uniform_(-0.2, 0.2)
        residual_gate = MuseSpark1xNormPreservingResidualConnection(
            cls.H, temperature=1.0
        ).to(cls.device)
        residual_gate.gate.data.uniform_(-1.5, 1.5)
        residual_gate.precompute_coefficients()
        pre_norm = MuseSpark1xRMSNorm(
            cls.H, eps=1e-6, has_weight=True, zero_centered_gamma=True
        ).to(device=cls.device, dtype=torch.bfloat16)
        pre_norm.weight.data.uniform_(-0.2, 0.2)
        cls.op = FusedPostNormResidualPreNorm(post_norm, residual_gate, pre_norm)
        cls.op._ensure_cached_weights(torch.bfloat16)

        torch.manual_seed(456)
        attn_post = MuseSpark1xRMSNorm(
            cls.H,
            eps=1e-6,
            has_weight=False,
            is_post_norm=True,
            zero_centered_gamma=True,
            post_norm_gain_center_type="one",
        ).to(device=cls.device, dtype=torch.bfloat16)
        attn_gate = MuseSpark1xNormPreservingResidualConnection(
            cls.H, temperature=1.0
        ).to(cls.device)
        attn_gate.gate.data.uniform_(-1.5, 1.5)
        attn_gate.precompute_coefficients()
        attn_pre = MuseSpark1xRMSNorm(
            cls.H, eps=1e-6, has_weight=True, zero_centered_gamma=True
        ).to(device=cls.device, dtype=torch.bfloat16)
        attn_pre.weight.data.uniform_(-0.2, 0.2)
        cls.attn_op = FusedPostNormResidualPreNorm(attn_post, attn_gate, attn_pre)
        cls.attn_op._ensure_cached_weights(torch.bfloat16)

    def _run_triton(self, stream, branch, pre_norm_dtype=None, fp8_out=False):
        prev = self.ffn_mod.USE_HIP_FFN_BOUNDARY
        self.ffn_mod.USE_HIP_FFN_BOUNDARY = False
        try:
            return self.op.forward_triton(
                stream,
                branch,
                branch_dtype=torch.bfloat16,
                pre_norm_dtype=pre_norm_dtype,
                fp8_out=fp8_out,
            )
        finally:
            self.ffn_mod.USE_HIP_FFN_BOUNDARY = prev

    def test_attention_boundary_excluded_and_fallback_flag(self):
        s_a = torch.randn((32, self.H), device=self.device, dtype=torch.float32)
        b_a = torch.randn((32, self.H), device=self.device, dtype=torch.bfloat16)
        self.assertFalse(
            self.ffn_mod.hip_ffn_boundary_supported(
                s_a,
                b_a,
                post_norm_is_input_scale=self.attn_op._post_norm_is_input_scale,
                post_norm_has_weight=self.attn_op._post_norm.has_weight,
                use_residual_gate=self.attn_op._use_residual_gate,
                residual_gate_channel_wise=True,
                pre_norm_has_weight=self.attn_op._pre_norm.has_weight,
                branch_dtype=torch.bfloat16,
                router_dtype=None,
                pre_norm_dtype=None,
                fp8_out=False,
            )
        )
        prev = self.ffn_mod.USE_HIP_FFN_BOUNDARY
        try:
            self.ffn_mod.USE_HIP_FFN_BOUNDARY = False
            self.assertFalse(
                self.ffn_mod.hip_ffn_boundary_supported(
                    s_a,
                    b_a,
                    post_norm_is_input_scale=self.op._post_norm_is_input_scale,
                    post_norm_has_weight=self.op._post_norm.has_weight,
                    use_residual_gate=self.op._use_residual_gate,
                    residual_gate_channel_wise=True,
                    pre_norm_has_weight=self.op._pre_norm.has_weight,
                    branch_dtype=torch.bfloat16,
                    router_dtype=None,
                    pre_norm_dtype=None,
                    fp8_out=False,
                )
            )
        finally:
            self.ffn_mod.USE_HIP_FFN_BOUNDARY = prev

    def test_ffn_boundary_parity_across_m_and_modes(self):
        op = self.op
        for m in (16, 24, 32, 48, 64, 128, 256, 512, 640):
            torch.manual_seed(1000 + m)
            stream = (
                torch.randn((m, self.H), device=self.device, dtype=torch.float32) * 2.0
            )
            branch = (
                torch.randn((m, self.H), device=self.device, dtype=torch.bfloat16) * 2.0
            )
            partials = (
                torch.randn((2, m, self.H), device=self.device, dtype=torch.float32)
                * 1.5
            )
            branch_from_p = (partials[0] + partials[1]).to(torch.bfloat16)

            for label, pre_dt, fp8, br_tr, br_hip in (
                ("L0..60 fp8=T", None, True, branch, branch),
                ("L0..60 fp8=F", None, False, branch, branch),
                ("L61 bf16", torch.bfloat16, False, branch, branch),
                ("SPL=2 fp8=T", None, True, branch_from_p, partials),
                ("SPL=2 fp8=F", None, False, branch_from_p, partials),
                ("SPL=2 L61", torch.bfloat16, False, branch_from_p, partials),
            ):
                ref = self._run_triton(
                    stream, br_tr, pre_norm_dtype=pre_dt, fp8_out=fp8
                )
                ref_nat = op.forward_native(stream, br_tr, pre_norm_dtype=pre_dt)
                for blk in (1024, 512):
                    with self.subTest(m=m, mode=label, block=blk):
                        got = self.ffn_mod.hip_ffn_boundary(
                            stream,
                            br_hip,
                            op._cc_post_weight,
                            op._cc_pre_weight,
                            op._cc_alpha,
                            op._cc_beta,
                            op._post_norm.eps,
                            op._pre_norm.eps,
                            pre_norm_bf16=(pre_dt is torch.bfloat16),
                            fp8_out=fp8,
                            block=blk,
                        )
                        self.assertGreaterEqual(
                            (got[1] == ref_nat[1]).float().mean().item(), 0.9999
                        )
                        self.assertGreaterEqual(
                            (_ulp_bf16(got[0], ref_nat[0]) <= 1).float().mean().item(),
                            0.9999,
                        )
                        self.assertGreaterEqual(
                            (_ulp_bf16(got[0], ref[0]) <= 1).float().mean().item(),
                            0.99995,
                        )
                        self.assertGreaterEqual(
                            F.cosine_similarity(
                                got[0].float().flatten(),
                                ref[0].float().flatten(),
                                dim=0,
                            ).item(),
                            0.999999,
                        )
                        if fp8:
                            self.assertTrue(
                                torch.isfinite(got[3].float()).all()
                                and torch.isfinite(got[4]).all()
                            )
                            self.assertGreaterEqual(
                                (_ulp_fp8(got[3], ref[3]) <= 1).float().mean().item(),
                                0.99995,
                            )
                            self.assertLessEqual(
                                (got[4] - ref[4]).abs().max().item(), 1e-4
                            )

            got_api = op.forward_fp8(stream, branch)
            ref_api = self._run_triton(stream, branch, fp8_out=True)
            self.assertGreaterEqual(
                (_ulp_bf16(got_api[0], ref_api[0]) <= 1).float().mean().item(), 0.99995
            )
            self.assertGreaterEqual(
                (_ulp_fp8(got_api[3], ref_api[3]) <= 1).float().mean().item(), 0.99995
            )
            got_p = op.forward_triton(stream, partials, fp8_out=True)
            ref_p = self._run_triton(stream, branch_from_p, fp8_out=True)
            self.assertGreaterEqual(
                (_ulp_bf16(got_p[0], ref_p[0]) <= 1).float().mean().item(), 0.99995
            )

    def test_extreme_edge_cases(self):
        m = 8
        stream_cases = torch.zeros((m, self.H), device=self.device, dtype=torch.float32)
        branch_cases = torch.zeros(
            (m, self.H), device=self.device, dtype=torch.bfloat16
        )
        stream_cases[1].fill_(1e-30)
        branch_cases[1].fill_(1e-12)
        stream_cases[2].fill_(448.0)
        branch_cases[2].fill_(448.0)
        stream_cases[3].fill_(60000.0)
        branch_cases[3].fill_(1000.0)
        stream_cases[4].normal_(-5.0, 1.0).abs_().neg_()
        branch_cases[4].normal_(-3.0, 1.0).abs_().neg_()
        stream_cases[5].fill_(1e-6)
        stream_cases[5, 4097] = 500.0
        branch_cases[5].fill_(1e-6)
        branch_cases[5, 13] = -500.0
        stream_cases[6, ::2] = 448.0
        stream_cases[6, 1::2] = -448.0
        branch_cases[6, ::2] = -448.0
        branch_cases[6, 1::2] = 448.0
        stream_cases[7].fill_(-0.0)
        branch_cases[7].fill_(-0.0)

        for fp8 in (True, False):
            ref = self._run_triton(stream_cases, branch_cases, fp8_out=fp8)
            ref_nat = self.op.forward_native(stream_cases, branch_cases)
            got = self.op.forward_triton(stream_cases, branch_cases, fp8_out=fp8)
            self.assertTrue(
                torch.isfinite(got[0]).all() and torch.isfinite(got[1]).all()
            )
            self.assertLessEqual(int(_ulp_bf16(got[0], ref_nat[0]).max().item()), 1)
            self.assertLessEqual(int(_ulp_fp32(got[1], ref_nat[1]).max().item()), 1)
            self.assertLessEqual(int(_ulp_bf16(got[0], ref[0]).max().item()), 1)
            if fp8:
                self.assertTrue(
                    torch.isfinite(got[3].float()).all()
                    and torch.isfinite(got[4]).all()
                )
                self.assertLessEqual(int(_ulp_fp8(got[3], ref[3]).max().item()), 1)
                self.assertLessEqual(int(_ulp_fp32(got[4], ref[4]).max().item()), 4)

    def test_unpooler_rowmajor_m16_m24_m32(self):
        from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as g

        gen = torch.Generator(device=self.device).manual_seed(0)
        w = (torch.randn((8192, 4096), device=self.device, generator=gen) * 0.02).to(
            torch.bfloat16
        )
        for m in (16, 24, 32):
            with self.subTest(m=m):
                x = torch.randn((m, 4096), device=self.device, generator=gen).to(
                    torch.bfloat16
                )
                self.assertTrue(g.rowmajor_gemm_applies(x, w))
                y = g.rowmajor_gemm(x, w)
                ref = F.linear(x, w)
                cos = F.cosine_similarity(
                    y.float().flatten(), ref.float().flatten(), dim=0
                ).item()
                rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
                self.assertGreaterEqual(cos, 0.99999)
                self.assertLess(rel, 1e-2)


if __name__ == "__main__":
    unittest.main()

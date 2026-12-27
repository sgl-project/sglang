"""Tests for fused BF16 MMA gate sigmoid+bias packed64 + route_packed_shared_amax."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.gemm.tiny_gemm import (
    can_use_tiny_gemm_sigmoid_bias_packed,
    tiny_gemm_bf16,
    tiny_gemm_sigmoid_bias_packed,
)
from sglang.kernels.ops.moe import fp8_block_decode_moe as fm
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-b200")


def _is_sm100_plus() -> bool:
    return torch.cuda.is_available() and fm.is_supported_arch()


class TestGateSigmoidBiasRoutePacked(unittest.TestCase):
    def test_shape_guards(self):
        self.assertTrue(fm.is_supported_shape(256, 16, 6144, 256))
        self.assertFalse(fm.is_fused_shared_supported_shape(256, 16, 6144, 256))
        self.assertTrue(fm.is_fused_shared_supported_shape(256, 15, 6144, 256))
        self.assertTrue(fm.is_fused_shared_supported_shape(256, 10, 6144, 256))
        self.assertTrue(fm.is_fused_shared_supported_shape(256, 8, 6144, 256))
        self.assertTrue(fm.is_packed_router_supported_shape(256, 8, 6144, 256))
        self.assertTrue(fm.is_packed_router_supported_shape(128, 8, 2048, 256))
        self.assertFalse(fm.is_packed_router_supported_shape(512, 8, 6144, 256))
        self.assertFalse(fm.is_packed_router_supported_shape(256, 16, 6144, 256))
        self.assertEqual(fm.PACKED_ROUTER_MAX_TOKENS, 32)

    @unittest.skipUnless(_is_sm100_plus(), "SM100/SM103/SM107 CUDA required")
    def test_bit_exact_parity_across_m_and_flags(self):
        device = torch.device("cuda")
        E, K, H, I = 256, 8, 6144, 256
        self.assertTrue(can_use_tiny_gemm_sigmoid_bias_packed(E, H, torch.bfloat16))
        g = torch.Generator(device=device).manual_seed(2026)
        w_gate = (
            torch.randn(E, H, dtype=torch.bfloat16, device=device, generator=g) * 0.02
        )
        bias = torch.randn(E, dtype=torch.float32, device=device, generator=g) * 0.1
        w13 = torch.randint(
            0, 60, (E, 2 * I, H), dtype=torch.uint8, device=device, generator=g
        )
        w13_sf = torch.randint(
            120, 125, (E, 2 * I, H // 32), dtype=torch.uint8, device=device, generator=g
        )
        w2 = torch.randint(
            0, 60, (E, H, I), dtype=torch.uint8, device=device, generator=g
        )
        w2_sf = torch.randint(
            120, 125, (E, H, I // 32), dtype=torch.uint8, device=device, generator=g
        )
        sh_w13 = torch.randint(
            0, 60, (2 * I, H), dtype=torch.uint8, device=device, generator=g
        )
        sh_w13_sf = torch.randint(
            120, 125, (2 * I, H // 32), dtype=torch.uint8, device=device, generator=g
        )
        sh_w2 = torch.randint(
            0, 60, (H, I), dtype=torch.uint8, device=device, generator=g
        )
        sh_w2_sf = torch.randint(
            120, 125, (H, I // 32), dtype=torch.uint8, device=device, generator=g
        )

        for M in (1, 2, 3, 4, 7, 8, 16, 32):
            x = (
                torch.randn(M, H, dtype=torch.bfloat16, device=device, generator=g)
                * 0.25
            )
            # Compare against MMA tiny_gemm_bf16 (use M>=2 slice if M==1 so MMA schedule matches)
            if M == 1:
                x2 = torch.cat([x, x], dim=0)
                logits_mma = tiny_gemm_bf16(x2, w_gate, out_dtype=torch.float32)[
                    :1
                ].contiguous()
            else:
                logits_mma = tiny_gemm_bf16(x, w_gate, out_dtype=torch.float32)

            packed_ka = tiny_gemm_sigmoid_bias_packed(x, w_gate, bias)
            self.assertEqual(packed_ka.dtype, torch.int64)
            self.assertEqual(packed_ka.shape, (M, E))

            for renorm, apply_scale in ((True, True), (True, False), (False, True)):
                with self.subTest(M=M, renorm=renorm, apply_scale=apply_scale):
                    g2_ref, eidx_ref, tw_ref, sh_ref = (
                        fm.fp8_block_decode_moe_fused_router_shared(
                            x,
                            logits_mma,
                            bias,
                            w13,
                            w13_sf,
                            w2,
                            w2_sf,
                            sh_w13,
                            sh_w13_sf,
                            sh_w2,
                            sh_w2_sf,
                            top_k=K,
                            renormalize=renorm,
                            routed_scaling_factor=2.5,
                            apply_scale=apply_scale,
                        )
                    )
                    g2_new, eidx_new, tw_new, sh_new = (
                        fm.fp8_block_decode_moe_packed_router_shared(
                            x,
                            packed_ka,
                            w13,
                            w13_sf,
                            w2,
                            w2_sf,
                            sh_w13,
                            sh_w13_sf,
                            sh_w2,
                            sh_w2_sf,
                            top_k=K,
                            renormalize=renorm,
                            routed_scaling_factor=2.5,
                            apply_scale=apply_scale,
                        )
                    )
                    self.assertTrue(torch.equal(eidx_new, eidx_ref))
                    self.assertTrue(torch.equal(tw_new, tw_ref))
                    self.assertTrue(torch.equal(g2_new, g2_ref))
                    self.assertTrue(torch.equal(sh_new, sh_ref))

    @unittest.skipUnless(_is_sm100_plus(), "SM100/SM103/SM107 CUDA required")
    def test_exact_ties_nan_floor_and_cuda_graph_replay(self):
        device = torch.device("cuda")
        E, K, H, I, M = 256, 8, 6144, 256, 4
        # Exact-tie test: identical zero weights & constant zero bias -> lowest expert ids 0..7 must win!
        w_gate = torch.zeros(E, H, dtype=torch.bfloat16, device=device)
        bias = torch.zeros(E, dtype=torch.float32, device=device)
        bias[0] = float("nan")  # NaN must floor to -1e30, so experts 1..8 win!
        w13 = torch.randint(0, 40, (E, 2 * I, H), dtype=torch.uint8, device=device)
        w13_sf = torch.full((E, 2 * I, H // 32), 122, dtype=torch.uint8, device=device)
        w2 = torch.randint(0, 40, (E, H, I), dtype=torch.uint8, device=device)
        w2_sf = torch.full((E, H, I // 32), 122, dtype=torch.uint8, device=device)
        sh_w13 = torch.randint(0, 40, (2 * I, H), dtype=torch.uint8, device=device)
        sh_w13_sf = torch.full((2 * I, H // 32), 122, dtype=torch.uint8, device=device)
        sh_w2 = torch.randint(0, 40, (H, I), dtype=torch.uint8, device=device)
        sh_w2_sf = torch.full((H, I // 32), 122, dtype=torch.uint8, device=device)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=device) * 0.25

        logits_ref = tiny_gemm_bf16(x, w_gate, out_dtype=torch.float32)
        g2_ref, eidx_ref, tw_ref, sh_ref = fm.fp8_block_decode_moe_fused_router_shared(
            x,
            logits_ref,
            bias,
            w13,
            w13_sf,
            w2,
            w2_sf,
            sh_w13,
            sh_w13_sf,
            sh_w2,
            sh_w2_sf,
            top_k=K,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_scale=True,
        )
        packed_ka = tiny_gemm_sigmoid_bias_packed(x, w_gate, bias)
        g2_new, eidx_new, tw_new, sh_new = fm.fp8_block_decode_moe_packed_router_shared(
            x,
            packed_ka,
            w13,
            w13_sf,
            w2,
            w2_sf,
            sh_w13,
            sh_w13_sf,
            sh_w2,
            sh_w2_sf,
            top_k=K,
            renormalize=True,
            routed_scaling_factor=2.5,
            apply_scale=True,
        )
        self.assertTrue(torch.equal(eidx_new, eidx_ref))
        self.assertTrue(torch.equal(tw_new, tw_ref))
        self.assertTrue(torch.equal(g2_new, g2_ref))

        # CUDA graph capture/replay stability check
        x_buf = x.clone()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            p_g = tiny_gemm_sigmoid_bias_packed(x_buf, w_gate, bias)
            g2_g, eidx_g, tw_g, sh_g = fm.fp8_block_decode_moe_packed_router_shared(
                x_buf,
                p_g,
                w13,
                w13_sf,
                w2,
                w2_sf,
                sh_w13,
                sh_w13_sf,
                sh_w2,
                sh_w2_sf,
                top_k=K,
                renormalize=True,
                routed_scaling_factor=2.5,
                apply_scale=True,
            )
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        # Tight back-to-back PDL stress (no intervening kernels between calls sharing workspace)
        g_tight = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_tight):
            for _ in range(4):
                g2_t, eidx_t, tw_t, _ = fm.fp8_block_decode_moe_packed_router_shared(
                    x_buf,
                    p_g,
                    w13,
                    w13_sf,
                    w2,
                    w2_sf,
                    sh_w13,
                    sh_w13_sf,
                    sh_w2,
                    sh_w2_sf,
                    top_k=K,
                    renormalize=True,
                    routed_scaling_factor=2.5,
                    apply_scale=True,
                )
        for _ in range(25):
            g_tight.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(eidx_t, eidx_ref))
        self.assertTrue(torch.equal(tw_t, tw_ref))
        self.assertTrue(torch.equal(g2_t, g2_ref))
        self.assertTrue(torch.equal(eidx_g, eidx_ref))
        self.assertTrue(torch.equal(tw_g, tw_ref))
        self.assertTrue(torch.equal(g2_g, g2_ref))


if __name__ == "__main__":
    unittest.main()

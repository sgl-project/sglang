"""gfx950 DFlash draft fused gate-up SiLU GEMM, small-M GEMMs, and mid-high attention tiles."""

import math
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")


def _rel_l2(out: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (out.float() - ref.float()).abs()
    return (
        diff.pow(2).sum().sqrt() / ref.float().pow(2).sum().sqrt().clamp_min(1e-12)
    ).item()


def _max_bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    ua = a.view(torch.uint16).int()
    ub = b.view(torch.uint16).int()
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), 0x8000 + ua)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), 0x8000 + ub)
    return int((oa - ob).abs().max().item())


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 (MI35x) only")
class TestDFlashDraftGemmAttnGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_rowmajor_gate_up_silu_mul_parity_and_fallback(self):
        from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
            rowmajor_gate_up_silu_mul,
            rowmajor_gate_up_silu_mul_applies,
            rowmajor_gemm,
            rowmajor_gemm_applies,
        )
        from sglang.srt.layers.activation import SiluAndMul

        dev = self.device
        torch.manual_seed(42)
        act = SiluAndMul()

        for n, k in ((14336, 8192), (7168, 8192)):
            w = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * (
                1.0 / math.sqrt(k)
            )
            for m in (16, 24, 32, 48, 56, 64, 96, 128):
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                self.assertTrue(rowmajor_gate_up_silu_mul_applies(x, w))
                out = rowmajor_gate_up_silu_mul(x, w)
                ref = act(F.linear(x, w))
                self.assertEqual(out.shape, (m, n // 2))
                self.assertEqual(out.dtype, torch.bfloat16)
                self.assertLess(_rel_l2(out, ref), 5e-3)
                if rowmajor_gemm_applies(x, w):
                    ref_rm = act(rowmajor_gemm(x, w))
                    self.assertLess(_rel_l2(out, ref_rm), 5e-3)
                    # Same-schedule BF16 accumulation matches within 1 BF16 ULP on SK=2 mode.
                    if (n, k, m) == (7168, 8192, 128):
                        self.assertLessEqual(_max_bf16_ulp(out, ref_rm), 1)
            for m in (256, 512, 640):
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                self.assertFalse(rowmajor_gate_up_silu_mul_applies(x, w))

    def test_draft_rowmajor_gemm_shapes_and_fallback(self):
        from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
            rowmajor_gemm,
            rowmajor_gemm_applies,
        )

        dev = self.device
        torch.manual_seed(7)
        cases = (
            (8192, 3584, (16, 24, 32, 48, 56, 64, 96, 128)),
            (7168, 8192, (16, 24, 32, 48, 56, 64, 96, 128)),
            (14336, 8192, (16, 32, 48, 64)),
            (2048, 40960, (16, 24, 32, 48, 56, 64)),
            (1024, 40960, (16, 24, 32)),
            (1280, 8192, (16, 24, 32, 48, 56, 64)),
        )
        for n, k, ms in cases:
            w = torch.randn((n, k), device=dev, dtype=torch.bfloat16) * (
                1.0 / math.sqrt(k)
            )
            for m in ms:
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                self.assertTrue(
                    rowmajor_gemm_applies(x, w), f"missing ROW_MAJOR ({n}, {k}, M={m})"
                )
                out = rowmajor_gemm(x, w)
                ref = F.linear(x, w)
                self.assertLess(_rel_l2(out, ref), 5e-3)
            for m in (256, 512, 640):
                x = torch.randn((m, k), device=dev, dtype=torch.bfloat16)
                self.assertFalse(rowmajor_gemm_applies(x, w))

    def test_dflash_block_splitkv_midhigh_tiles(self):
        from sglang.kernels.ops.attention.dflash_block_splitkv import (
            dflash_block_splitkv,
        )
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        dev = self.device
        torch.manual_seed(11)
        prefix_len = 2560
        sm_scale = 1.0 / math.sqrt(128.0)

        for kvh, bs_list in (
            (2, (7, 12, 16, 24, 32, 48, 64)),
            (1, (4, 16, 24, 32, 48, 64)),
        ):
            inc_splits = 8 if kvh == 2 else 16
            for bs in bs_list:
                q_rows = bs * 8
                q = torch.randn(
                    (q_rows, 8 * kvh, 128), device=dev, dtype=torch.bfloat16
                )
                ke = torch.randn((q_rows, kvh, 128), device=dev, dtype=torch.bfloat16)
                ve = torch.randn((q_rows, kvh, 128), device=dev, dtype=torch.bfloat16)
                kb = torch.randn(
                    (bs * prefix_len, kvh, 128), device=dev, dtype=torch.bfloat16
                ).to(torch.float8_e4m3fn)
                vb = torch.randn(
                    (bs * prefix_len, kvh, 128), device=dev, dtype=torch.bfloat16
                ).to(torch.float8_e4m3fn)
                cuq = torch.arange(0, q_rows + 1, 8, device=dev, dtype=torch.int32)
                cuk = torch.arange(
                    0, (bs + 1) * prefix_len, prefix_len, device=dev, dtype=torch.int32
                )
                ids = torch.arange(0, bs * prefix_len, device=dev, dtype=torch.int32)

                out_ref = torch.empty_like(q)
                dflash_block_splitkv(
                    q,
                    ke,
                    ve,
                    kb,
                    vb,
                    cuq,
                    cuk,
                    ids,
                    softmax_scale=sm_scale,
                    splits=inc_splits,
                    pv_bf16=True,
                    out=out_ref,
                    window_left=2048,
                    block_m=16,
                    block_n=128,
                )

                out_fwd = torch.empty_like(q)
                extend_attention_fwd(
                    q,
                    ke,
                    ve,
                    out_fwd,
                    kb,
                    vb,
                    cuq,
                    cuk,
                    ids,
                    None,
                    False,
                    None,
                    8,
                    1.0,
                    1.0,
                    sm_scale=sm_scale,
                    sliding_window_size=2048,
                )
                self.assertLess(
                    _rel_l2(out_fwd, out_ref),
                    5e-3,
                    f"dflash_block_splitkv tile mismatch for kvh={kvh} bs={bs}",
                )


if __name__ == "__main__":
    unittest.main()

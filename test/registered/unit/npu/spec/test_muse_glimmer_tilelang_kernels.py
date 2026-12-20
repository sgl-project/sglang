"""Regression tests for Ascend 950 (arch35) TileLang-Ascend Muse Glimmer kernels.

Covers softcap-exact BF16 argmax, sentinel-free NaN-safe topk16, arch35/UB/commit
contracts, and true cancellation-heavy BF16 residual-norm MXFP8 parity.
"""

from __future__ import annotations

import unittest
from unittest import mock

import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")

_IS_NPU = is_npu()


def _is_arch35() -> bool:
    if not _IS_NPU:
        return False
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return bool(is_npu_arch35())


@unittest.skipUnless(_is_arch35(), "Requires Ascend 950 (arch35) TileLang")
class TestMuseGlimmerTileLangKernels(unittest.TestCase):
    def test_softcap_saturated_argmax_parity(self):
        from sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang import (
            fused_bf16_argmax,
            fused_scale_softcap_to_fp32,
        )

        v_pad = 16448
        v_valid = 16384
        softcap = 50.0
        scale = 1.0
        x = torch.full((6, v_pad), -10.0, dtype=torch.bfloat16, device="npu")
        x[0, 0] = 512.0
        x[0, 1] = 516.0
        x[1, 42] = 512.0
        x[1, 9000] = 520.0
        x[2, 12345] = 12.5
        x[2, 100] = 12.25
        x[3, 777] = 8.0
        x[3, 10000] = 8.0
        x[4, :] = float("-inf")
        x[5, 300] = 2.0
        x[5, v_valid + 5] = 1000.0

        mat = fused_scale_softcap_to_fp32(x, v_valid, scale, softcap)
        ref = torch.argmax(mat, dim=-1).cpu()
        got = fused_bf16_argmax(x, v_valid, logit_scale=scale, softcap=softcap).cpu()
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
        self.assertEqual(got[0].item(), 0)
        self.assertEqual(got[1].item(), 42)
        self.assertEqual(got[4].item(), 0)
        self.assertEqual(got[5].item(), 300)

        pt_ref = (
            softcap * torch.tanh(x[:, :v_valid].float() * scale / softcap)
        ).argmax(dim=-1).cpu()
        torch.testing.assert_close(got, pt_ref, rtol=0, atol=0)

    def test_topk16_nonfinite_rows_no_sentinels_or_nans(self):
        from sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang import (
            fused_bf16_topk16,
        )

        rows, v_valid = 24, 4096
        x = torch.randn((rows, v_valid), dtype=torch.bfloat16, device="npu")
        x[0, :] = float("-inf")
        x[1, :] = float("-inf")
        x[1, [100, 500, 1000, 2000, 3000]] = torch.tensor(
            [1.0, 5.0, 3.0, 5.0, 2.0], dtype=torch.bfloat16, device="npu"
        )
        x[2, :] = float("-inf")
        x[2, [0, 2, 4]] = torch.tensor(
            [10.0, 20.0, 15.0], dtype=torch.bfloat16, device="npu"
        )
        x[3, :] = -1.0
        x[3, 10:20] = float("nan")
        x[3, 200:220] = torch.arange(20, dtype=torch.bfloat16, device="npu") + 5.0
        x[4, :] = float("nan")
        x[5, :] = float("-inf")
        x[5, 0:10] = float("nan")
        x[5, [100, 200, 300, 400, 500]] = torch.tensor(
            [2.0, 8.0, 4.0, 6.0, 1.0], dtype=torch.bfloat16, device="npu"
        )

        vals, ids = fused_bf16_topk16(x, 16, v_valid)
        torch.npu.synchronize()
        ids_cpu = ids.cpu()
        vals_cpu = vals.cpu()
        self.assertTrue(torch.all((ids_cpu >= 0) & (ids_cpu < v_valid)).item())
        self.assertFalse(torch.isnan(vals_cpu).any().item())
        for r in range(rows):
            self.assertEqual(
                len(set(ids_cpu[r].tolist())), 16, f"duplicate ids in row {r}"
            )
        self.assertEqual(ids_cpu[1, :5].tolist(), [500, 2000, 1000, 3000, 100])
        self.assertTrue(torch.all(torch.isneginf(vals_cpu[1, 5:])).item())
        self.assertEqual(ids_cpu[2, :3].tolist(), [2, 4, 0])
        self.assertEqual(ids_cpu[3].tolist(), list(range(219, 203, -1)))
        self.assertTrue(torch.all(torch.isneginf(vals_cpu[4])).item())
        self.assertEqual(ids_cpu[5, :5].tolist(), [200, 400, 300, 100, 500])
        self.assertTrue(torch.all(torch.isneginf(vals_cpu[5, 5:])).item())
        ref_v, _ = torch.topk(x[6:].float(), 16, dim=-1)
        torch.testing.assert_close(vals_cpu[6:].float(), ref_v.cpu(), rtol=0, atol=0)

    def test_tilelang_arch35_ub_and_commit_guards(self):
        from sglang.srt.hardware_backend.npu.modules import (
            muse_glimmer_tilelang as tl_mod,
        )

        tl_mod.is_tilelang_available.cache_clear()
        try:
            with mock.patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            ):
                self.assertFalse(tl_mod.is_tilelang_available())
                x = torch.zeros((4, 64), dtype=torch.bfloat16, device="npu")
                coef = torch.zeros((4, 4, 8), dtype=torch.bfloat16, device="npu")
                base = torch.zeros((2, 64), dtype=torch.bfloat16, device="npu")
                self.assertIsNone(tl_mod.fused_bf16_argmax(x, 64))
                self.assertIsNone(
                    tl_mod.tilelang_dflash_grouped_conv(x, coef, base, 0, 4, 8, 2)
                )
        finally:
            tl_mod.is_tilelang_available.cache_clear()

        big = torch.zeros((1, 16384), dtype=torch.bfloat16, device="npu")
        w_big = torch.ones((16384,), dtype=torch.bfloat16, device="npu")
        coef_big = torch.zeros((1, 4, 1024), dtype=torch.bfloat16, device="npu")
        base_big = torch.zeros((2, 16384), dtype=torch.bfloat16, device="npu")
        self.assertIsNone(
            tl_mod.fused_postnorm_add_prenorm_mxquant(big, big, w_big, w_big, 1e-6, 1e-6)
        )
        self.assertIsNone(
            tl_mod.tilelang_dflash_grouped_conv(
                big, coef_big, base_big, 0, 16, 16, 2
            )
        )

        kv_all = torch.ones((2, 256), dtype=torch.bfloat16, device="npu")
        pos = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        cs = torch.ones((4, 128), dtype=torch.bfloat16, device="npu")
        kw = torch.ones((128,), dtype=torch.bfloat16, device="npu")
        kc = torch.full((4, 1, 1, 128), -5.0, dtype=torch.bfloat16, device="npu")
        vc = torch.full_like(kc, -5.0)
        loc = torch.tensor([1, 2], dtype=torch.int64, device="npu")
        zero_commit = torch.tensor([0], dtype=torch.int32, device="npu")
        ok = tl_mod.fused_draft_kv_knorm_rope_store(
            kv_all,
            0,
            pos,
            cs,
            kw,
            kc,
            vc,
            loc,
            1,
            128,
            1e-6,
            commit_lens=zero_commit,
            block_size=0,
        )
        self.assertFalse(ok)
        self.assertTrue(torch.all(kc == -5.0).item())
        self.assertTrue(torch.all(vc == -5.0).item())

    def test_fused_residual_norm_true_cancellation_bf16_parity(self):
        from sglang.srt.hardware_backend.npu.modules.muse_glimmer_tilelang import (
            fused_postnorm_add_prenorm_mxquant,
        )

        rows, hidden = 4, 256
        torch.manual_seed(0)
        residual = torch.ones((rows, hidden), dtype=torch.bfloat16, device="npu")
        delta = (
            -torch.ones((rows, hidden), device="npu")
            + torch.randn((rows, hidden), device="npu") * 0.02
        ).to(torch.bfloat16)
        w_post = torch.ones((hidden,), dtype=torch.bfloat16, device="npu")
        w_pre = torch.ones((hidden,), dtype=torch.bfloat16, device="npu")
        eps = 1e-6

        (qx, xs), res_out = fused_postnorm_add_prenorm_mxquant(
            delta, residual, w_post, w_pre, eps, eps
        )
        torch.npu.synchronize()

        d_f = delta.float()
        d_norm = (
            d_f
            * torch.rsqrt(d_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            * w_post.float()
        )
        res_ref = (residual.float() + d_norm).to(torch.bfloat16)
        torch.testing.assert_close(res_out.cpu(), res_ref.cpu(), rtol=0, atol=0)

        r_f = res_ref.float()
        pre_ref = (
            r_f
            * torch.rsqrt(r_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            * w_pre.float()
        )
        xs_u8 = xs.view(rows, hidden // 32).cpu().to(torch.int32)
        scales = torch.pow(2.0, (xs_u8 - 127).float()).repeat_interleave(32, dim=-1)
        deq = qx.cpu().float() * scales
        max_rel = (
            ((deq - pre_ref.cpu()).abs() / (pre_ref.cpu().abs().clamp_min(1e-2)))
            .max()
            .item()
        )
        self.assertLess(max_rel, 0.15)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for fused_moe_router_shim / cudacore / tensorcore kernels."""

import unittest

import torch

from sglang.kernels.ops.moe.router import (
    fused_moe_router_cudacore,
    fused_moe_router_shim,
    fused_moe_router_tensorcore,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _ref_router(
    x: torch.Tensor,
    w: torch.Tensor,
    topk: int,
    softcap: float = 0.0,
    bias: torch.Tensor | None = None,
):
    logits = x.double() @ w.double().T
    if softcap != 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    if bias is not None:
        logits = logits + bias.double()
    probs = torch.softmax(logits, dim=-1)
    vals, idx = torch.topk(probs, topk, dim=-1)
    return vals, idx


class TestMoeRouterBugs(CustomTestCase):
    def test_topk_gt_2_routes_safely_through_shim(self):
        torch.manual_seed(0)
        for bs, E, H, topk in [(512, 16, 256, 4), (64, 24, 512, 6), (8, 8, 256, 3)]:
            with self.subTest(bs=bs, E=E, H=H, topk=topk):
                x = torch.randn((bs, H), device="cuda", dtype=torch.bfloat16)
                w = torch.randn((E, H), device="cuda", dtype=torch.bfloat16)
                weights, ids = fused_moe_router_shim(
                    moe_softcapping=30.0,
                    hidden_states=x,
                    gating_output=w,
                    topk=topk,
                    renormalize=False,
                )
                ref_w, ref_id = _ref_router(x, w, topk, softcap=30.0)
                torch.testing.assert_close(
                    weights.double(), ref_w, atol=2e-2, rtol=2e-2
                )
                # Ties only happen at equal weights; check gathered reference probs match
                self.assertEqual(ids.shape, (bs, topk))
                self.assertTrue(((ids >= 0) & (ids < E)).all())

    def test_non_power_of_2_num_experts_cudacore_and_tensorcore(self):
        torch.manual_seed(1)
        for E in (3, 6, 12, 24, 48, 60):
            # Cudacore path (small bs, non-multiple-of-256 H)
            x_cc = torch.randn((7, 192), device="cuda", dtype=torch.float32)
            w_cc = torch.randn((E, 192), device="cuda", dtype=torch.float32)
            bias_cc = torch.randn((E,), device="cuda", dtype=torch.float32)
            for topk in (1, 2, min(3, E)):
                with self.subTest(path="cudacore", E=E, topk=topk):
                    tw, ti = fused_moe_router_cudacore(
                        x_cc,
                        w_cc,
                        topk=topk,
                        moe_softcapping=30.0,
                        correction_bias=bias_cc,
                    )
                    ref_w, ref_id = _ref_router(
                        x_cc, w_cc, topk, softcap=30.0, bias=bias_cc
                    )
                    torch.testing.assert_close(tw.double(), ref_w, atol=1e-5, rtol=1e-4)
                    self.assertTrue(torch.equal(ti.long(), ref_id))

            # Tensorcore path via shim (bs=512, H=256, topk=2)
            # bf16 inputs are represented exactly in TF32 tl.dot on Hopper/Ampere.
            x_tc = torch.randn((512, 256), device="cuda", dtype=torch.bfloat16) * 0.2
            w_tc = torch.randn((E, 256), device="cuda", dtype=torch.bfloat16) * 0.2
            bias_tc = torch.randn((E,), device="cuda", dtype=torch.float32) * 0.1
            with self.subTest(path="tensorcore", E=E):
                tw, ti = fused_moe_router_shim(
                    moe_softcapping=30.0,
                    hidden_states=x_tc,
                    gating_output=w_tc,
                    topk=2,
                    renormalize=False,
                    correction_bias=bias_tc,
                )
                ref_w, ref_id = _ref_router(x_tc, w_tc, 2, softcap=30.0, bias=bias_tc)
                torch.testing.assert_close(tw.double(), ref_w, atol=1e-4, rtol=1e-3)
                self.assertTrue(torch.equal(ti.long(), ref_id))

    def test_strided_sliced_transposed_and_broadcast_inputs(self):
        torch.manual_seed(2)
        # 1. Row-strided slices (stride(0) > hidden_dim)
        x_parent = torch.randn((512, 512), device="cuda", dtype=torch.float32)
        w_parent = torch.randn((24, 512), device="cuda", dtype=torch.float32)
        bias_parent = torch.randn((48,), device="cuda", dtype=torch.float32)

        x_slice_cc = x_parent[:16, :256]
        w_slice_cc = w_parent[:12, :256]
        bias_slice_cc = bias_parent[::4]  # stride 4, length 12
        tw_cc, ti_cc = fused_moe_router_cudacore(
            x_slice_cc,
            w_slice_cc,
            topk=3,
            moe_softcapping=0.0,
            correction_bias=bias_slice_cc,
        )
        ref_w_cc, ref_id_cc = _ref_router(
            x_slice_cc, w_slice_cc, 3, softcap=0.0, bias=bias_slice_cc
        )
        torch.testing.assert_close(tw_cc.double(), ref_w_cc, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.equal(ti_cc.long(), ref_id_cc))

        x_parent_tc = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16) * 0.2
        w_parent_tc = torch.randn((24, 512), device="cuda", dtype=torch.bfloat16) * 0.2
        x_slice_tc = x_parent_tc[:, :256]
        w_slice_tc = w_parent_tc[:, :256]
        bias_slice_tc = bias_parent[::2] * 0.1  # stride 2, length 24
        tw_tc, ti_tc = fused_moe_router_shim(
            moe_softcapping=0.0,
            hidden_states=x_slice_tc,
            gating_output=w_slice_tc,
            topk=2,
            renormalize=False,
            correction_bias=bias_slice_tc,
        )
        ref_w_tc, ref_id_tc = _ref_router(
            x_slice_tc, w_slice_tc, 2, softcap=0.0, bias=bias_slice_tc
        )
        torch.testing.assert_close(tw_tc.double(), ref_w_tc, atol=1e-4, rtol=1e-3)
        self.assertTrue(torch.equal(ti_tc.long(), ref_id_tc))

        # 2. Inner-strided (transposed) tensors
        x_t = torch.randn((256, 16), device="cuda", dtype=torch.float32).T
        w_t = torch.randn((256, 12), device="cuda", dtype=torch.float32).T
        tw_t, ti_t = fused_moe_router_cudacore(x_t, w_t, topk=2, moe_softcapping=0.0)
        ref_w_t, ref_id_t = _ref_router(x_t, w_t, 2, softcap=0.0)
        torch.testing.assert_close(tw_t.double(), ref_w_t, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.equal(ti_t.long(), ref_id_t))

        # 3. Broadcast view (stride(0) == 0) — previously caused OOB global reads
        base = torch.randn((1, 64), device="cuda", dtype=torch.bfloat16)
        x_exp = base.expand(32, 64)
        w_exp = torch.randn((8, 64), device="cuda", dtype=torch.bfloat16)
        tw_exp, ti_exp = fused_moe_router_cudacore(
            x_exp, w_exp, topk=2, moe_softcapping=0.0
        )
        ref_w_exp, ref_id_exp = _ref_router(x_exp, w_exp, 2, softcap=0.0)
        torch.testing.assert_close(tw_exp.double(), ref_w_exp, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(ti_exp.long(), ref_id_exp))

    def test_neginf_correction_bias_produces_no_nan(self):
        torch.manual_seed(3)
        # Cudacore with topk=4 and masked experts (-inf)
        x_cc = torch.randn((8, 256), device="cuda", dtype=torch.float32)
        w_cc = torch.randn((12, 256), device="cuda", dtype=torch.float32)
        bias_cc = torch.zeros(12, device="cuda", dtype=torch.float32)
        bias_cc[0] = float("-inf")
        bias_cc[5] = float("-inf")
        tw_cc, ti_cc = fused_moe_router_cudacore(
            x_cc, w_cc, topk=4, moe_softcapping=30.0, correction_bias=bias_cc
        )
        self.assertTrue(torch.isfinite(tw_cc).all())
        ref_w_cc, ref_id_cc = _ref_router(x_cc, w_cc, 4, softcap=30.0, bias=bias_cc)
        torch.testing.assert_close(tw_cc.double(), ref_w_cc, atol=1e-5, rtol=1e-4)
        self.assertTrue(torch.equal(ti_cc.long(), ref_id_cc))

        # Tensorcore with topk=2 and masked expert (-inf), plus bf16 bias dtype
        x_tc = torch.randn((512, 256), device="cuda", dtype=torch.bfloat16)
        w_tc = torch.randn((24, 256), device="cuda", dtype=torch.bfloat16)
        bias_tc = torch.zeros(24, device="cuda", dtype=torch.bfloat16)
        bias_tc[0] = float("-inf")
        bias_tc[7] = float("-inf")
        tw_tc, ti_tc = fused_moe_router_shim(
            moe_softcapping=30.0,
            hidden_states=x_tc,
            gating_output=w_tc,
            topk=2,
            renormalize=False,
            correction_bias=bias_tc,
        )
        self.assertTrue(torch.isfinite(tw_tc).all())
        self.assertTrue(((ti_tc != 0) & (ti_tc != 7)).all())

    def test_int64_pointer_offsets_above_2pow31(self):
        # 524,289 * 4,096 = 2,147,487,744 > 2^31 - 1 (~4.3 GB in bf16)
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 6 * 1024**3:
            self.skipTest("Requires >= 6 GiB free GPU memory for >2^31 offset test")

        bs = 524_289
        hidden = 4096
        num_experts = 8
        x = torch.zeros((bs, hidden), device="cuda", dtype=torch.bfloat16)
        x[-1, 0] = 2.0
        w = torch.zeros((num_experts, hidden), device="cuda", dtype=torch.bfloat16)
        w[:, 0] = torch.arange(num_experts, device="cuda", dtype=torch.bfloat16)

        # Cudacore path
        tw_cc, ti_cc = fused_moe_router_cudacore(x, w, topk=2, moe_softcapping=0.0)
        torch.cuda.synchronize()
        self.assertEqual(int(ti_cc[-1, 0].item()), 7)
        self.assertEqual(int(ti_cc[-1, 1].item()), 6)
        self.assertTrue(torch.isfinite(tw_cc[-1]).all())

        # Tensorcore path via shim
        tw_tc, ti_tc = fused_moe_router_shim(
            moe_softcapping=0.0,
            hidden_states=x,
            gating_output=w,
            topk=2,
            renormalize=False,
        )
        torch.cuda.synchronize()
        self.assertEqual(int(ti_tc[-1, 0].item()), 7)
        self.assertEqual(int(ti_tc[-1, 1].item()), 6)
        self.assertTrue(torch.isfinite(tw_tc[-1]).all())

    def test_empty_batch_and_invalid_topk_guards(self):
        x0 = torch.empty((0, 256), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((12, 256), device="cuda", dtype=torch.bfloat16)

        for fn in (
            lambda: fused_moe_router_cudacore(x0, w, topk=2, moe_softcapping=0.0),
            lambda: fused_moe_router_tensorcore(
                x0,
                w,
                topk=2,
                moe_softcapping=0.0,
                BLOCK_SIZE_M=32,
                BLOCK_SIZE_N=16,
                BLOCK_SIZE_K=256,
            ),
            lambda: fused_moe_router_shim(0.0, x0, w, topk=4, renormalize=False),
        ):
            tw, ti = fn()
            self.assertEqual(tw.shape[0], 0)
            self.assertEqual(ti.shape[0], 0)
            self.assertEqual(tw.dtype, torch.float32)
            self.assertEqual(ti.dtype, torch.int32)

        x1 = torch.randn((4, 256), device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            fused_moe_router_shim(0.0, x1, w, topk=0, renormalize=False)
        with self.assertRaises(AssertionError):
            fused_moe_router_shim(0.0, x1, w, topk=13, renormalize=False)


if __name__ == "__main__":
    unittest.main()

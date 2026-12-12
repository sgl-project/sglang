"""The Grok router softcap c * tanh(x / c) must stay finite for large finite logits,
in both the CUDA-core and the tensor-core kernel."""

import unittest

import torch

from sglang.kernels.ops.moe.router import (
    fused_moe_router_cudacore,
    fused_moe_router_shim,
    fused_moe_router_tensorcore,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

SOFTCAP = 30.0
TOPK = 2
NUM_EXPERTS = 8
HIDDEN = 256


def _reference_router(x, weight, topk, softcap=0.0, correction_bias=None):
    logits = x.double() @ weight.double().T
    if softcap != 0.0:
        logits = softcap * torch.tanh(logits / softcap)
    if correction_bias is not None:
        logits = logits + correction_bias.double()
    probs = logits.softmax(-1)
    return probs.topk(topk, dim=-1)


class TestMoeRouterSoftcap(CustomTestCase):
    def test_large_logits_stay_finite(self):
        # 1 token takes the CUDA-core kernel, 512 tokens the tensor-core kernel
        for bs in (1, 512):
            with self.subTest(bs=bs):
                x = torch.zeros(bs, HIDDEN, device="cuda")
                x[:, 0] = 1
                weight = torch.zeros(NUM_EXPERTS, HIDDEN, device="cuda")
                weight[:, 0] = torch.arange(NUM_EXPERTS, dtype=torch.float32)
                # |x| / c = 50 overflows exp(2x/c) in fp32 for both signs
                weight[0, 0] = 1500
                weight[1, 0] = -1500

                weights, ids = fused_moe_router_shim(
                    moe_softcapping=SOFTCAP,
                    hidden_states=x,
                    gating_output=weight,
                    topk=TOPK,
                    renormalize=False,
                )

                expected = _reference_router(x, weight, TOPK, softcap=SOFTCAP)
                torch.testing.assert_close(
                    weights.double(), expected.values, atol=1e-6, rtol=1e-5
                )
                self.assertTrue(torch.equal(ids.long(), expected.indices))

    def test_shim_topk_gt_2_falls_back_to_cudacore(self):
        torch.manual_seed(0)
        x = torch.randn((512, HIDDEN), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((16, HIDDEN), device="cuda", dtype=torch.bfloat16)
        weights, ids = fused_moe_router_shim(0.0, x, w, topk=4, renormalize=False)
        expected = _reference_router(x, w, 4)
        torch.testing.assert_close(
            weights.double(), expected.values, atol=1e-2, rtol=1e-2
        )
        self.assertTrue(torch.equal(ids.long(), expected.indices))

    def test_non_power_of_two_num_experts(self):
        torch.manual_seed(1)
        cases = [
            (1, 4, 64, 1),
            (3, 4, 200, 2),
            (12, 4, 200, 4),
            (24, 512, 256, 2),
            (48, 64, 256, 2),
            (60, 16, 256, 2),
        ]
        for num_experts, bs, hidden_dim, topk in cases:
            with self.subTest(num_experts=num_experts, bs=bs, topk=topk):
                x = torch.randn((bs, hidden_dim), device="cuda", dtype=torch.bfloat16)
                w = torch.randn(
                    (num_experts, hidden_dim), device="cuda", dtype=torch.bfloat16
                )
                bias = torch.randn((num_experts,), device="cuda", dtype=torch.bfloat16)
                expected = _reference_router(
                    x, w, topk, softcap=SOFTCAP, correction_bias=bias
                )
                for weights, ids in (
                    fused_moe_router_shim(
                        SOFTCAP, x, w, topk, False, correction_bias=bias
                    ),
                    fused_moe_router_cudacore(
                        x, w, topk, SOFTCAP, correction_bias=bias
                    ),
                ):
                    torch.testing.assert_close(
                        weights.double(), expected.values, atol=1e-2, rtol=1e-2
                    )
                    self.assertTrue(torch.equal(ids.long(), expected.indices))

    def test_strided_and_broadcast_inputs(self):
        torch.manual_seed(2)
        buf_x = torch.randn((512, 512), device="cuda", dtype=torch.bfloat16)
        buf_w = torch.randn((32, 512), device="cuda", dtype=torch.bfloat16)
        buf_b = torch.randn((32,), device="cuda", dtype=torch.float32)

        x_slice = buf_x[:, ::2]
        w_slice = buf_w[::2, :256]
        b_slice = buf_b[::2]

        tw_s, ti_s = fused_moe_router_cudacore(x_slice[:16], w_slice, 4, 0.0, b_slice)
        tw_c, ti_c = fused_moe_router_cudacore(
            x_slice[:16].contiguous(),
            w_slice.contiguous(),
            4,
            0.0,
            b_slice.contiguous(),
        )
        self.assertTrue(torch.equal(tw_s, tw_c))
        self.assertTrue(torch.equal(ti_s, ti_c))

        tw_s, ti_s = fused_moe_router_shim(0.0, x_slice, w_slice, 2, False, b_slice)
        tw_c, ti_c = fused_moe_router_shim(
            0.0,
            x_slice.contiguous(),
            w_slice.contiguous(),
            2,
            False,
            b_slice.contiguous(),
        )
        self.assertTrue(torch.equal(tw_s, tw_c))
        self.assertTrue(torch.equal(ti_s, ti_c))

        base = torch.randn((2, 256), device="cuda", dtype=torch.bfloat16)
        x_bcast = base[:1].expand(512, 256)
        w = torch.randn((16, 256), device="cuda", dtype=torch.bfloat16)
        for fn in (
            lambda a: fused_moe_router_cudacore(a[:32], w, 2, 0.0),
            lambda a: fused_moe_router_shim(0.0, a, w, 2, False),
        ):
            tw_b, ti_b = fn(x_bcast)
            tw_c, ti_c = fn(x_bcast.contiguous())
            self.assertTrue(torch.equal(tw_b, tw_c))
            self.assertTrue(torch.equal(ti_b, ti_c))

    def test_neg_inf_correction_bias_no_nan(self):
        torch.manual_seed(3)
        x = torch.randn((512, HIDDEN), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((16, HIDDEN), device="cuda", dtype=torch.bfloat16)
        bias = torch.zeros(16, device="cuda", dtype=torch.bfloat16)
        bias[0] = float("-inf")
        bias[5] = float("-inf")

        tw_tc, ti_tc = fused_moe_router_shim(
            0.0, x, w, topk=2, renormalize=False, correction_bias=bias
        )
        expected_tc = _reference_router(x, w, 2, correction_bias=bias)
        self.assertFalse(torch.isnan(tw_tc).any())
        torch.testing.assert_close(
            tw_tc.double(), expected_tc.values, atol=1e-2, rtol=1e-2
        )

        tw_cc, ti_cc = fused_moe_router_cudacore(
            x[:16], w, topk=4, moe_softcapping=0.0, correction_bias=bias
        )
        expected_cc = _reference_router(x[:16], w, 4, correction_bias=bias)
        self.assertFalse(torch.isnan(tw_cc).any())
        torch.testing.assert_close(
            tw_cc.double(), expected_cc.values, atol=1e-2, rtol=1e-2
        )
        self.assertTrue(torch.equal(ti_cc.long(), expected_cc.indices))

    def test_int64_pointer_offsets_large_batch(self):
        free_mem, _ = torch.cuda.mem_get_info()
        if free_mem < 6 * 1024**3:
            self.skipTest(
                "Need >= 6 GiB free GPU memory for int32 offset overflow test"
            )
        bs = 524_289
        hidden_dim = 4096
        x = torch.zeros((bs, hidden_dim), device="cuda", dtype=torch.bfloat16)
        x[-1, 0] = 1.0
        w = torch.zeros((8, hidden_dim), device="cuda", dtype=torch.bfloat16)
        w[3, 0] = 5.0
        w[7, 0] = 2.0

        _, ids_cc = fused_moe_router_cudacore(x, w, topk=2, moe_softcapping=0.0)
        torch.cuda.synchronize()
        self.assertEqual(ids_cc[-1].tolist(), [3, 7])

        _, ids_tc = fused_moe_router_shim(0.0, x, w, topk=2, renormalize=False)
        torch.cuda.synchronize()
        self.assertEqual(ids_tc[-1].tolist(), [3, 7])

    def test_empty_batch_and_input_validation(self):
        x0 = torch.empty((0, HIDDEN), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((NUM_EXPERTS, HIDDEN), device="cuda", dtype=torch.bfloat16)
        for tw, ti in (
            fused_moe_router_cudacore(x0, w, 2, 0.0),
            fused_moe_router_tensorcore(x0, w, 2, 0.0, 32, 16, HIDDEN),
            fused_moe_router_shim(0.0, x0, w, 2, False),
        ):
            self.assertEqual(tw.shape, (0, 2))
            self.assertEqual(tw.dtype, torch.float32)
            self.assertEqual(ti.shape, (0, 2))
            self.assertEqual(ti.dtype, torch.int32)

        with self.assertRaises(AssertionError):
            fused_moe_router_shim(0.0, x0, w, 0, False)
        with self.assertRaises(AssertionError):
            fused_moe_router_shim(0.0, x0, w, NUM_EXPERTS + 1, False)
        with self.assertRaises(AssertionError):
            fused_moe_router_shim(
                0.0, x0, w, 2, False, correction_bias=torch.zeros(7, device="cuda")
            )
        with self.assertRaises(AssertionError):
            fused_moe_router_shim(
                0.0,
                x0,
                w,
                2,
                False,
                correction_bias=torch.zeros((NUM_EXPERTS, 1), device="cuda"),
            )


if __name__ == "__main__":
    unittest.main()

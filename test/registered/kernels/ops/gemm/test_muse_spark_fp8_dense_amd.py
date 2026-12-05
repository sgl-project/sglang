"""The ROCm Muse Spark dense-FP8 kernels run in the arch's FP8 format.

On gfx94x aiter's CK a8w8 GEMM accepts only e4m3fnuz; the prefill pooler /
unpooler and Ulysses projections used to hand it e4m3fn and raised at the first
extend of 2048+ tokens. Each kernel is checked against a BF16 reference.
"""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@unittest.skipUnless(is_hip(), "ROCm only")
class TestMuseSparkFp8DenseAmd(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import fp8w_small_m_gemm as small
        from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype

        cls.small = small
        cls.F8 = small.F8
        assert cls.F8 is fp8_dtype

    def _weight(self, n: int, k: int, gen) -> torch.Tensor:
        return (torch.randn(n, k, device="cuda", generator=gen) * 0.02).to(
            torch.bfloat16
        )

    def test_prefill_gemm_matches_bf16(self):
        """The pooler / unpooler / gathered Ulysses shapes at prefill widths (the 2048+ token crash)."""
        from sglang.kernels.ops.gemm.fp8_prefill_gemm import (
            fp8_prefill_gemm,
            fp8_prefill_gemm_applies,
            quantize_head_rows_fp8,
            quantize_rows_fp8,
        )

        gen = torch.Generator(device="cuda").manual_seed(0)
        for n, k, m in (
            (4096, 8192, 2048),
            (8192, 4096, 4096),
            (18432, 8192, 1024),
            (8192, 8192, 4096),
        ):
            with self.subTest(n=n, k=k, m=m):
                w = self._weight(n, k, gen)
                x = torch.randn(m, k, device="cuda", generator=gen).to(torch.bfloat16)
                wfp8 = self.small.quantize_weight(w)
                self.assertIs(wfp8[0].dtype, self.F8)
                self.assertTrue(fp8_prefill_gemm_applies(x, wfp8))
                xq, xs = quantize_rows_fp8(x)
                self.assertIs(xq.dtype, self.F8)
                self.assertFalse(torch.isnan(xq.float()).any())
                y = fp8_prefill_gemm(xq, xs, wfp8)
                self.assertLess(_rel(y, x @ w.T), 0.05)
        # Ulysses O input layout [W, M, HW]
        heads = torch.randn(8, 2048, 1024, device="cuda", generator=gen).to(
            torch.bfloat16
        )
        flat = heads.transpose(0, 1).reshape(2048, 8192)
        xq, xs = quantize_head_rows_fp8(heads)
        xq2, xs2 = quantize_rows_fp8(flat)
        self.assertTrue(torch.equal(xq.view(torch.uint8), xq2.view(torch.uint8)))
        self.assertTrue(torch.equal(xs, xs2))

    def test_row_quant_matches_torch(self):
        from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_rows_fp8

        gen = torch.Generator(device="cuda").manual_seed(1)
        x = torch.randn(3000, 8192, device="cuda", generator=gen).to(torch.bfloat16)
        x[5] = 0
        xq, xs = quantize_rows_fp8(x)
        rq, rs = self.small.quantize_rows(x)
        # all-zero row: the kernel's fp32 floor 1e-20 divided by F8_MAX, compared in fp32
        floor_scale = torch.tensor(1e-20, dtype=torch.float32) / torch.tensor(
            self.small.F8_MAX, dtype=torch.float32
        )
        torch.testing.assert_close(xs[5].cpu(), floor_scale, rtol=1e-6, atol=0)
        self.assertEqual(torch.count_nonzero(xq[5].float()).item(), 0)
        self.assertTrue(torch.allclose(xs[:5], rs[:5], rtol=1e-6))
        self.assertLessEqual(xq.float().abs().max().item(), self.small.F8_MAX)
        self.assertLess(_rel(xq.float() * xs[:, None], x), 0.05)

    def test_joint_router_pooler_fp8_matches_bf16_joint(self):
        """Compare upstream gfx950 FP8 joint projections against the BF16 joint form."""
        from sglang.kernels.ops.moe.router_pooler_topk import (
            _fp8_joint_runs_here,
            joint_router_pooler_fp8_applies,
            joint_router_pooler_topk_fp8,
            pack_joint_router_pooler_weight,
            quantize_joint_pooler,
        )

        if not _fp8_joint_runs_here():
            self.skipTest(
                "Upstream FP8 joint kernel is gfx950-only; gfx94 uses BF16 fallback"
            )

        gen = torch.Generator(device="cuda").manual_seed(2)
        router = (torch.randn(8192, 256, device="cuda", generator=gen) * 0.02).float()
        pooler = self._weight(4096, 8192, gen)
        packed = pack_joint_router_pooler_weight(router, pooler)
        pooler_fp8 = quantize_joint_pooler(packed)
        bias = torch.zeros(256, device="cuda")
        norm = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
        for m in (17, 48, 64, 128, 512):
            with self.subTest(m=m):
                x = torch.randn(m, 8192, device="cuda", generator=gen).to(
                    torch.bfloat16
                )
                xq, xs = self.small.quantize_rows(x)
                self.assertTrue(joint_router_pooler_fp8_applies(xq, packed, pooler_fp8))
                scores, ids, expert_input = joint_router_pooler_topk_fp8(
                    xq, xs, x, packed, pooler_fp8, bias, norm, 1.0, 1.0, 1e-6
                )
                ref = x.float() @ pooler.float().T
                ref = ref * torch.rsqrt(ref.pow(2).mean(-1, keepdim=True) + 1e-6)
                self.assertLess(_rel(expert_input, ref), 0.05)
                ref_ids = torch.topk(
                    torch.sigmoid(x.float() @ router), 8, dim=-1
                ).indices
                agree = (
                    torch.sort(ids.long(), -1).values == torch.sort(ref_ids, -1).values
                ).float()
                self.assertGreater(agree.mean().item(), 0.97)


if __name__ == "__main__":
    unittest.main()

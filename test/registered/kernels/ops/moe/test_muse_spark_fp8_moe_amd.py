"""The ROCm Muse Spark W8A8 FP8 experts (Quark PTPC-FP8) match the BF16 experts on the dequantized weights."""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(is_hip(), "ROCm only")
class TestMuseSparkFp8MoeAmd(CustomTestCase):
    def test_fp8_experts_match_bf16_on_dequantized_weights(self):
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import F8, quantize_weight
        from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

        gen = torch.Generator(device="cuda").manual_seed(0)
        e, k, inter, h, num_experts, topk = 32, 4096, 4096, 4096, 256, 8

        def quant(n, kk):
            w = (torch.randn(e, n, kk, device="cuda", generator=gen) * 0.02).to(
                torch.bfloat16
            )
            pieces = [quantize_weight(w[i]) for i in range(e)]
            wq = torch.stack([p[0] for p in pieces])
            ws = torch.stack([p[1] for p in pieces])
            return wq, ws, (wq.float() * ws[..., None]).to(torch.bfloat16)

        w13q, w13s, w13 = quant(2 * inter, k)
        w2q, w2s, w2 = quant(h, inter)
        self.assertIs(w13q.dtype, F8)
        gamma = torch.randn(h, device="cuda", generator=gen).to(torch.bfloat16) * 0.1
        for m in (1, 8, 48, 512, 4096):
            with self.subTest(m=m):
                x = torch.randn(m, k, device="cuda", generator=gen).to(torch.bfloat16)
                ids = torch.stack(
                    [
                        torch.randperm(num_experts, device="cuda", generator=gen)[:topk]
                        for _ in range(m)
                    ]
                ).to(torch.int32)
                scores = torch.rand(m, topk, device="cuda", generator=gen)
                for start in (0, 64):
                    ref = muse_moe_triton(
                        x, scores, ids, w13, w2, start, gamma, post_norm_gain=1.0
                    )
                    out = muse_moe_triton(
                        x,
                        scores,
                        ids,
                        w13q,
                        w2q,
                        start,
                        gamma,
                        post_norm_gain=1.0,
                        w13_scale=w13s,
                        w2_scale=w2s,
                    )
                    self.assertFalse(torch.isnan(out).any())
                    rel = (
                        (out.float() - ref.float()).norm()
                        / ref.float().norm().clamp_min(1e-6)
                    ).item()
                    self.assertLess(rel, 0.05, f"m={m} start={start} rel={rel}")


if __name__ == "__main__":
    unittest.main()

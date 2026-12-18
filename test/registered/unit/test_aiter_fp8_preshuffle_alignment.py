import unittest

import torch

from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    fp8_dtype,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.version.hip and is_gfx95_supported() and use_aiter_bpreshuffle_gemm(128, 256),
    "requires gfx95 with the AITER preshuffled GEMM enabled",
)
class TestAiterFP8PreshuffleAlignment(unittest.TestCase):
    def test_unsupported_k_uses_rowwise_gemm(self):
        generator = torch.Generator(device="cuda").manual_seed(17)
        for m, n, k in ((1, 128, 272), (32, 512, 496), (256, 128, 272)):
            with self.subTest(m=m, n=n, k=k):
                self.assertFalse(use_aiter_bpreshuffle_gemm(n, k))
                x = torch.randint(
                    -16, 17, (m, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                w = torch.randint(
                    -16, 17, (n, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                xs = torch.linspace(0.0078125, 0.03125, m, device="cuda").view(-1, 1)
                ws = torch.linspace(0.0078125, 0.03125, n, device="cuda").view(-1, 1)
                result = apply_fp8_linear(
                    x,
                    w.T,
                    ws,
                    input_scale=xs,
                    cutlass_fp8_supported=False,
                    use_per_token_if_dynamic=True,
                    pad_output=False,
                )
                expected = torch._scaled_mm(
                    x, w.T, scale_a=xs, scale_b=ws.T, out_dtype=torch.bfloat16
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

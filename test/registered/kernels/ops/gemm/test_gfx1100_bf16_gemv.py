"""Radeon decode GEMV numerics and fallback coverage."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.gfx1100_bf16_gemv import gfx1100_linear
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


class TestGfx1100Gemv(unittest.TestCase):
    def test_decode(self):
        gen = torch.Generator(device="cuda").manual_seed(123)
        for n, k in [(260, 8192), (8192, 256), (12288, 2048), (2048, 4096)]:
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen)
            x = torch.randn(4, k, device="cuda", dtype=w.dtype, generator=gen)
            for m in range(1, 5):
                ref = F.linear(x[:m].float(), w.float())
                with patch.object(F, "linear", side_effect=AssertionError("fallback")):
                    out = gfx1100_linear(x[:m], w)
                self.assertEqual(out.dtype, w.dtype)
                torch.testing.assert_close(out.float(), ref, rtol=0.005, atol=0.002)

    def test_fallback(self):
        w = torch.randn(1024, 2048, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(5, 2048, device="cuda", dtype=w.dtype)
        for a, b in [
            (x, w),
            (x[:1], w[:-1]),
            (x[:1], w.T.contiguous().T),
            (x[:1].float(), w.float()),
        ]:
            with patch.object(F, "linear", wraps=F.linear) as fallback:
                gfx1100_linear(a, b)
                fallback.assert_called_once_with(a, b)


if __name__ == "__main__":
    unittest.main()

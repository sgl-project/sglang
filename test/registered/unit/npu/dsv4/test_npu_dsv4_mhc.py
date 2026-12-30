"""CPU unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc."""

import unittest

import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_mhc import post_torch
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


class TestNpuDsv4Mhc(CustomTestCase):
    def test_dsv4_mhc_post_torch(self):
        gen = torch.Generator().manual_seed(0)
        batch, streams, hidden = 3, 4, 8
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn(batch, hidden, generator=gen).to(dtype)
                residual = torch.randn(batch, streams, hidden, generator=gen).to(dtype)
                post_mix = torch.randn(batch, streams, generator=gen).to(dtype)
                comb = torch.randn(batch, streams, streams, generator=gen).to(dtype)

                out = post_torch(x, residual, post_mix, comb)
                expected = (
                    torch.bmm(comb.float().transpose(1, 2), residual.float())
                    + post_mix.float().unsqueeze(-1) * x.float().unsqueeze(1)
                ).to(dtype)
                self.assertEqual(out.dtype, dtype)
                self.assertEqual(tuple(out.shape), (batch, streams, hidden))
                torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

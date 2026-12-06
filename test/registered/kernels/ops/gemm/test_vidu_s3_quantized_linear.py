# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_linear
from sglang.kernels.ops.gemm.vidu_s3_w4a8 import w4a8_linear
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestViduS3QuantizedLinear(CustomTestCase):
    def test_w4a8_planar_sign_magnitude_and_zero_padding(self):
        # Include partial edge tiles on both the small and large projection paths.
        for m, n in ((5, 19), (129, 1025)):
            with self.subTest(m=m, n=n):
                self._check_w4a8(m, n)

    def _check_w4a8(self, m, n):
        # K=193 exercises both nibble planes and a partial final K128 block.
        k = 193
        gen = torch.Generator().manual_seed(42)
        w = torch.randint(-7, 8, (n, 256), generator=gen)
        nibble = w.abs() | ((w < 0).int() << 3)
        low, high = nibble.reshape(n, 2, 128).chunk(2, dim=-1)
        packed = (low | (high << 4)).byte().reshape(n, -1).cuda()
        scale = torch.randint(1, 12, (n, 16), generator=gen, dtype=torch.uint8)
        channel = torch.rand(n, generator=gen) / 128
        smooth = torch.rand(256, generator=gen) + 1
        x = torch.randn(m, k, generator=gen).bfloat16()
        values = x.float() * smooth[:k]
        row = values.abs().amax(1, keepdim=True).clamp_min(1e-8) * (1 / 127)
        qa = (values / row).round().clamp(-127, 127).int()
        qb = (w * scale.repeat_interleave(16, dim=1))[:, :k].int()
        expected = ((qa @ qb.T).float() * row * channel).bfloat16()
        actual = w4a8_linear(
            x.cuda(), packed, scale.cuda(), channel.cuda(), smooth.cuda()
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    def test_w8a8_independent_scales_per_k_group(self):
        for m, n in ((7, 13), (513, 129)):
            with self.subTest(m=m, n=n):
                self._check_w8a8(m, n)

    def _check_w8a8(self, m, n):
        gen = torch.Generator().manual_seed(5)
        w = torch.randint(-127, 128, (n, 128), dtype=torch.int8, generator=gen)
        scales = torch.tensor([1 / 128, 1 / 16]).expand(n, -1).contiguous()
        x = torch.randint(-127, 128, (m, 128), generator=gen).bfloat16()
        x[:, 0] = 127
        x[:, 64] = 127
        x[:, 64:] *= 0.25
        q = x.int()
        q[:, 64:] = (x[:, 64:] * 4).int()
        expected = (q[:, :64] @ w[:, :64].int().T) * (1 / 128) + (
            q[:, 64:] @ w[:, 64:].int().T
        ) * (0.25 / 16)
        actual = int8_linear(x.cuda(), w.cuda(), scales.cuda())
        torch.testing.assert_close(actual.cpu(), expected.bfloat16(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

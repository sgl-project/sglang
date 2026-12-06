# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang.kernels.ops.gemm.vidu_s3_int8 import int8_linear, int8_matmul
from sglang.kernels.ops.gemm.vidu_s3_w4a8 import packed_matmul_into, w4a8_linear
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestViduS3QuantizedLinear(CustomTestCase):
    def test_w4a8_planar_sign_magnitude_and_zero_padding(self):
        # Include partial edge tiles on both the small and large projection paths.
        for m, n, k in ((5, 19, 128), (5, 19, 193), (129, 1025, 193)):
            with self.subTest(m=m, n=n, k=k):
                self._check_w4a8(m, n, k)

    def _check_w4a8(self, m, n, k):
        # K=193 exercises both nibble planes and a partial final K128 block.
        padded = (k + 127) // 128 * 128
        gen = torch.Generator().manual_seed(42)
        w = torch.randint(-7, 8, (n, padded), generator=gen)
        nibble = w.abs() | ((w < 0).int() << 3)
        low, high = nibble.reshape(n, -1, 128).chunk(2, dim=-1)
        packed = (low | (high << 4)).byte().reshape(n, -1).cuda()
        scale = torch.randint(
            1, 12, (n, padded // 16), generator=gen, dtype=torch.uint8
        )
        channel = torch.rand(n, generator=gen) / 128
        smooth = torch.rand(padded, generator=gen) + 1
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

    def test_w4a8_integer_accumulation_across_k_tiles(self):
        m, n, k = 129, 1025, 4096
        # The first half alone exceeds 2**24. Cancellation brings the final
        # sum back to 127, exposing any loss of low bits between K tiles.
        a = torch.full((m, k), 127, dtype=torch.int8)
        a[0, -1] = 126
        a[-1, ::2] = -128
        packed = torch.full((n, k // 2), 0x11, dtype=torch.uint8)
        packed[:, k // 4 :] = 0x99
        group = torch.full((n, k // 16), 127, dtype=torch.uint8)
        # The INT8 dequantization cast wraps 128 to -128 in both nibble planes.
        packed[-1] = 0x11
        group[-1] = 128
        weights = torch.full((2, k), 127, dtype=torch.int32)
        weights[0, k // 2 :] = -127
        weights[1] = -128
        rows, cols = [0, 1, m - 1], [0, n - 1]
        expected = (a[rows].int() @ weights.T).float()
        self.assertEqual(expected[0, 0].item(), 127)
        out = torch.empty((m, n), device="cuda", dtype=torch.float32)
        packed_matmul_into(
            a.cuda(),
            torch.ones(m, device="cuda"),
            packed.cuda(),
            group.cuda(),
            torch.ones(n, device="cuda"),
            out,
        )
        torch.testing.assert_close(out[rows][:, cols].cpu(), expected, rtol=0, atol=0)

    def test_w8a8_independent_scales_per_k_group(self):
        for m, n in ((7, 13), (513, 129)):
            with self.subTest(m=m, n=n):
                self._check_w8a8(m, n)

    def test_w8a8_video_tiles_preserve_integer_group_dots(self):
        m, n, k = 513, 1025, 1024
        gen = torch.Generator().manual_seed(42)
        a = torch.randint(-128, 128, (m, k), generator=gen, dtype=torch.int8)
        b = torch.randint(-128, 128, (n, k), generator=gen, dtype=torch.int8)
        a[0].fill_(-128)
        b[0].fill_(-128)
        a[-1, ::2], a[-1, 1::2] = -128, 127
        b[-1].fill_(127)
        # Include the maximum group dot, cancellation, random inputs and the
        # final masked row and column. Build the oracle with CPU integer GEMM.
        rows, cols = [0, 1, 2, m - 1], [0, 1, 2, n - 1]
        qa, qb = a[rows].int(), b[cols].int()
        for size in (64, 128):
            with self.subTest(group_size=size):
                groups = k // size
                act_scales = torch.rand(m, groups, generator=gen)
                weight_scales = torch.rand(n, groups, generator=gen)
                act_scales[0], weight_scales[0] = 1, 1
                expected = torch.zeros(len(rows), len(cols), device="cuda")
                for g in range(groups):
                    tile = slice(g * size, (g + 1) * size)
                    dot = (qa[:, tile] @ qb[:, tile].T).float().cuda()
                    scale = act_scales[rows, g, None] * weight_scales[cols, g]
                    expected = torch.addcmul(expected, dot, scale.cuda())
                actual = torch.empty(m, n, device="cuda", dtype=torch.float32)
                activations, weights = a.cuda(), b.cuda()
                # Contiguous INT8 views may still start at an unaligned byte.
                # Exercise both the tensor-map and ordinary load paths.
                unaligned = torch.empty(b.numel() + 1, device="cuda", dtype=b.dtype)
                unaligned_weights = unaligned[1:].view_as(weights).copy_(weights)
                for matrix in (weights, unaligned_weights):
                    int8_matmul(
                        activations,
                        act_scales.cuda(),
                        matrix,
                        weight_scales.cuda(),
                        actual,
                    )
                    torch.testing.assert_close(
                        actual[rows][:, cols], expected, rtol=0, atol=0
                    )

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

# SPDX-License-Identifier: Apache-2.0
import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.vidu_s3_int8 import (
    exact_bf16_supported,
    int8_linear,
    int8_linear_quantized,
    int8_matmul,
    int8_swiglu_linear,
    int8_swiglu_quantize,
    interleave_gate_up,
    quantize_rows,
    scales_by_group_supported,
)
from sglang.kernels.ops.gemm.vidu_s3_w4a8 import (
    packed_matmul_into,
    unpack_w4a8_weight,
    w4a8_linear,
    w4a8_quantize_rows,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Cover SM90 WGMMA (1-gpu-large) and SM120 group-major/TP SwiGLU (1-gpu-small).
register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestViduS3QuantizedLinear(CustomTestCase):
    def test_w4a8_planar_sign_magnitude_and_zero_padding(self):
        # Include partial edge tiles on both the small and large projection paths.
        for m, n, k in ((5, 19, 128), (5, 19, 193), (129, 1025, 193), (129, 129, 1153)):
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
        for u_dtype in (torch.int8, torch.bfloat16):
            unpacked = unpack_w4a8_weight(packed, scale.cuda(), dtype=u_dtype)
            actual_unpacked = w4a8_linear(
                x.cuda(),
                packed,
                scale.cuda(),
                channel.cuda(),
                smooth.cuda(),
                unpacked_weight=unpacked,
            )
            torch.testing.assert_close(actual_unpacked.cpu(), expected, rtol=0, atol=0)

    def test_w4a8_gelu_rounds_before_smoothing(self):
        gen = torch.Generator(device="cuda").manual_seed(42)
        x = torch.randn(37, 24576, device="cuda", dtype=torch.bfloat16, generator=gen)
        x[0].zero_()
        smooth = torch.rand(x.shape[1], device="cuda", generator=gen) + 1
        expected = w4a8_quantize_rows(F.gelu(x), smooth, out_bf16=True)
        actual = w4a8_quantize_rows(x, smooth, out_bf16=True, gelu=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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
        for u_dtype in (torch.int8, torch.bfloat16):
            unpacked = unpack_w4a8_weight(packed.cuda(), group.cuda(), dtype=u_dtype)
            out_unpacked = torch.empty((m, n), device="cuda", dtype=torch.float32)
            packed_matmul_into(
                a.cuda(),
                torch.ones(m, device="cuda"),
                packed.cuda(),
                group.cuda(),
                torch.ones(n, device="cuda"),
                out_unpacked,
                unpacked_weight=unpacked,
            )
            torch.testing.assert_close(
                out_unpacked[rows][:, cols].cpu(), expected, rtol=0, atol=0
            )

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

    @unittest.skipUnless(
        torch.cuda.is_available() and exact_bf16_supported(torch.device("cuda")),
        "BF16-held INT8 weights are used on SM103",
    )
    def test_w8a8_bf16_held_weights_match_int8_bits(self):
        # Group 64 (attention, FC2) and 128 (FC1); partial M/N tiles; FP32 input
        # as in the tensor-parallel FC2; rows and columns of +-127 reach the
        # largest group dot, 128 * 127 * 127.
        cases = (
            (1, 64, 256, 64, torch.bfloat16),
            (7, 129, 512, 64, torch.bfloat16),
            (300, 1000, 4096, 128, torch.bfloat16),
            (517, 384, 1088, 64, torch.float32),
        )
        for m, n, k, group, dtype in cases:
            with self.subTest(m=m, n=n, k=k, group=group, dtype=dtype):
                gen = torch.Generator().manual_seed(m + n)
                w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen)
                w[:2] = 127
                w[2:4] = -127
                scales = torch.rand(n, k // group, generator=gen) / 64
                x = torch.randn(m, k, generator=gen).to(dtype) * 4
                x[:1] = 1
                if m > 1:
                    x[1:2] = -1
                w, scales, x = w.cuda(), scales.cuda(), x.cuda()
                expected = int8_linear(x, w, scales)
                actual = int8_linear(x, w.bfloat16(), scales)
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(
        torch.cuda.is_available() and scales_by_group_supported(torch.device("cuda")),
        "Group-major scales are used on SM12x",
    )
    def test_w8a8_group_major_scales_match_row_major_bits(self):
        # FC1 (group 128) and FC2 (group 64) widths, partial M/N tiles, FP32
        # input as in the tensor-parallel FC2, and rows of +-127 and -128.
        cases = (
            (25, 64, 512, 128, torch.bfloat16),
            (25, 256, 512, 64, torch.bfloat16),
            (128, 128, 256, 64, torch.bfloat16),
            (300, 1000, 4096, 128, torch.bfloat16),
            (517, 384, 1088, 64, torch.float32),
            (1031, 2176, 1088, 64, torch.bfloat16),
        )
        for m, n, k, group, dtype in cases:
            with self.subTest(m=m, n=n, k=k, group=group, dtype=dtype):
                gen = torch.Generator().manual_seed(m + n)
                w = torch.randint(-128, 128, (n, k), dtype=torch.int8, generator=gen)
                w[:2] = 127
                w[2:4] = -128
                scales = torch.rand(n, k // group, generator=gen) / 64
                x = torch.randn(m, k, generator=gen).to(dtype) * 4
                x[:1] = 1
                x[1:2] = -1
                w, scales, x = w.cuda(), scales.cuda(), x.cuda()
                quantized, act_scales = quantize_rows(x, group)
                expected = torch.empty(m, n, device="cuda", dtype=dtype)
                int8_matmul(quantized, act_scales, w, scales, expected)
                for weight_scales in (scales, scales.T.contiguous().T):
                    actual = int8_linear(x, w, weight_scales)
                    self.assertEqual(actual.dtype, dtype)
                    self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(
        torch.cuda.is_available() and scales_by_group_supported(torch.device("cuda")),
        "The fused FC1 + SwiGLU path is used on SM12x",
    )
    def test_w8a8_fused_swiglu_matches_unfused_chain(self):
        # Partial M tiles, saturated rows, and gate values where SiLU
        # underflows (large negative) or is the identity (large positive).
        for m, ffn in ((1, 128), (300, 640), (1031, 1088)):
            with self.subTest(m=m, ffn=ffn):
                gen = torch.Generator().manual_seed(m)
                k = 512
                w1 = torch.randint(
                    -128, 128, (2 * ffn, k), dtype=torch.int8, generator=gen
                )
                s1 = torch.rand(2 * ffn, k // 128, generator=gen) / 256
                w2 = torch.randint(-128, 128, (k, ffn), dtype=torch.int8, generator=gen)
                s2 = torch.rand(k, ffn // 64, generator=gen) / 64
                x = torch.randn(m, k, generator=gen).bfloat16() * 4
                x[:1] = 30
                w1, s1, w2, s2, x = w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda(), x.cuda()
                gate, up = int8_linear(x, w1, s1).chunk(2, dim=-1)
                hidden = (F.silu(gate.float()) * up.float()).bfloat16()
                expected_q, expected_s = quantize_rows(hidden, 64)
                expected = {
                    x.dtype: int8_linear(hidden, w2, s2),
                    torch.float32: int8_linear(hidden.float(), w2, s2),
                }
                w1i = interleave_gate_up(w1).contiguous()
                s1i = interleave_gate_up(s1).contiguous()
                for fc1_scales, fc2_scales in (
                    (s1i, s2),
                    (s1i.T.contiguous().T, s2.T.contiguous().T),
                ):
                    q, scales = int8_swiglu_quantize(x, w1i, fc1_scales)
                    self.assertTrue(torch.equal(q, expected_q))
                    self.assertTrue(torch.equal(scales, expected_s))
                    for dtype, ref in expected.items():
                        out = int8_linear_quantized(q, scales, w2, fc2_scales, dtype)
                        self.assertTrue(torch.equal(out, ref))

    def test_fused_swiglu_int8_linear_matches_reference_bits(self):
        gen = torch.Generator().manual_seed(17)
        weight_dtypes = [torch.int8]
        if exact_bf16_supported(torch.device("cuda")):
            weight_dtypes.append(torch.bfloat16)
        for m, n, k, group in ((17, 64, 128, 64), (517, 384, 512, 64)):
            fc1_out = (torch.randn(m, 2 * k, generator=gen) * 3.0).bfloat16().cuda()
            w = torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=gen).cuda()
            scales = (torch.rand(n, k // group, generator=gen) / 64).cuda()
            gate, up = fc1_out.chunk(2, dim=-1)
            hidden = (torch.nn.functional.silu(gate.float()) * up.float()).to(
                torch.bfloat16
            )
            for w_dtype in weight_dtypes:
                w_cur = w.to(w_dtype)
                for out_dtype in (None, torch.float32):
                    with self.subTest(
                        m=m, n=n, k=k, w_dtype=w_dtype, out_dtype=out_dtype
                    ):
                        ref_in = (
                            hidden.float() if out_dtype == torch.float32 else hidden
                        )
                        expected = int8_linear(ref_in, w_cur, scales)
                        for weight_scales in (scales, scales.T.contiguous().T):
                            actual = int8_swiglu_linear(
                                fc1_out, w_cur, weight_scales, out_dtype=out_dtype
                            )
                            self.assertEqual(actual.dtype, expected.dtype)
                            self.assertTrue(torch.equal(actual, expected))

    @unittest.skipUnless(
        torch.cuda.is_available() and scales_by_group_supported(torch.device("cuda")),
        "The fused FC1 + SwiGLU path is used on SM12x",
    )
    def test_gated_mlp_tp_interleaved_matches_reference_bits(self):
        """TP GatedMLP interleaves FC1 on SM12x and reduces bit-exact FP32 partials."""
        from types import SimpleNamespace

        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import (
            _INT8_SWIGLU,
            _SWIGLU,
            GatedMLP,
            dequantize_int8_linears,
            prepare_int8_weights,
        )

        dev = torch.device("cuda")
        gen = torch.Generator().manual_seed(29)
        partials = []

        def all_reduce(tensor):
            partials.append(tensor.clone())
            return tensor

        tp_group = SimpleNamespace(rank_in_group=0, world_size=2, all_reduce=all_reduce)
        mlp = GatedMLP(256, 320, quantized=True, tp_group=tp_group)
        fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
        w1 = torch.randint(
            -127, 128, fc1.weight.shape, dtype=torch.int8, generator=gen
        ).to(dev)
        s1 = (torch.rand(fc1.weight_scale.shape, generator=gen) / 128).to(dev)
        w2 = torch.randint(
            -127, 128, fc2.weight.shape, dtype=torch.int8, generator=gen
        ).to(dev)
        s2 = (torch.rand(fc2.weight_scale.shape, generator=gen) / 64).to(dev)
        fc1.weight, fc1.weight_scale = w1, s1
        fc2.weight, fc2.weight_scale = w2, s2
        x = (torch.randn(25, 256, generator=gen) * 3.0).bfloat16().to(dev)

        gate, up = int8_linear(x, w1, s1).chunk(2, dim=-1)
        ref = int8_linear(
            (F.silu(gate.float()) * up.float()).bfloat16().float(), w2, s2
        )

        prepare_int8_weights(mlp, dev)
        self.assertTrue(mlp.fc1_interleaved)
        out = mlp(x)
        self.assertEqual(len(partials), 1)
        self.assertEqual(partials[-1].dtype, torch.float32)
        self.assertTrue(torch.equal(partials[-1], ref))
        self.assertTrue(torch.equal(out, ref.bfloat16()))
        self.assertFalse(_INT8_SWIGLU.disabled)
        self.assertTrue(
            _INT8_SWIGLU.is_verified((x.device, fc1.weight.shape[0], torch.float32))
        )

        ref_w1 = (w1.float() * s1.repeat_interleave(128, dim=1)).bfloat16()
        ref_w2 = (w2.float() * s2.repeat_interleave(64, dim=1)).bfloat16()
        ref_g, ref_u = F.linear(x, ref_w1).chunk(2, dim=-1)
        ref_bf16 = F.linear((F.silu(ref_g.float()) * ref_u.float()).bfloat16(), ref_w2)

        dequantize_int8_linears(mlp, torch.bfloat16)
        self.assertFalse(mlp.fc1_interleaved)
        self.assertTrue(torch.equal(mlp.linear_fc1.weight, ref_w1))
        out_bf16 = mlp(x)
        self.assertEqual(len(partials), 2)
        self.assertEqual(partials[-1].dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out_bf16, partials[-1]))
        self.assertTrue(torch.equal(out_bf16, ref_bf16))
        self.assertTrue(_SWIGLU.is_verified((x.device, fc1.weight.shape[0])))


if __name__ == "__main__":
    unittest.main()

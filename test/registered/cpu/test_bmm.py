import itertools
import unittest

# TODO: use interface in cpu.py
import sgl_kernel  # noqa: F401
import torch
import torch.nn as nn

from sglang.srt.layers.quantization.fp8_utils import input_to_float8
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


class Mod(nn.Module):
    def __init__(self, input_channel, output_channel, has_bias):
        super(Mod, self).__init__()
        self.linear = torch.nn.Linear(input_channel, output_channel, has_bias)

    def forward(self, x):
        return self.linear(x)


class TestBmm(CustomTestCase):
    M = [1, 2, 11, 111]
    N = [128 + 32, 512]
    K = [512 + 32, 128 + 32]
    B = [1, 16, 17]
    chunk = [True, False]

    def test_fp8_w8a8_bmm(self):
        batch, cols, k = 3, 128, 256
        weight = torch.randn(batch, cols, k).to(torch.float8_e4m3fn)
        weight_scales = torch.rand(batch, cols, k // 128, dtype=torch.float32) * 0.02
        packed = [
            torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
                weight[b], weight_scales[b], [1, 128], False
            )
            for b in range(batch)
        ]
        if packed[0][0].ndim != 4:
            self.skipTest("CPU FP8 BRGEMM is unavailable")
        packed_weight = torch.stack([item[0] for item in packed])
        packed_scales = torch.stack([item[1] for item in packed])
        self._check_fp8_bmm(
            5,
            weight,
            weight_scales.repeat_interleave(128, dim=-1),
            packed_weight,
            packed_scales,
        )

    def _check_fp8_bmm(self, rows, weight, scales, packed_weight, packed_scales):
        batch, cols, k = weight.shape
        x = torch.randn(rows, batch, k + 32, dtype=torch.bfloat16)[..., :k].transpose(
            0, 1
        )
        if rows > 1:
            x[:, 0].zero_()
        input_scale = x.float().abs().amax(dim=-1, keepdim=True) / 448
        inv_scale = torch.where(input_scale == 0, 0, input_scale.reciprocal())
        quantized_x = (x.float() * inv_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
        expected = (
            torch.bmm(
                quantized_x.float(),
                (weight.float() * scales).transpose(1, 2),
            )
            * input_scale
        ).to(torch.bfloat16)

        output_storage = torch.full((rows, batch, cols + 16), 73, dtype=torch.bfloat16)
        output = output_storage[..., :cols].transpose(0, 1)
        torch.ops.sgl_kernel.bmm_cpu(output, x, packed_weight, True, packed_scales)
        torch.testing.assert_close(output, expected, atol=0.003, rtol=0.01)
        self.assertTrue(torch.all(output_storage[..., cols:] == 73))

    def test_fp8_bmm_prepack_fallback(self):
        weight_scale = torch.tensor(0.015)
        for cols, weight_only in ((64, True), (48, False)):
            weight = torch.randn(2, cols, 128).to(torch.float8_e4m3fn)
            packed, scale = torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
                weight, weight_scale, [], weight_only
            )
            expected = torch.ops.sgl_kernel.convert_weight_packed(weight)
            self.assertTrue(
                torch.equal(packed.view(torch.uint8), expected.view(torch.uint8))
            )
            torch.testing.assert_close(scale, weight_scale)

    def test_fp8_w8a8_bmm_per_tensor_scale(self):
        batch, cols, k = 3, 64, 256
        weight = torch.randn(batch, cols, k).to(torch.float8_e4m3fn)
        weight_scale = torch.tensor(0.015)
        packed_weight, packed_scales = torch.ops.sgl_kernel.fp8_linear_prepack_cpu(
            weight, weight_scale, [], False
        )
        if packed_weight.ndim != 5:
            self.skipTest("CPU FP8 BRGEMM is unavailable")
        self.assertEqual(tuple(packed_scales.shape), (batch, cols // 32, 1, 32))
        for rows in (0, 1, 5, 33):
            with self.subTest(rows=rows):
                self._check_fp8_bmm(
                    rows, weight, weight_scale, packed_weight, packed_scales
                )

    def _get_bmm_inputs(self, B, M, N, K, chunk, dtype):
        if chunk:
            mat1 = (
                torch.randn(M, B, K + 64, dtype=dtype).narrow(2, 0, K).transpose_(0, 1)
            )
            mat2 = torch.randn(B, N, K, dtype=dtype).transpose_(1, 2)
            mat3 = (
                torch.randn(M, B, N + 64, dtype=dtype).narrow(2, 0, N).transpose_(0, 1)
            )
        else:
            mat1 = torch.randn(M, B, K, dtype=dtype).transpose_(0, 1)
            mat2 = torch.randn(B, N, K, dtype=dtype).transpose_(1, 2)
            mat3 = torch.randn(M, B, N, dtype=dtype).transpose_(0, 1)
        return mat1, mat2, mat3

    def _bf16_bmm(self, B, M, N, K, chunk, dtype=torch.bfloat16):
        mat1, mat2, mat3 = self._get_bmm_inputs(B, M, N, K, chunk, dtype)
        ref = torch.bmm(mat1, mat2)
        mat2_t = mat2.transpose_(1, 2)
        mat3.zero_()
        torch.ops.sgl_kernel.bmm_cpu(mat3, mat1, mat2, False, None)
        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, mat3, atol=atol, rtol=rtol)

        packed_B = torch.ops.sgl_kernel.convert_weight_packed(mat2_t)
        mat3.zero_()
        torch.ops.sgl_kernel.bmm_cpu(mat3, mat1, packed_B, True, None)
        torch.testing.assert_close(ref, mat3, atol=atol, rtol=rtol)

    def _fp8_bmm(self, B, M, N, K, chunk, dtype=torch.bfloat16):
        mat1, mat2, mat3 = self._get_bmm_inputs(B, M, N, K, chunk, dtype)
        mat2_q, mat2_s = input_to_float8(mat2)
        ref = torch.bmm(mat1, mat2_q.to(torch.bfloat16)) * mat2_s
        mat2_q_t = mat2_q.transpose_(1, 2).contiguous()
        mat3.zero_()
        atol = rtol = precision[ref.dtype]
        torch.ops.sgl_kernel.bmm_cpu(mat3, mat1, mat2_q_t, False, mat2_s)
        torch.testing.assert_close(ref, mat3, atol=atol, rtol=rtol)

        packed_B_q = torch.ops.sgl_kernel.convert_weight_packed(mat2_q_t)
        mat3.zero_()
        torch.ops.sgl_kernel.bmm_cpu(mat3, mat1, packed_B_q, True, mat2_s)
        torch.testing.assert_close(ref, mat3, atol=atol, rtol=rtol)

    def test_bmm(self):
        for params in itertools.product(
            self.B,
            self.M,
            self.N,
            self.K,
            self.chunk,
        ):
            with self.subTest(
                B=params[0],
                M=params[1],
                N=params[2],
                K=params[3],
                chunk=params[4],
            ):
                self._bf16_bmm(*params)
                self._fp8_bmm(*params)


if __name__ == "__main__":
    unittest.main()

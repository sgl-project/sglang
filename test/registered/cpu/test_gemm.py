import unittest
from unittest import mock

# TODO: use interface in cpu.py
import sgl_kernel  # noqa: F401
import torch
import torch.nn as nn

import sglang.srt.layers.quantization.fp8 as fp8_module
from sglang.kernels.ops.quantization import quantize_fp8e4m3_cpu
from sglang.srt.layers.amx_utils import cpu_fp8_w8a8_available
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import (
    MXFP4QuantizeUtil,
    convert_weight,
    native_w8a8_per_token_matmul,
    parametrize,
    per_token_quant_int8,
    precision,
    unpack_and_dequant_awq,
    unpack_and_dequant_gptq,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="extra-test-cpu-intel")

torch.manual_seed(1234)


class Mod(nn.Module):
    def __init__(self, input_channel, output_channel, has_bias):
        super(Mod, self).__init__()
        self.linear = torch.nn.Linear(input_channel, output_channel, has_bias)

    def forward(self, x):
        return self.linear(x)


class TestGemm(CustomTestCase):
    @parametrize(
        M=[1, 101],
        N=[16, 32 * 13],
        K=[32 * 16],
        has_bias=[False, True],
        dim=[2, 3, 4, 5],
    )
    def test_bf16_gemm(self, M, N, K, has_bias, dim):
        mat1 = torch.randn(M, K, dtype=torch.bfloat16)
        mat2 = torch.randn(N, K, dtype=torch.bfloat16)
        if dim == 3:
            mat1 = mat1.unsqueeze(0).repeat(2, 1, 1)
        if dim == 4:
            mat1 = mat1.unsqueeze(0).unsqueeze(0).repeat(2, 2, 1, 1)
        if dim == 5:
            mat1 = mat1.unsqueeze(0).unsqueeze(0).unsqueeze(0).repeat(2, 2, 2, 1, 1)

        ref = torch.matmul(mat1.float(), mat2.float().t())
        if has_bias:
            bias = torch.randn(N, dtype=torch.float32)
            ref.add_(bias.bfloat16())

        ref = ref.bfloat16()

        out = torch.ops.sgl_kernel.weight_packed_linear(
            mat1, mat2, bias if has_bias else None, False
        )

        packed_mat2 = torch.ops.sgl_kernel.convert_weight_packed(mat2)
        out2 = torch.ops.sgl_kernel.weight_packed_linear(
            mat1, packed_mat2, bias if has_bias else None, True
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref, out2, atol=atol, rtol=rtol)

    @parametrize(
        M=[1, 8, 32, 1024],
        N=[12, 1],
        K=[32 * 16],
        has_bias=[False, True],
        use_post_sigmul=[False, True],
    )
    def bf16_gemm_with_small_oc(self, M, N, K, has_bias, use_post_sigmul):
        use_post_sigmul = use_post_sigmul and N == 1
        mat_mul = (
            None if not use_post_sigmul else torch.randn(M, 2 * K, dtype=torch.bfloat16)
        )
        mat1 = torch.randn(M, K, dtype=torch.bfloat16)
        mat2 = torch.randn(N, K, dtype=torch.bfloat16)

        ref = torch.nn.functional.linear(mat1, mat2)
        if has_bias:
            bias = torch.randn(N, dtype=torch.float32)
            ref.add_(bias)
        if use_post_sigmul:
            ref = torch.nn.functional.sigmoid(ref) * mat_mul
            out = torch.ops.sgl_kernel.fused_linear_sigmoid_mul(
                mat1,
                torch.ops.sgl_kernel.convert_weight_packed(mat2),
                bias if has_bias else None,
                True,
                mat_mul if use_post_sigmul else None,
            )
        else:
            out = torch.ops.sgl_kernel.weight_packed_linear(
                mat1,
                torch.ops.sgl_kernel.convert_weight_packed(mat2),
                bias if has_bias else None,
                True,
            )
        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    @parametrize(M=[2, 128], N=[32 * 12], K=[32 * 17], has_bias=[False, True])
    def test_int8_gemm(self, M, N, K, has_bias):
        dtype = torch.bfloat16
        A = torch.randn((M, K), dtype=dtype) / 10
        Aq, As = per_token_quant_int8(A)

        factor_for_scale = 1e-2
        int8_max = 127
        int8_min = -128

        B = (torch.rand((N, K), dtype=torch.float32) - 0.5) * 2
        Bq = (B * int8_max).clamp(min=int8_min, max=int8_max).to(torch.int8)
        Bs = torch.rand(N) * factor_for_scale

        bias = torch.randn(N) if has_bias else None
        ref_out = native_w8a8_per_token_matmul(Aq, Bq, As, Bs, bias, dtype)

        atol = rtol = precision[ref_out.dtype]

        Aq2, As2 = torch.ops.sgl_kernel.per_token_quant_int8_cpu(A)
        out = torch.ops.sgl_kernel.int8_scaled_mm_cpu(
            Aq2, Bq, As2, Bs, bias if has_bias else None, torch.bfloat16, False
        )
        torch.testing.assert_close(ref_out, out, atol=atol, rtol=rtol)

        # test the fused version
        fused_out = torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
            A, Bq, Bs, bias if has_bias else None, torch.bfloat16, False
        )
        torch.testing.assert_close(ref_out, fused_out, atol=atol, rtol=rtol)

    @parametrize(M=[1, 11], N=[128, 224], K=[512, 576], has_bias=[False, True])
    def test_fp8_gemm(self, M, N, K, has_bias):
        prepack = True
        chunk = False
        scale_block_size_N = 64
        scale_block_size_K = 128
        assert scale_block_size_N <= N
        assert scale_block_size_K <= K
        dtype = torch.bfloat16

        model = Mod(K, N, has_bias).eval()
        if chunk:
            data = torch.randn(M, K + 6, dtype=dtype).narrow(1, 0, K)
        else:
            data = torch.randn(M, K, dtype=dtype)

        weight = model.linear.weight  # (N, K)

        if has_bias:
            bias = model.linear.bias

        fp8_weight, scales, dq_weight = convert_weight(
            weight, [scale_block_size_N, scale_block_size_K], dtype
        )

        if has_bias:
            ref = torch.matmul(data.to(dtype), dq_weight.T) + bias.to(dtype)
        else:
            ref = torch.matmul(data.to(dtype), dq_weight.T)

        if prepack:
            fp8_weight = torch.ops.sgl_kernel.convert_weight_packed(fp8_weight)

        out = torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
            data,
            fp8_weight,
            scales,
            [scale_block_size_N, scale_block_size_K],
            bias if has_bias else None,
            data.dtype,
            prepack,
        )
        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    @parametrize(
        M=[1, 11, 97],
        N=[128, 224],
        K=[512, 576],
        scale_as_vector=[False, True],
        has_bias=[False, True],
        prepack=[False, True],
    )
    def test_fp8_per_tensor_gemm(self, M, N, K, scale_as_vector, has_bias, prepack):
        data = torch.randn(M, K, dtype=torch.bfloat16) / 10
        weight = torch.randn(N, K).to(torch.float8_e4m3fn)
        scale = torch.tensor(0.01, dtype=torch.float32)
        scales = scale.reshape(1) if scale_as_vector else scale
        bias = torch.randn(N, dtype=torch.float32) if has_bias else None

        ref = torch.matmul(data.float(), weight.float().T) * scale
        if bias is not None:
            ref = ref + bias
        ref = ref.bfloat16()

        kernel_weight = (
            torch.ops.sgl_kernel.convert_weight_packed(weight) if prepack else weight
        )
        out = torch.ops.sgl_kernel.fp8_per_tensor_scaled_mm_cpu(
            data,
            kernel_weight,
            scales,
            bias,
            data.dtype,
            prepack,
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    @parametrize(rows=[0, 1, 7], columns=[32, 96, 4096], strided=[False, True])
    def test_per_token_quant_fp8(self, rows, columns, strided):
        generator = torch.Generator().manual_seed(1234)
        input = torch.randn(rows, columns, generator=generator).bfloat16()
        input[:, ::4] *= 1e-4
        if rows > 1:
            input[0].zero_()
            input[1] *= 1e-6
        if strided:
            storage = torch.empty(rows, columns + 32, dtype=torch.bfloat16)
            storage[:, :columns] = input
            input = storage[:, :columns]

        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scales = input.float().abs().amax(dim=1) / fp8_max
        inverse_scales = torch.where(scales == 0, 0, scales.reciprocal())
        expected = (
            (input.float() * inverse_scales.unsqueeze(1))
            .clamp(-fp8_max, fp8_max)
            .to(torch.float8_e4m3fn)
        )
        output, output_scales = torch.ops.sgl_kernel.per_token_quant_fp8_cpu(input)
        torch.testing.assert_close(output_scales, scales, atol=0, rtol=0)
        torch.testing.assert_close(
            output.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
        )

    def test_per_token_quant_fp8_rounding_boundary(self):
        """An FP16 intermediate must not move values across an E4M3 rounding midpoint."""
        input = torch.full((2, 32), 2**-16, dtype=torch.bfloat16)
        input[:, 0] = 1
        input[1].neg_()
        scales = input.float().abs().amax(dim=1) / 448
        scaled = input.float() * scales.reciprocal().unsqueeze(1)
        expected = scaled.to(torch.float8_e4m3fn)
        self.assertFalse(
            torch.equal(
                expected.view(torch.uint8),
                scaled.half().to(torch.float8_e4m3fn).view(torch.uint8),
            )
        )
        output, output_scales = torch.ops.sgl_kernel.per_token_quant_fp8_cpu(input)
        torch.testing.assert_close(output_scales, scales, atol=0, rtol=0)
        torch.testing.assert_close(
            output.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
        )

    def test_per_token_quant_fp8_rejects_invalid_input(self):
        for input in (
            torch.empty(32, dtype=torch.bfloat16),
            torch.empty(1, 0, dtype=torch.bfloat16),
            torch.empty(1, 48, dtype=torch.bfloat16),
            torch.empty(1, 32, dtype=torch.float32),
            torch.empty(32, 32, dtype=torch.bfloat16).t(),
        ):
            with self.subTest(shape=input.shape, dtype=input.dtype):
                with self.assertRaises(RuntimeError):
                    torch.ops.sgl_kernel.per_token_quant_fp8_cpu(input)

    @parametrize(rows=[1, 7, 64], columns=[32, 96, 4096])
    def test_fp8_row_quant_matches_per_token_quant(self, rows, columns):
        generator = torch.Generator().manual_seed(1234)
        input = torch.randn(rows, columns, generator=generator).bfloat16()
        input[0].zero_()
        expected, expected_scales = torch.ops.sgl_kernel.per_token_quant_fp8_cpu(input)
        output, scales = quantize_fp8e4m3_cpu(input, channelwise=True)
        torch.testing.assert_close(scales, expected_scales, atol=0, rtol=0)
        torch.testing.assert_close(
            output.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
        )

    @parametrize(dtype=[torch.float16, torch.float32], columns=[13, 32, 100, 4096])
    def test_fp8_quant_non_bf16_semantics(self, dtype, columns):
        generator = torch.Generator().manual_seed(1234)
        input = (torch.randn(7, columns, generator=generator) * 3).to(dtype)
        input[0].zero_()
        fp32 = input.float()
        scales = fp32.abs().amax(1) / 448
        rscales = torch.where(scales == 0, torch.zeros_like(scales), 1 / scales)
        expected = (fp32 * rscales[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        output, out_scales = quantize_fp8e4m3_cpu(input, channelwise=True)
        torch.testing.assert_close(out_scales, scales, atol=0, rtol=0)
        torch.testing.assert_close(
            output.view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
        )

    def test_fp8_quant_nd_and_prepack_inputs(self):
        # 3D input is quantized per row over the last dim
        x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
        q3, s3 = quantize_fp8e4m3_cpu(x, channelwise=True)
        q2, s2 = quantize_fp8e4m3_cpu(x.view(-1, 64), channelwise=True)
        self.assertEqual(q3.shape, x.shape)
        torch.testing.assert_close(s3, s2, atol=0, rtol=0)
        torch.testing.assert_close(
            q3.view(torch.uint8).view(-1, 64), q2.view(torch.uint8), atol=0, rtol=0
        )

        # prepack must not modify the caller's scales and rejects N % 32 != 0
        scales = torch.rand(64) + 0.5
        weight = torch.randn(64, 128).to(torch.float8_e4m3fn)
        torch.ops.sgl_kernel.float8_linear_prepack_cpu(weight, scales)
        self.assertEqual(scales.dim(), 1)
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.float8_linear_prepack_cpu(
                weight[:48].contiguous(), scales[:48].contiguous()
            )

        # zero-sized K / scale groups are rejected instead of dividing by zero
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.float8_linear_prepack_cpu(
                torch.empty(32, 0).to(torch.float8_e4m3fn), torch.rand(32, 0)
            )
        with self.assertRaisesRegex(RuntimeError, "positive input feature dimension"):
            torch.ops.sgl_kernel.float8_linear_cpu(
                torch.empty(2, 0, dtype=weight.dtype),
                torch.ones(2),
                weight[:, :0],
                scales,
                None,
                torch.bfloat16,
            )

        # bias length and strided inputs are validated by the packed GEMM
        packed_weight, packed_scales = torch.ops.sgl_kernel.float8_linear_prepack_cpu(
            weight, scales
        )
        xq = torch.randn(8, 128).to(torch.float8_e4m3fn)
        xs = torch.rand(8) + 0.5
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.float8_linear_cpu(
                xq,
                xs,
                packed_weight,
                packed_scales,
                torch.randn(32),
                torch.bfloat16,
            )
        with self.assertRaises(RuntimeError):
            torch.ops.sgl_kernel.float8_linear_cpu(
                torch.randn(16, 128).to(torch.float8_e4m3fn)[::2],
                xs,
                packed_weight,
                packed_scales,
                None,
                torch.bfloat16,
            )

    def test_fp8_w8a8_single_token_static_scale(self):
        for k, scale in ((1024, 0.0), (8192, 0.013), (8256, 0.013)):
            with self.subTest(k=k, scale=scale):
                x = torch.randn(1, 1, k, dtype=torch.bfloat16)
                weight = torch.randn(64, k).to(torch.float8_e4m3fn)
                packed, ps = torch.ops.sgl_kernel.float8_linear_prepack_cpu(
                    weight, torch.rand(64)
                )
                bias = torch.randn(64, dtype=torch.bfloat16)
                scale_tensor = torch.tensor(scale)
                q, qs = torch.ops.sgl_kernel.quantize_fp8e4m3(x, False, scale_tensor)
                ref = torch.ops.sgl_kernel.float8_linear_cpu(
                    q, qs, packed, ps, bias, torch.bfloat16
                )
                out = torch.ops.sgl_kernel.fp8_scaled_mm_with_quant(
                    x, scale_tensor, False, packed, ps, bias, torch.bfloat16
                )
                torch.testing.assert_close(out, ref, atol=0, rtol=0)

    def test_fp8_w8a8_small_m_row_scales(self):
        # Three 64-byte K tiles and distinct channel scales expose tile stride errors.
        weight = torch.randint(-8, 9, (96, 192)).to(torch.float8_e4m3fn)
        scales = torch.arange(1, 97, dtype=torch.float32) / 128
        packed, ps = torch.ops.sgl_kernel.float8_linear_prepack_cpu(weight, scales)
        x = torch.randint(-8, 9, (4, 192)).to(weight.dtype)
        bias = torch.arange(96, dtype=torch.float32)
        scale = torch.tensor(0.125)
        ref = (x.float() @ weight.float().T * scale * scales + bias).bfloat16()
        for rows in (1, 2, 3, 4):
            out = torch.ops.sgl_kernel.float8_linear_cpu(
                x[:rows], scale, packed, ps, bias, torch.bfloat16
            )
            torch.testing.assert_close(out, ref[:rows], atol=0, rtol=0)

    @parametrize(
        M=[0, 1, 4, 11, 130], N=[128, 224], K=[512, 1024], has_bias=[False, True]
    )
    def test_fp8_w8a8_gemm(self, M, N, K, has_bias):
        # dynamic per-row activation quantization, 128-wide block weight scales
        weight = (torch.randn(N, K) * 8).to(torch.float8_e4m3fn)
        scales = (torch.rand(N, K // 128) + 0.5) * 0.02
        bias = torch.randn(N, dtype=torch.float32) if has_bias else None
        data = torch.randn(M, K, dtype=torch.bfloat16)

        x = data.float()
        row_scales = (x.abs().amax(dim=-1) / 448).clamp_min(
            torch.finfo(torch.float32).eps
        )
        xq = (
            (x * row_scales.reciprocal().unsqueeze(-1))
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        dq_weight = weight.float() * scales.repeat_interleave(128, dim=-1)
        ref = torch.matmul(xq.float(), dq_weight.T) * row_scales.unsqueeze(-1)
        if has_bias:
            ref = ref + bias
        ref = ref.to(torch.bfloat16)

        packed_weight, packed_scales = torch.ops.sgl_kernel.float8_linear_prepack_cpu(
            weight, scales
        )
        atol = rtol = precision[ref.dtype]

        out = torch.ops.sgl_kernel.float8_linear_cpu(
            xq, row_scales, packed_weight, packed_scales, bias, torch.bfloat16
        )
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

        out = torch.ops.sgl_kernel.fp8_scaled_mm_with_quant(
            data, None, True, packed_weight, packed_scales, bias, torch.bfloat16
        )
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    @parametrize(M=[1, 11], N=[128, 224], K=[512, 576], has_bias=[False, True])
    def test_mxfp4_gemm(self, M, N, K, has_bias):
        prepack = True
        dtype = torch.bfloat16

        A = torch.randn((M, K), dtype=dtype) / 10

        # we randomly generate Bq and Bs, then dequantize it to BFloat16 as reference
        Bq = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
        Bs = torch.randint(126, 127, (N, K // 32), dtype=torch.uint8)

        Bdq = MXFP4QuantizeUtil.dequantize(Bq, dtype, Bs)

        B_packed = torch.ops.sgl_kernel.convert_weight_packed(Bq)
        Bs_packed = torch.ops.sgl_kernel.convert_scale_packed(Bs)

        bias = torch.randn(N) if has_bias else None

        ref = torch.matmul(A.float(), Bdq.float().t()).bfloat16()
        if bias is not None:
            ref.add_(bias.view(1, -1))

        out = torch.ops.sgl_kernel.mxfp4_scaled_mm_cpu(
            A, B_packed, Bs_packed, bias, prepack
        )

        atol = rtol = precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)

    @parametrize(
        M=[1, 32, 129], N=[4096], K=[4096], group_size=[128], has_bias=[False, True]
    )
    def test_int4_awq_gemm(self, M, N, K, group_size, has_bias):
        awq_weight = torch.randint(-128, 128, (K, N // 8)).to(torch.int)
        awq_zero = torch.randint(0, 10, (K // group_size, N // 8)).to(torch.int)
        awq_scales = torch.rand(int(K // group_size), N).to(torch.bfloat16)
        bf16_weight, _ = unpack_and_dequant_awq(
            awq_weight, awq_zero, awq_scales, 4, 128
        )
        if has_bias:
            bias = torch.rand(bf16_weight.shape[0]).to(torch.float)
        else:
            bias = None
        x = torch.rand(M, bf16_weight.size(-1)).to(torch.bfloat16)
        ref_res = torch.nn.functional.linear(
            x, bf16_weight, bias=bias.to(torch.bfloat16) if has_bias else None
        )

        packed_weight, packed_zero, packed_scales = (
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                awq_weight, awq_zero, awq_scales, 0, is_symmetric=False
            )
        )
        target_res = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            x,
            packed_weight,
            packed_zero,
            packed_scales,
            bias,
        )

        atol = rtol = precision[ref_res.dtype]
        torch.testing.assert_close(ref_res, target_res, atol=atol, rtol=rtol)

    def test_int4_awq_ignores_is_symmetric(self):
        """AWQ always reads qzeros as stored, so is_symmetric must not change the packing."""
        torch.manual_seed(127)
        weight = torch.randint(-128, 128, (256, 4)).to(torch.int)
        zeros = torch.full((2, 4), 0x88888888 - (1 << 32), dtype=torch.int32)
        scales = torch.rand(2, 32).to(torch.bfloat16)
        asym = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            weight, zeros, scales, 0, is_symmetric=False
        )
        sym = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            weight, zeros, scales, 0, is_symmetric=True
        )
        for a, s in zip(asym, sym):
            torch.testing.assert_close(a, s, rtol=0, atol=0)

    @parametrize(
        M=[1, 32, 129], N=[4096], K=[4096], group_size=[128], has_bias=[False, True]
    )
    def test_int4_gptq_gemm(self, M, N, K, group_size, has_bias):
        torch.manual_seed(127)
        gptq_weight = torch.randint(-128, 128, (K // 8, N)).to(torch.int)
        gptq_zero = torch.randint(0, 10, (K // group_size, N // 8)).to(torch.int)
        gptq_scales = (torch.rand(K // group_size, N) / 10 + 0.01).to(torch.bfloat16)

        reference_weight = unpack_and_dequant_gptq(
            gptq_weight, gptq_zero, gptq_scales.float()
        )
        if has_bias:
            bias = torch.rand(reference_weight.shape[0]).to(torch.float)
        else:
            bias = None
        x = torch.rand(M, reference_weight.size(-1)).to(torch.bfloat16)
        ref_res = torch.nn.functional.linear(x.float(), reference_weight, bias=bias).to(
            torch.bfloat16
        )

        packed_weight, packed_zero, packed_scales = (
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                gptq_weight, gptq_zero, gptq_scales, 1
            )
        )
        target_res = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            x,
            packed_weight,
            packed_zero,
            packed_scales,
            bias,
        )

        atol = rtol = precision[ref_res.dtype]
        torch.testing.assert_close(ref_res, target_res, atol=atol, rtol=rtol)

    @parametrize(
        batch_size=[1, 32],
        packed_zero=[0x77777777, -2004318072],
        has_bias=[False, True],
    )
    def test_int4_gptq_symmetric_gemm(self, batch_size, packed_zero, has_bias):
        """Symmetric GPTQ must use zero point eight for both checkpoint encodings."""
        generator = torch.Generator().manual_seed(127)
        input_size, output_size, group_size = 256, 32, 128
        quantized_weight = torch.randint(
            0, 16, (input_size, output_size), generator=generator, dtype=torch.int32
        )
        shifts = torch.arange(8, dtype=torch.int64).view(1, 8, 1) * 4
        gptq_weight = (
            (quantized_weight.reshape(input_size // 8, 8, output_size).long() << shifts)
            .sum(dim=1)
            .to(torch.int32)
        )
        gptq_zero = torch.full(
            (input_size // group_size, output_size // 8),
            packed_zero,
            dtype=torch.int32,
        )
        original_zero = gptq_zero.clone()
        scales = (
            torch.rand(input_size // group_size, output_size, generator=generator) / 32
            + 0.03125
        ).to(torch.bfloat16)
        expanded_scales = scales.float().repeat_interleave(group_size, dim=0)
        reference_weight = (quantized_weight.float() - 8) * expanded_scales
        inputs = torch.ones(batch_size, input_size, dtype=torch.bfloat16)
        bias = torch.rand(output_size, generator=generator) if has_bias else None
        reference = torch.nn.functional.linear(
            inputs.float(), reference_weight.t(), bias
        ).to(torch.bfloat16)

        packed_weight, packed_zero_points, packed_scales = (
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                gptq_weight, gptq_zero, scales, 1, is_symmetric=True
            )
        )
        torch.testing.assert_close(
            packed_zero_points, torch.full_like(packed_zero_points, 8)
        )
        torch.testing.assert_close(gptq_zero, original_zero, rtol=0, atol=0)
        actual = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            inputs, packed_weight, packed_zero_points, packed_scales, bias
        )
        atol = rtol = precision[reference.dtype]
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)


class TestFp8LinearAutoSelect(CustomTestCase):
    N, K, M = 256, 512, 5

    def _run(self, config, w8a8):
        method = Fp8LinearMethod(config)
        layer = torch.nn.Module()
        layer.tp_group = None
        layer.logical_widths = [self.N]
        method.create_weights(
            layer,
            self.K,
            [self.N],
            self.K,
            self.N,
            torch.bfloat16,
            weight_loader=lambda *args, **kwargs: None,
        )
        weight = (torch.randn(self.N, self.K) * 8).to(torch.float8_e4m3fn)
        layer.weight.data = weight
        if config.weight_block_size is not None:
            scales = (torch.rand(self.N // 128, self.K // 128) + 0.5) * 0.02
            layer.weight_scale_inv.data = scales
            dq_weight = weight.float() * scales.repeat_interleave(
                128, 0
            ).repeat_interleave(128, 1)
        else:
            layer.weight_scale.data = torch.tensor([0.02])
            layer.input_scale.data = torch.tensor([0.05])
            dq_weight = weight.float() * 0.02
        x = torch.randn(self.M, self.K, dtype=torch.bfloat16)
        with mock.patch.object(fp8_module, "cpu_fp8_w8a8_available", return_value=w8a8):
            method.process_weights_after_loading(layer)
            out = method.apply(layer, x)
        ref = x.float() @ dq_weight.T
        return layer, (out.float() - ref).norm() / ref.norm()

    def test_availability_follows_hardware(self):
        supported = torch.ops.sgl_kernel.fp8_w8a8_supported_cpu()
        self.assertEqual(cpu_fp8_w8a8_available(), supported)
        if supported:
            self.assertTrue(cpu_has_amx_support())

    def test_w8a8_checkpoint_reload(self):
        """Reloading one layer must not change another layer's weights or scales."""
        for block in ([128, 128], None):
            with self.subTest(block=block):
                method = Fp8LinearMethod(
                    Fp8Config(
                        is_checkpoint_fp8_serialized=True,
                        activation_scheme="dynamic" if block else "static",
                        weight_block_size=block,
                    )
                )
                layer = nn.Module()
                layer.tp_group = None
                method.create_weights(
                    layer,
                    self.K,
                    [128, 128],
                    self.K,
                    self.N,
                    torch.bfloat16,
                    weight_loader=lambda param, value: param.data.copy_(value),
                )
                checkpoint = {
                    name: torch.ones_like(param)
                    for name, param in layer.named_parameters()
                }
                x = torch.ones(self.M, self.K, dtype=torch.bfloat16)
                with mock.patch.object(
                    fp8_module, "cpu_fp8_w8a8_available", return_value=True
                ):
                    untouched, _ = self._run(method.quant_config, w8a8=True)
                    probe = torch.randn_like(x)
                    expected = method.apply(untouched, probe)
                    for value in (1, 2):
                        method.restore_weights_before_loading(untouched)
                        method.restore_weights_before_loading(layer)
                        checkpoint["weight"].fill_(value)
                        for name, param in layer.named_parameters():
                            self.assertEqual(param.shape, checkpoint[name].shape)
                            param.weight_loader(param, checkpoint[name])
                        method.process_weights_after_loading(layer)
                        method.process_weights_after_loading(untouched)
                        torch.testing.assert_close(
                            method.apply(untouched, probe), expected, atol=0, rtol=0
                        )
                        out = method.apply(layer, x)
                        torch.testing.assert_close(
                            out, torch.full_like(out, value * self.K)
                        )

    def test_block_quant_weight_only_and_w8a8(self):
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        layer, err = self._run(config, w8a8=False)
        self.assertFalse(layer.use_f8f8)
        self.assertLess(err, 0.01)
        layer, err = self._run(config, w8a8=True)
        self.assertTrue(layer.use_f8f8)
        self.assertEqual(layer.weight.dim(), 4)
        self.assertLess(err, 0.05)

    def test_static_zero_weight_scales(self):
        """Zero-scale FP8 shards must stay zero rather than becoming NaNs."""
        for widths in ([256], [128, 128]):
            with self.subTest(widths=widths):
                weight = torch.zeros(sum(widths), 128, dtype=torch.float8_e4m3fn)
                _, result = fp8_module.requantize_with_max_scale_cpu(
                    weight, torch.zeros(len(widths)), widths
                )
                self.assertEqual(result.float().count_nonzero().item(), 0)

    def test_static_per_tensor_weight_only_and_w8a8(self):
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True, activation_scheme="static"
        )
        layer, err = self._run(config, w8a8=False)
        self.assertEqual(layer.weight.dim(), 2)
        self.assertLess(err, 0.01)
        layer, err = self._run(config, w8a8=True)
        self.assertEqual(layer.weight.dim(), 4)
        self.assertLess(err, 0.05)


if __name__ == "__main__":
    unittest.main()

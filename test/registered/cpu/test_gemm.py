import unittest

# TODO: use interface in cpu.py
import sgl_kernel  # noqa: F401
import torch
import torch.nn as nn

from sglang.kernels.ops.gemm import fp8_scaled_mm_cpu
from sglang.kernels.ops.quantization import fp8_linear_prepack_cpu
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.utils import requantize_with_max_scale
from sglang.srt.model_executor.cpu_graph_runner import register_fake_ops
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
        M=[1, 3, 16, 101],
        N=[1, 12, 16, 36, 128, 32 * 13],
        K=[32 * 16],
        has_bias=[False, True],
        out_dtype=[None, torch.float32],
        dim=[2, 3],
    )
    def test_bf16_gemm(self, M, N, K, has_bias, out_dtype, dim):
        mat1 = torch.randn(M, K, dtype=torch.bfloat16)
        mat2 = torch.randn(N, K, dtype=torch.bfloat16)
        if dim == 3:
            mat1 = mat1.unsqueeze(0).repeat(2, 1, 1)

        ref = torch.matmul(mat1.float(), mat2.float().t())
        bias = torch.randn(N, dtype=torch.float32) if has_bias else None
        if has_bias:
            ref.add_(bias)

        expected_dtype = out_dtype if out_dtype is not None else torch.bfloat16
        ref = ref.to(expected_dtype)

        out = torch.ops.sgl_kernel.weight_packed_linear(
            mat1, mat2, bias, False, out_dtype
        )

        packed_mat2 = torch.ops.sgl_kernel.convert_weight_packed(mat2)
        self.assertEqual(packed_mat2.dtype, mat2.dtype)
        self.assertEqual(packed_mat2.shape, mat2.shape)
        out2 = torch.ops.sgl_kernel.weight_packed_linear(
            mat1, packed_mat2, bias, True, out_dtype
        )

        self.assertEqual(out.dtype, expected_dtype)
        self.assertEqual(out2.dtype, expected_dtype)
        atol = rtol = 1e-2 if expected_dtype == torch.float32 else precision[ref.dtype]
        torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)
        torch.testing.assert_close(ref, out2, atol=atol, rtol=rtol)

    @parametrize(
        M=[1, 4, 16, 256],
        N=[1, 12, 36],
        K=[32 * 16],
        has_bias=[False, True],
        use_post_sigmul=[False, True],
    )
    def test_gemm_with_small_oc(self, M, N, K, has_bias, use_post_sigmul):
        # weight_packed_linear with float16 VNNI-2 weights requires AMX-FP16 (GNR+);
        # SPR CI runners only support AMX-BF16/INT8.
        dtype = torch.bfloat16
        use_post_sigmul = use_post_sigmul and N == 1
        mat_mul = None if not use_post_sigmul else torch.randn(M, 2 * K, dtype=dtype)
        mat1 = torch.randn(M, K, dtype=dtype)
        mat2 = torch.randn(N, K, dtype=dtype)
        bias = torch.randn(N, dtype=torch.float32) if has_bias else None

        ref = torch.matmul(mat1.float(), mat2.float().t())
        if has_bias:
            ref.add_(bias)
        packed_mat2 = torch.ops.sgl_kernel.convert_weight_packed(mat2)
        if use_post_sigmul:
            ref = (torch.sigmoid(ref) * mat_mul.float()).to(dtype)
            out = torch.ops.sgl_kernel.fused_linear_sigmoid_mul(
                mat1, packed_mat2, bias, True, mat_mul
            )
            atol = rtol = precision[ref.dtype]
            torch.testing.assert_close(ref, out, atol=atol, rtol=rtol)
        else:
            for out_dtype in (None, torch.float32):
                expected_dtype = out_dtype if out_dtype is not None else dtype
                out = torch.ops.sgl_kernel.weight_packed_linear(
                    mat1, packed_mat2, bias, True, out_dtype
                )
                self.assertEqual(out.dtype, expected_dtype)
                atol = rtol = (
                    1e-2 if expected_dtype == torch.float32 else precision[dtype]
                )
                torch.testing.assert_close(
                    ref.to(expected_dtype), out, atol=atol, rtol=rtol
                )

    @parametrize(
        M=[1, 3, 16, 64, 256],
        N=[8, 36, 128, 256],
        K=[53, 512],
        dtype=[torch.bfloat16, torch.float16],
        has_bias=[False, True],
    )
    def test_linear_bf16_fp32_cpu(self, M, N, K, dtype, has_bias):
        mat1 = torch.randn(M, K, dtype=dtype) * 0.25
        mat2 = torch.randn(N, K, dtype=torch.float32) * 0.25
        bias = torch.randn(N, dtype=torch.float32) * 0.1 if has_bias else None

        ref = torch.nn.functional.linear(mat1.float(), mat2, bias)
        out = torch.ops.sgl_kernel.linear_bf16_fp32_cpu(mat1, mat2, bias)

        self.assertEqual(out.dtype, torch.float32)
        tol = 1e-3 if (dtype == torch.bfloat16 and M >= 64 and K % 32 == 0) else 1e-4
        torch.testing.assert_close(out, ref, atol=tol, rtol=tol)

    @parametrize(has_bias=[False, True])
    def test_linear_bf16_fp32_cpu_amx_splitk(self, has_bias):
        M, N, K = 64, 128, 2560
        mat1 = torch.randn(M, K, dtype=torch.bfloat16) * 0.25
        mat2 = torch.randn(N, K, dtype=torch.float32) * 0.25
        bias = torch.randn(N, dtype=torch.float32) * 0.1 if has_bias else None

        ref = torch.nn.functional.linear(mat1.float(), mat2, bias)
        out = torch.ops.sgl_kernel.linear_bf16_fp32_cpu(mat1, mat2, bias)

        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-3)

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

    def test_fp8_linear_prepack_inputs(self):
        weight = torch.randn(64 * 128 + 1).to(torch.float8_e4m3fn)[1:].view(64, 128)
        scale = torch.tensor([0.02])
        packed, ps = fp8_linear_prepack_cpu(weight, scale, [])
        self.assertEqual(scale.shape, (1,))
        for w, s, block in (
            (weight[:, :0], scale, []),
            (weight, torch.rand(1, 0), [128, 128]),
            (weight, torch.rand(1, 2), [128, 0]),
        ):
            with self.assertRaises(RuntimeError):
                fp8_linear_prepack_cpu(w, s, block)
        with self.assertRaisesRegex(RuntimeError, "positive input feature dimension"):
            fp8_scaled_mm_cpu(torch.empty(2, 0), packed, ps, [], None, scale)
        with self.assertRaisesRegex(RuntimeError, "bias"):
            fp8_scaled_mm_cpu(
                torch.randn(8, 128).bfloat16(), packed, ps, [], torch.randn(32), scale
            )

    @torch.random.fork_rng(devices=[])
    def test_fp8_single_token(self):
        register_fake_ops(tp_size=1)
        compiled = torch.compile(fp8_scaled_mm_cpu, backend="eager", fullgraph=True)
        for k, scale in (
            (1024, 0.0),
            (8192, 0.013),
            (8256, 0.013),
            (8192, None),
            (8320, None),
        ):
            with self.subTest(k=k, scale=scale):
                dynamic = scale is None
                block = [128, 128] if dynamic else []
                scales = torch.rand(1, k // 128) if dynamic else torch.tensor([0.02])
                weight = torch.randn(64, k).to(torch.float8_e4m3fn)
                packed, ps = fp8_linear_prepack_cpu(weight, scales, block)
                bias = None if dynamic else torch.randn(64, dtype=torch.bfloat16)
                input_scale = None if dynamic else torch.tensor(scale)
                args = (packed, ps, block, bias, input_scale)
                x = torch.randn(1, 1, k, dtype=torch.bfloat16)
                for row in (x, torch.zeros_like(x)):
                    out = compiled(row, *args)
                    ref = fp8_scaled_mm_cpu(row.expand(1, 2, k), *args)
                    torch.testing.assert_close(out, ref[:, :1], atol=0, rtol=0)
                    if scale == 0 and packed.ndim == 4:
                        torch.testing.assert_close(out, bias.view(1, 1, -1))

    @torch.random.fork_rng(devices=[])
    @parametrize(
        M=[0, 1, 2, 3, 4, 11, 130],
        has_bias=[False, True],
        case=[
            (128, 512, 128, torch.bfloat16, False),
            (224, 1024, 128, torch.bfloat16, False),
            (96, 192, 192, torch.bfloat16, True),
            (128, 128, 128, torch.float16, False),
            (128, 128, 128, torch.float32, False),
        ],
    )
    def test_fp8_linear_gemm(self, M, has_bias, case):
        n, k, group_k, dtype, static = case
        block = [32, group_k]
        weight = torch.randint(-8, 9, (n, k)).to(torch.float8_e4m3fn)
        scales = torch.randint(1, 9, (n // 32, k // group_k)).float() / 256
        packed, ps = fp8_linear_prepack_cpu(weight, scales, block)
        if packed.ndim == 2 and (static or dtype != torch.bfloat16):
            self.skipTest("Requires native AMX-FP8")
        bias = torch.randn(n) if has_bias else None
        data = torch.randn(1, M, 2 * k, dtype=dtype)
        x = data[..., :k] if has_bias or packed.ndim == 2 else data[..., ::2]
        if M > 1:
            x[:, :1].zero_()
        scale = torch.tensor(0.125) if static else None
        out = fp8_scaled_mm_cpu(x, packed, ps, block, bias, scale)

        ref = x.float()
        if packed.ndim == 4:
            if scale is None:
                scale = (ref.abs().amax(-1, keepdim=True) / 448).clamp_min(
                    torch.finfo(torch.float32).eps
                )
            ref = (
                (ref * scale.reciprocal())
                .clamp(-448, 448)
                .to(torch.float8_e4m3fn)
                .float()
            )
        dq = weight.float() * scales.repeat_interleave(32, 0).repeat_interleave(
            group_k, 1
        )
        ref = ref @ dq.T
        if packed.ndim == 4:
            ref *= scale
        if has_bias:
            ref += bias
        torch.testing.assert_close(
            out, ref.to(dtype), atol=precision[dtype], rtol=precision[dtype]
        )

    @parametrize(M=[1, 11], N=[128, 224], K=[512, 576], has_bias=[False, True])
    def test_mxfp4_gemm(self, M, N, K, has_bias):
        prepack = True
        dtype = torch.bfloat16

        A = torch.randn((M, K), dtype=dtype) / 10

        # we randomly generate Bq and Bs, then dequantize it to BFloat16 as reference
        Bq = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
        Bs = torch.randint(126, 127, (N, K // 32), dtype=torch.uint8)

        Bdq = MXFP4QuantizeUtil.dequantize(Bq, dtype, Bs)

        from sglang.srt.layers.amx_utils import CPUQuantMethod

        B_packed, Bs_packed, _ = torch.ops.sgl_kernel.convert_mxfp4_weight_packed(
            Bq, Bs, CPUQuantMethod.MXFP4_W4A16
        )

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
        M=[1, 4, 11],
        N=[128],
        K=[512, 1088],
        has_bias=[False, True],
        dtype=[torch.bfloat16, torch.float16],
    )
    def test_mxfp4_w4a8_gemm(self, M, N, K, has_bias, dtype):
        from sglang.srt.layers.amx_utils import CPUQuantMethod

        torch.manual_seed(0)
        # Include asymmetric positive shift and an outlier channel to exercise
        # grouped asymmetric uint8 activation quantization.
        A = (torch.randn((M, K), dtype=torch.float32) * 0.1 + 0.25).to(dtype)
        A[:, 0] = 3.5

        Bq = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8)
        Bs = torch.randint(123, 127, (N, K // 32), dtype=torch.uint8)
        Bdq = MXFP4QuantizeUtil.dequantize(Bq, torch.bfloat16, Bs)

        B_packed, ch_scales, group_shifts = (
            torch.ops.sgl_kernel.convert_mxfp4_weight_packed(
                Bq, Bs, CPUQuantMethod.MXFP4_W4A8_INT8
            )
        )
        bias = torch.randn(N, dtype=torch.float32) * 0.05 if has_bias else None

        ref = torch.matmul(A.float(), Bdq.float().t())
        if bias is not None:
            ref = ref + bias.view(1, -1)

        out = torch.ops.sgl_kernel.mxfp4_w4a8_scaled_mm_cpu(
            A, B_packed, ch_scales, group_shifts, bias
        )
        self.assertEqual(out.dtype, dtype)
        rel_l2 = (out.float() - ref).norm() / ref.norm()
        self.assertLess(rel_l2.item(), 0.02, f"MXFP4 W4A8 GEMM rel_l2={rel_l2:.5f}")

        if M > 1:
            out_single = torch.ops.sgl_kernel.mxfp4_w4a8_scaled_mm_cpu(
                A[:1].contiguous(), B_packed, ch_scales, group_shifts, bias
            )
            torch.testing.assert_close(out[:1], out_single, atol=0, rtol=0)

    @parametrize(
        M=[1, 32, 129],
        N=[4096],
        K=[4096],
        group_size=[32, 64, 128],
        has_bias=[False, True],
    )
    def test_int4_awq_gemm(self, M, N, K, group_size, has_bias):
        awq_weight = torch.randint(-128, 128, (K, N // 8)).to(torch.int)
        awq_zero = torch.randint(0, 10, (K // group_size, N // 8)).to(torch.int)
        awq_scales = torch.rand(int(K // group_size), N).to(torch.bfloat16)
        bf16_weight, _ = unpack_and_dequant_awq(
            awq_weight, awq_zero, awq_scales, 4, group_size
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

        rel_l2 = (target_res.float() - ref_res.float()).norm() / ref_res.float().norm()
        self.assertLess(rel_l2.item(), 0.01, f"INT4 AWQ GEMM rel_l2={rel_l2:.5f}")
        if M > 1:
            single_res = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                x[:1].contiguous(), packed_weight, packed_zero, packed_scales, bias
            )
            torch.testing.assert_close(target_res[:1], single_res, atol=0, rtol=0)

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
        M=[1, 32, 129],
        N=[4096],
        K=[4096],
        group_size=[32, 64, 128],
        has_bias=[False, True],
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

        rel_l2 = (target_res.float() - ref_res.float()).norm() / ref_res.float().norm()
        self.assertLess(rel_l2.item(), 0.01, f"INT4 GPTQ GEMM rel_l2={rel_l2:.5f}")
        if M > 1:
            single_res = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                x[:1].contiguous(), packed_weight, packed_zero, packed_scales, bias
            )
            torch.testing.assert_close(target_res[:1], single_res, atol=0, rtol=0)

    @parametrize(is_symmetric=[False, True])
    def test_int4_gptq_moe_packing_matches_per_expert(self, is_symmetric):
        """3D MoE INT4 packing must match stacked 2D per-expert packing bit-for-bit."""
        generator = torch.Generator().manual_seed(127)
        num_experts, input_size, output_size, group_size = 3, 256, 64, 128
        weight = torch.randint(
            -(1 << 31),
            1 << 31,
            (num_experts, input_size // 8, output_size),
            generator=generator,
            dtype=torch.int32,
        )
        zeros = torch.randint(
            -(1 << 31),
            1 << 31,
            (num_experts, input_size // group_size, output_size // 8),
            generator=generator,
            dtype=torch.int32,
        )
        scales = torch.rand(
            num_experts,
            input_size // group_size,
            output_size,
            generator=generator,
            dtype=torch.bfloat16,
        )
        actual = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            weight, zeros, scales, 1, is_symmetric=is_symmetric
        )
        per_expert = [
            torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
                weight[i], zeros[i], scales[i], 1, is_symmetric=is_symmetric
            )
            for i in range(num_experts)
        ]
        for idx in range(3):
            expected = torch.stack([res[idx] for res in per_expert], dim=0)
            torch.testing.assert_close(actual[idx], expected, atol=0, rtol=0)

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
        # Symmetric packing omits qzeros (implicit zp=8) and stores 64B cache-line-aligned int16 multipliers.
        self.assertEqual(packed_zero_points.size(-1), 64)
        torch.testing.assert_close(gptq_zero, original_zero, rtol=0, atol=0)
        actual = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
            inputs, packed_weight, packed_zero_points, packed_scales, bias
        )
        rel_l2 = (actual.float() - reference.float()).norm() / reference.float().norm()
        self.assertLess(rel_l2.item(), 0.01, f"INT4 GPTQ symmetric rel_l2={rel_l2:.5f}")
        if batch_size > 1:
            single = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                inputs[:1].contiguous(),
                packed_weight,
                packed_zero_points,
                packed_scales,
                bias,
            )
            torch.testing.assert_close(actual[:1], single, atol=0, rtol=0)

    @parametrize(
        M=[1, 32],
        group_size=[32, 128],
        is_symmetric=[False, True],
    )
    def test_int4_negative_scales_gemm(self, M, group_size, is_symmetric):
        """AutoRound INT4 checkpoints can contain signed (negative) group scales."""
        torch.manual_seed(127)
        N, K = 256, 1024
        gptq_weight = torch.randint(-128, 128, (K // 8, N), dtype=torch.int32)
        gptq_zero = torch.randint(0, 10, (K // group_size, N // 8), dtype=torch.int32)
        # Half of the group scales are negative.
        signs = torch.where(torch.rand(K // group_size, N) > 0.5, 1.0, -1.0)
        gptq_scales = ((torch.rand(K // group_size, N) / 10 + 0.01) * signs).to(
            torch.bfloat16
        )
        if is_symmetric:
            bitshifts = torch.arange(0, 32, 4, dtype=torch.int32)
            q_u4 = (
                (gptq_weight.unsqueeze(1) >> bitshifts.view(1, 8, 1)) & 0xF
            ).reshape(K, N)
            ref_w = (
                (q_u4.float() - 8.0)
                * gptq_scales.float().repeat_interleave(group_size, dim=0)
            ).t()
        else:
            ref_w = unpack_and_dequant_gptq(gptq_weight, gptq_zero, gptq_scales.float())

        x = torch.randn(M, K, dtype=torch.bfloat16)
        ref = torch.nn.functional.linear(x.float(), ref_w).to(torch.bfloat16)
        pw, pz, ps = torch.ops.sgl_kernel.convert_weight_packed_scale_zp(
            gptq_weight, gptq_zero, gptq_scales, 1, is_symmetric=is_symmetric
        )
        actual = torch.ops.sgl_kernel.int4_scaled_mm_cpu(x, pw, pz, ps, None)
        rel_l2 = (actual.float() - ref.float()).norm() / ref.float().norm()
        self.assertLess(
            rel_l2.item(), 0.02, f"INT4 negative scales rel_l2={rel_l2:.5f}"
        )
        if M > 1:
            single = torch.ops.sgl_kernel.int4_scaled_mm_cpu(
                x[:1].contiguous(), pw, pz, ps, None
            )
            torch.testing.assert_close(actual[:1], single, atol=0, rtol=0)


class TestFp8LinearAutoSelect(CustomTestCase):
    N, K, M = 256, 512, 5

    def _run(self, config, weight_only=False):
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
        layer.cpu_w8a16_only = weight_only
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x)
        ref = x.float() @ dq_weight.T
        return layer, (out.float() - ref).norm() / ref.norm()

    @parametrize(weight_only=[False, True])
    def test_fp8_checkpoint_reload(self, weight_only):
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
                layer.cpu_w8a16_only = weight_only
                untouched, _ = self._run(method.quant_config, weight_only=weight_only)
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

    @parametrize(block=[None, [128, 128]], weight_only=[False, True])
    def test_fp8_linear_dispatch(self, block, weight_only):
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic" if block else "static",
            weight_block_size=block,
        )
        layer, err = self._run(config, weight_only=weight_only)
        if weight_only:
            self.assertEqual(layer.weight.ndim, 2)
        self.assertLess(err, 0.05 if layer.weight.ndim == 4 else 0.01)

    def test_static_zero_weight_scales(self):
        """Zero-scale FP8 shards must stay zero rather than becoming NaNs."""
        for widths in ([256], [128, 128]):
            with self.subTest(widths=widths):
                weight = torch.zeros(sum(widths), 128, dtype=torch.float8_e4m3fn)
                _, result = requantize_with_max_scale(
                    weight, torch.zeros(len(widths)), widths
                )
                self.assertEqual(result.float().count_nonzero().item(), 0)

    def test_fp8_scaled_mm_32x32(self):
        torch.manual_seed(0)
        N, K = 128, 256
        bn, bk = 32, 32
        for M in [1, 3, 33]:
            with self.subTest(M=M):
                x = torch.randn(M, K, dtype=torch.bfloat16)
                w_fp32 = torch.randn(N, K) * 0.5
                w_blk = w_fp32.view(N // bn, bn, K // bk, bk)
                scales = (
                    (w_blk.abs().amax(dim=(1, 3)).clamp_min(1e-6) / 448.0)
                    .float()
                    .contiguous()
                )
                w_q = (
                    (w_blk / scales[:, None, :, None])
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(N, K)
                    .contiguous()
                )
                w_deq = (
                    w_q.float().view(N // bn, bn, K // bk, bk)
                    * scales[:, None, :, None]
                ).view(N, K).bfloat16()
                ref = torch.matmul(x.float(), w_deq.float().t()).bfloat16()
                packed_w = torch.ops.sgl_kernel.convert_weight_packed(w_q)
                out = torch.ops.sgl_kernel.fp8_scaled_mm_cpu(
                    x, packed_w, scales, [bn, bk], None, torch.bfloat16, True
                )
                self.assertTrue(torch.allclose(out, ref, atol=1.5e-1, rtol=2e-2))

    def test_fp8_scaled_bmm(self):
        torch.manual_seed(0)
        G, N, K = 2, 128, 256
        bn, bk = 32, 32
        for M in [1, 3, 33]:
            with self.subTest(M=M):
                x = torch.randn(M, G, K, dtype=torch.bfloat16)
                w_fp32 = torch.randn(G, N, K) * 0.5
                w_blk = w_fp32.view(G, N // bn, bn, K // bk, bk)
                scales = (
                    (w_blk.abs().amax(dim=(2, 4)).clamp_min(1e-6) / 448.0)
                    .float()
                    .contiguous()
                )
                w_q = (
                    (w_blk / scales[:, :, None, :, None])
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                    .view(G, N, K)
                    .contiguous()
                )
                w_deq = (
                    w_q.float().view(G, N // bn, bn, K // bk, bk)
                    * scales[:, :, None, :, None]
                ).view(G, N, K).bfloat16()
                ref = torch.einsum("mgk,gnk->mgn", x.float(), w_deq.float()).bfloat16()
                packed_w = torch.ops.sgl_kernel.convert_weight_packed(
                    w_q.view(G * N, K)
                ).view(G, N, K)
                out = torch.ops.sgl_kernel.fp8_scaled_bmm_cpu(
                    x, packed_w, scales, [bn, bk], torch.bfloat16, True
                )
                out_unpacked = torch.ops.sgl_kernel.fp8_scaled_bmm_cpu(
                    x, w_q, scales, [bn, bk], torch.bfloat16, False
                )
                self.assertTrue(torch.allclose(out, ref, atol=1.5e-1, rtol=2e-2))
                self.assertTrue(torch.equal(out, out_unpacked))

        # Empty batch (M=0) and torch.compile(fullgraph=True) fake op check
        from sglang.srt.model_executor.cpu_graph_runner import (
            register_fake_ops,
            register_inductor_fallback_ops,
        )

        register_fake_ops(1)
        register_inductor_fallback_ops()

        x_empty = torch.empty(0, G, K, dtype=torch.bfloat16)
        out_empty = torch.ops.sgl_kernel.fp8_scaled_bmm_cpu(
            x_empty, packed_w, scales, [bn, bk], torch.bfloat16, True
        )
        self.assertEqual(out_empty.shape, (0, G, N))

        @torch.compile(fullgraph=True)
        def compiled_bmm(a, b, s):
            return torch.ops.sgl_kernel.fp8_scaled_bmm_cpu(
                a, b, s, [bn, bk], torch.bfloat16, True
            )

        out_compiled = compiled_bmm(x, packed_w, scales)
        self.assertTrue(torch.equal(out_compiled, out))


if __name__ == "__main__":
    unittest.main()

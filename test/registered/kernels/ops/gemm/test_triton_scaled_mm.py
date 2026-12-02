import itertools
import unittest
from typing import Optional

import torch
import torch.testing

from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm
from sglang.kernels.ops.gemm.int8_kernel import cuda_int8_scaled_mm
from sglang.srt.utils.device import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=12, suite="base-b-test-1-gpu-small-amd")


def torch_scaled_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference implementation using float32 for stability"""
    out = torch.mm(a.to(torch.float32), b.to(torch.float32))
    out = scale_a.to(torch.float32) * out * scale_b.to(torch.float32).T
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out.to(out_dtype)


class TestScaledMM(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not (torch.cuda.is_available() or torch.xpu.is_available()):
            raise unittest.SkipTest("No CUDA or XPU device available")
        cls._device = get_device()
        torch.set_default_device(cls._device)

    def _make_inputs(self, M, K, N, in_dtype):
        if in_dtype == torch.int8:
            a = torch.randint(-8, 8, (M, K), dtype=in_dtype, device=self._device)
            b = torch.randint(-8, 8, (K, N), dtype=in_dtype, device=self._device)
        else:  # fp8
            a = torch.clamp(
                0.1 * torch.randn((M, K), dtype=torch.float16, device=self._device),
                -0.3,
                0.3,
            ).to(in_dtype)
            b = torch.clamp(
                0.1 * torch.randn((K, N), dtype=torch.float16, device=self._device),
                -0.3,
                0.3,
            ).to(in_dtype)
        return a, b

    def test_basic_cases(self):
        """Test core functionality with reduced precision requirements"""
        test_configs = [
            (32, 32, 32, torch.int8, torch.float16, False),
            (17, 64, 96, torch.int8, torch.float16, False),
            (64, 64, 64, torch.int8, torch.float16, True),
        ]

        try:
            torch.tensor([1.0], dtype=torch.float8_e4m3fn, device=self._device)
            test_configs.append((32, 32, 32, torch.float8_e4m3fn, torch.float16, False))
            test_configs.append((17, 64, 96, torch.float8_e4m3fn, torch.float16, False))
        except:
            print("FP8 not supported, skipping")

        for M, K, N, in_dtype, out_dtype, with_bias in test_configs:
            with self.subTest(M=M, K=K, N=N, dtype=in_dtype, bias=with_bias):
                print(f"Currently testing with in_dtype: {in_dtype}")
                torch.manual_seed(42)

                input, weight = self._make_inputs(M, K, N, in_dtype)
                scale_a = 0.1 + 0.05 * torch.rand(
                    (M, 1), dtype=torch.float32, device=self._device
                )
                scale_b = 0.1 + 0.05 * torch.rand(
                    (N, 1), dtype=torch.float32, device=self._device
                )
                bias = (
                    0.01 * torch.randn((M, N), dtype=out_dtype, device=self._device)
                    if with_bias
                    else None
                )

                triton_out = triton_scaled_mm(
                    input, weight, scale_a, scale_b, out_dtype, bias
                )
                ref_out = torch_scaled_mm(
                    input, weight, scale_a, scale_b, out_dtype, bias
                )

                # Use relaxed tolerances
                rtol = 0.15 if in_dtype == torch.int8 else 0.25
                atol = 0.1 if in_dtype == torch.int8 else 0.15

                torch.testing.assert_close(triton_out, ref_out, rtol=rtol, atol=atol)

                scale_b_row = scale_b.t().contiguous()
                triton_out_row_scale = triton_scaled_mm(
                    input, weight, scale_a, scale_b_row, out_dtype, bias
                )
                torch.testing.assert_close(
                    triton_out_row_scale, ref_out, rtol=rtol, atol=atol
                )


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestCudaInt8ScaledMM(CustomTestCase):
    """The W8A8 int8 GEMM must run on every CUDA arch: sgl_kernel's CUTLASS kernel
    dispatches SM75-SM90 only and raised NotImplementedError on SM100/SM120."""

    def test_matches_exact_reference(self):
        torch.manual_seed(0)
        k = 512  # |acc| <= 512 * 127 * 127 < 2**24: exact in the int32 accumulator
        for m, n, with_bias, out_dtype in itertools.product(
            (1, 7, 300), (1280, 1344), (False, True), (torch.bfloat16, torch.float16)
        ):
            with self.subTest(m=m, n=n, bias=with_bias, out_dtype=out_dtype):
                a = torch.randint(-127, 128, (m, k), dtype=torch.int8, device="cuda")
                w = torch.randint(-127, 128, (n, k), dtype=torch.int8, device="cuda")
                sa = torch.rand(m, 1, device="cuda") * 1e-2 + 1e-3
                sb = torch.rand(n, 1, device="cuda") * 1e-2 + 1e-3
                bias = (
                    torch.randn(n, device="cuda").to(out_dtype) if with_bias else None
                )
                out = cuda_int8_scaled_mm(
                    mat_a=a,
                    mat_b=w.t(),
                    scales_a=sa,
                    scales_b=sb,
                    out_dtype=out_dtype,
                    bias=bias,
                )
                ref = (
                    (a.cpu().long() @ w.t().cpu().long()).double()
                    * sa.cpu().double()
                    * sb.cpu().double().reshape(1, -1)
                )
                if bias is not None:
                    ref = ref + bias.cpu().double()
                self.assertEqual(out.dtype, out_dtype)
                torch.testing.assert_close(
                    out.float().cpu(), ref.to(out_dtype).float(), rtol=1e-2, atol=1e-2
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

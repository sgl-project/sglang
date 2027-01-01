import contextlib
import unittest
from typing import Optional
from unittest import mock

import torch
import torch.testing

from sglang.kernels.ops.gemm import fp8_kernel
from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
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
        except (RuntimeError, TypeError, AttributeError):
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

    def _supported_fp8_dtype(self) -> Optional[torch.dtype]:
        if torch.cuda.is_available() and not torch.version.hip:
            if torch.cuda.get_device_capability(self._device) < (8, 9):
                return None
            return torch.float8_e4m3fn
        fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn
        try:
            torch.zeros((16, 16), dtype=fp8_dtype, device=self._device)
            return fp8_dtype
        except (RuntimeError, TypeError):
            return None

    def _make_quantized_pair(
        self,
        M: int,
        K: int,
        N: int,
        in_dtype: torch.dtype,
        col_major_weight: bool,
        scalar_scale: bool,
    ):
        a_fp32 = torch.randn((M, K), dtype=torch.float32, device=self._device)
        b_fp32 = torch.randn((K, N), dtype=torch.float32, device=self._device)
        max_val = 127.0 if in_dtype == torch.int8 else float(torch.finfo(in_dtype).max)
        if scalar_scale:
            scale_a = a_fp32.abs().amax().div(max_val).clamp_min(1e-6).reshape(1, 1)
            scale_b = b_fp32.abs().amax().div(max_val).clamp_min(1e-6).reshape(1, 1)
        else:
            scale_a = (
                a_fp32.abs().amax(dim=1, keepdim=True).div(max_val).clamp_min(1e-6)
            )
            scale_b = (
                b_fp32.abs()
                .amax(dim=0, keepdim=True)
                .t()
                .div(max_val)
                .clamp_min(1e-6)
                .contiguous()
            )
        if in_dtype == torch.int8:
            qa = (a_fp32 / scale_a).round().clamp(-128, 127).to(torch.int8)
            qb = (b_fp32 / scale_b.t()).round().clamp(-128, 127).to(torch.int8)
        else:
            qa = (a_fp32 / scale_a).clamp(-max_val, max_val).to(in_dtype)
            qb = (b_fp32 / scale_b.t()).clamp(-max_val, max_val).to(in_dtype)
        if col_major_weight:
            qb = qb.t().contiguous().t()
        return qa, qb, scale_a, scale_b

    @contextlib.contextmanager
    def _capture_kernel_launches(self):
        launches = []
        orig_run = fp8_kernel.scaled_mm_kernel.run

        def wrapped_run(*args, **kwargs):
            compiled = orig_run(*args, **kwargs)
            launches.append((kwargs, compiled))
            return compiled

        with mock.patch.object(
            fp8_kernel.scaled_mm_kernel, "run", side_effect=wrapped_run
        ):
            yield launches

    def test_large_m_heuristic_avoids_register_spills(self):
        """M > 128 heuristic compiles without spills on 16B-aligned strides."""
        dtypes = [torch.int8]
        fp8_dtype = self._supported_fp8_dtype()
        if fp8_dtype is not None:
            dtypes.append(fp8_dtype)

        for M, K, N in ((129, 64, 256), (129, 256, 24), (256, 256, 512)):
            for in_dtype in dtypes:
                for col_major_weight in (False, True):
                    with self.subTest(
                        M=M,
                        K=K,
                        N=N,
                        dtype=in_dtype,
                        col_major_weight=col_major_weight,
                    ):
                        torch.manual_seed(0)
                        qa, qb, scale_a, scale_b = self._make_quantized_pair(
                            M=M,
                            K=K,
                            N=N,
                            in_dtype=in_dtype,
                            col_major_weight=col_major_weight,
                            scalar_scale=False,
                        )
                        bias = 0.05 * torch.randn(
                            (N,), dtype=torch.bfloat16, device=self._device
                        )
                        with self._capture_kernel_launches() as launches:
                            out = triton_scaled_mm(
                                qa, qb, scale_a, scale_b, torch.bfloat16, bias=bias
                            )
                        self.assertEqual(len(launches), 1)
                        kwargs, compiled = launches[0]
                        strides_16b_aligned = (
                            max(qa.stride()) * qa.element_size()
                        ) % 16 == 0 and (max(qb.stride()) * qb.element_size()) % 16 == 0
                        if torch.cuda.is_available() and strides_16b_aligned:
                            self.assertEqual(compiled.n_spills, 0)
                        expected_bk = (
                            128 if (col_major_weight and K > 64 and N % 16 == 0) else 64
                        )
                        self.assertEqual(
                            (
                                kwargs["BLOCK_SIZE_M"],
                                kwargs["BLOCK_SIZE_N"],
                                kwargs["BLOCK_SIZE_K"],
                            ),
                            (128, 128, expected_bk),
                        )
                        self.assertEqual(kwargs.get("num_warps"), 8)
                        ref = torch_scaled_mm(
                            qa, qb, scale_a, scale_b, torch.bfloat16, bias=bias
                        )
                        rtol = 1e-2 if in_dtype == torch.int8 else 2e-2
                        torch.testing.assert_close(out, ref, rtol=rtol, atol=rtol)

    def test_large_m_accuracy_and_cudagraph(self):
        """Large-M calls match FP32 ref on unaligned shapes and CUDA graphs."""
        dtypes = [torch.int8]
        fp8_dtype = self._supported_fp8_dtype()
        if fp8_dtype is not None:
            dtypes.append(fp8_dtype)

        cases = [
            # Non-16-aligned dimensions routed to triton_scaled_mm by apply_fp8_linear.
            (129, 136, 24, torch.bfloat16, True, False, True),
            (193, 64, 512, torch.float16, False, True, False),
            (333, 256, 192, torch.bfloat16, True, False, True),
        ]
        for in_dtype in dtypes:
            rtol = 1e-2 if in_dtype == torch.int8 else 2e-2
            atol = 1e-2 if in_dtype == torch.int8 else 2e-2
            for M, K, N, out_dtype, col_major, scalar_scale, with_bias in cases:
                with self.subTest(
                    M=M,
                    K=K,
                    N=N,
                    in_dtype=in_dtype,
                    out_dtype=out_dtype,
                    col_major=col_major,
                    scalar_scale=scalar_scale,
                    with_bias=with_bias,
                ):
                    torch.manual_seed(17)
                    qa, qb, scale_a, scale_b = self._make_quantized_pair(
                        M=M,
                        K=K,
                        N=N,
                        in_dtype=in_dtype,
                        col_major_weight=col_major,
                        scalar_scale=scalar_scale,
                    )
                    bias = (
                        0.1 * torch.randn((N,), dtype=out_dtype, device=self._device)
                        if with_bias
                        else None
                    )
                    out = triton_scaled_mm(
                        qa, qb, scale_a, scale_b, out_dtype, bias=bias
                    )
                    ref = torch_scaled_mm(
                        qa, qb, scale_a, scale_b, out_dtype, bias=bias
                    )
                    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)

                    if not scalar_scale:
                        out_row_sb = triton_scaled_mm(
                            qa,
                            qb,
                            scale_a,
                            scale_b.t().contiguous(),
                            out_dtype,
                            bias=bias,
                        )
                        torch.testing.assert_close(
                            out_row_sb, ref, rtol=rtol, atol=atol
                        )

        if torch.cuda.is_available():
            torch.manual_seed(23)
            qa, qb, scale_a, scale_b = self._make_quantized_pair(
                M=256,
                K=128,
                N=256,
                in_dtype=torch.int8,
                col_major_weight=True,
                scalar_scale=False,
            )
            _ = triton_scaled_mm(qa, qb, scale_a, scale_b, torch.bfloat16)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured_out = triton_scaled_mm(
                    qa, qb, scale_a, scale_b, torch.bfloat16
                )
            qa.neg_()
            graph.replay()
            ref = torch_scaled_mm(qa, qb, scale_a, scale_b, torch.bfloat16)
            torch.testing.assert_close(captured_out, ref, rtol=1e-2, atol=1e-2)

    def test_caller_launch_overrides(self):
        """Explicit launch kwargs and use_heuristic=False bypass heuristic."""
        torch.manual_seed(11)
        qa, qb, scale_a, scale_b = self._make_quantized_pair(
            M=256,
            K=128,
            N=128,
            in_dtype=torch.int8,
            col_major_weight=True,
            scalar_scale=False,
        )
        ref = torch_scaled_mm(qa, qb, scale_a, scale_b, torch.float16)

        with self._capture_kernel_launches() as launches:
            out_override = triton_scaled_mm(
                qa,
                qb,
                scale_a,
                scale_b,
                torch.float16,
                use_heuristic=True,
                num_warps=4,
                num_stages=2,
            )
        self.assertEqual(len(launches), 1)
        kwargs, _ = launches[0]
        self.assertEqual(kwargs.get("num_warps"), 4)
        self.assertEqual(kwargs.get("num_stages"), 2)
        torch.testing.assert_close(out_override, ref, rtol=1e-2, atol=1e-2)

        with self._capture_kernel_launches() as launches:
            out_manual = triton_scaled_mm(
                qa,
                qb,
                scale_a,
                scale_b,
                torch.float16,
                block_size_m=64,
                block_size_n=64,
                block_size_k=64,
                use_heuristic=False,
            )
        self.assertEqual(len(launches), 1)
        kwargs, _ = launches[0]
        self.assertEqual(
            (kwargs["BLOCK_SIZE_M"], kwargs["BLOCK_SIZE_N"], kwargs["BLOCK_SIZE_K"]),
            (64, 64, 64),
        )
        self.assertNotIn("num_warps", kwargs)
        self.assertNotIn("num_stages", kwargs)
        torch.testing.assert_close(out_manual, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

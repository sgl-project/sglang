# Adapted from https://github.com/thinking-machines-lab/batch_invariant_ops/blob/main/test_batch_invariance.py
import math
import unittest
import unittest.mock

import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops
from sglang.srt.batch_invariant_ops.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.environ import envs
from sglang.srt.utils.common import calc_diff
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.layer_ut_utils import cuda_kernel_names
from sglang.test.test_utils import CustomTestCase

# Note: MI300 (gfx942) has 64KB shared memory limit but kernel needs 66KB
# MI35x (gfx950/CDNA4) may have different limits - testing on MI35x only
register_cuda_ci(est_time=20, stage="nightly", runner_config="1-gpu-large")
# B200 routes BF16 GEMMs, MXFP8 quantization and the dense MXFP8 and per-tensor
# FP8 GEMMs through FlashInfer's batch-invariant kernels.
register_cuda_ci(est_time=40, stage="nightly", runner_config="4-gpu-b200")
register_amd_ci(est_time=10, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

device_type = getattr(torch.accelerator.current_accelerator(), "type", "cpu")
torch.set_default_device(device_type)

# Just to get the logging out of the way
with set_batch_invariant_mode(True):
    pass


class TestBatchInvariantOps(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = True

    @classmethod
    def tearDownClass(cls):
        batch_invariant_ops._ENABLE_MM_COMPARISON_TEST = False

    def _test_batch_invariance(self, M, K, N, dtype):
        """
        Test that matrix operations produce identical results for:
        - Method 1: Matrix-vector multiplication (batch size 1)
        - Method 2: Matrix-matrix multiplication, then slice (full batch)
        """
        a = torch.linspace(-100, 100, M * K, dtype=dtype).reshape(M, K)

        # Create non-contiguous tensor
        b = torch.linspace(-100, 100, K * N, dtype=dtype).reshape(N, K)
        b = b.transpose(0, 1)

        # Method 1: Matrix-vector multiplication (batch size 1)
        out1 = torch.mm(a[:1], b)

        # Method 2: Matrix-matrix multiplication, then slice (full batch)
        out2_pre = torch.mm(a, b)
        out2 = out2_pre[:1]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_multiple_iterations(self, iters, M, K, N, dtype):
        """Run multiple iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_batch_invariance(M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def _assert_batch_invariant_results(self, difflist, dtype, test_name):
        """
        Assert that in batch-invariant mode:
        1. All diffs must not be NaN
        2. All diffs must be exactly 0
        3. Max, min, and diff of diffs must all be 0
        """
        max_diff = max(difflist)
        min_diff = min(difflist)
        diff_range = max_diff - min_diff

        # Check for NaN values
        self.assertFalse(
            math.isnan(max_diff), f"{test_name}: max_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(min_diff), f"{test_name}: min_diff is NaN for {dtype}"
        )
        self.assertFalse(
            math.isnan(diff_range), f"{test_name}: diff_range is NaN for {dtype}"
        )

        # Check that all diffs are exactly 0
        self.assertEqual(
            max_diff,
            0.0,
            f"{test_name}: max_diff must be 0 in batch-invariant mode, got {max_diff} for {dtype}",
        )
        self.assertEqual(
            min_diff,
            0.0,
            f"{test_name}: min_diff must be 0 in batch-invariant mode, got {min_diff} for {dtype}",
        )
        self.assertEqual(
            diff_range,
            0.0,
            f"{test_name}: diff_range must be 0 in batch-invariant mode, got {diff_range} for {dtype}",
        )

    def test_deepgemm_random_bf16_batch_invariance(self):
        if not batch_invariant_ops.ENABLE_JIT_DEEPGEMM:
            self.skipTest("DeepGEMM is unavailable on this device")

        deep_gemm = batch_invariant_ops.deep_gemm
        get_deterministic = getattr(deep_gemm, "get_deterministic_algorithms", None)
        original_mode = get_deterministic() if get_deterministic else None
        modes = (False, True) if get_deterministic else (None,)
        generator = torch.Generator(device=device_type).manual_seed(42)
        a = torch.randn(257, 4096, dtype=torch.bfloat16, generator=generator)
        b = torch.randn(4096, 4096, dtype=torch.bfloat16, generator=generator).T
        try:
            for mode in modes:
                if mode is not None:
                    deep_gemm.use_deterministic_algorithms(mode)
                with self.subTest(deterministic=mode):
                    ref = batch_invariant_ops._matmul_persistent_deepgemm(
                        a[:1], b, out_dtype=torch.bfloat16
                    )
                    for batch_size in (16, 64, 257):
                        out = batch_invariant_ops._matmul_persistent_deepgemm(
                            a[:batch_size], b, out_dtype=torch.bfloat16
                        )
                        torch.testing.assert_close(out[:1], ref, rtol=0, atol=0)
                    if get_deterministic:
                        self.assertEqual(get_deterministic(), mode)
        finally:
            if original_mode is not None:
                deep_gemm.use_deterministic_algorithms(original_mode)

    def test_flashinfer_mxfp8_batch_invariance(self):
        """On SM100-family parts the deterministic mode quantizes MXFP8
        activations and runs the dense MXFP8 GEMM through FlashInfer's
        batch-invariant kernels: the wrapper gives their bytes, a row's bits do
        not depend on the batch it is in, and the dense linear launches exactly
        those two kernels (the bits alone cannot tell the routes apart on parts
        where the previous kernels are invariant too)."""
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.batch_invariant_quant import (
            flashinfer_bi_quant_supported,
            use_flashinfer_bi_quantizers,
        )

        if not flashinfer_bi_quant_supported(torch.cuda.current_device()):
            self.skipTest("FlashInfer batch-invariant MXFP8 kernels are unavailable")
        from flashinfer import SfLayout, mm_mxfp8, mxfp8_quantize

        generator = torch.Generator(device=device_type).manual_seed(0)
        K, N = 4096, 256
        x = torch.randn(257, K, dtype=torch.bfloat16, generator=generator)
        with set_batch_invariant_mode(True):
            flag = use_flashinfer_bi_quantizers(x.device)
            self.assertTrue(flag)
            for swizzled in (True, False):
                with self.subTest(swizzled=swizzled):
                    q, sf = fp8_utils.flashinfer_mxfp8_quantize(
                        x, swizzled, 32, batch_invariant=flag
                    )
                    q_ref, sf_ref = mxfp8_quantize(
                        x,
                        is_sf_swizzled_layout=swizzled,
                        alignment=32,
                        backend="auto",
                        sf_swizzle_layout=(
                            SfLayout.layout_128x4
                            if swizzled
                            else SfLayout.layout_linear
                        ),
                        batch_invariant=True,
                    )
                    torch.testing.assert_close(
                        q.view(torch.uint8), q_ref.view(torch.uint8), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        sf.view(torch.uint8), sf_ref.view(torch.uint8), rtol=0, atol=0
                    )
            # Row 0 alone against row 0 inside a batch; the scales are read in the
            # linear layout (the swizzled layout places the same bytes).
            q1, sf1 = fp8_utils.flashinfer_mxfp8_quantize(
                x[:1], False, 32, batch_invariant=flag
            )
            for m in (16, 64, 257):
                qm, sfm = fp8_utils.flashinfer_mxfp8_quantize(
                    x[:m], False, 32, batch_invariant=flag
                )
                torch.testing.assert_close(
                    qm[:1].view(torch.uint8), q1.view(torch.uint8), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    sfm.view(torch.uint8).view(m, -1)[0],
                    sf1.view(torch.uint8).view(1, -1)[0],
                    rtol=0,
                    atol=0,
                )
            # The dense linear: the batch-invariant quantizer, then the GEMM.
            weight = torch.randn(N, K, dtype=torch.bfloat16, generator=generator)
            w_q, w_sf = mxfp8_quantize(weight, is_sf_swizzled_layout=True)
            outs = {
                m: fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                    x[:m], w_q, w_sf, backend="cute-dsl"
                )
                for m in (1, 64, 257)
            }
            for m in (64, 257):
                torch.testing.assert_close(outs[m][:1], outs[1], rtol=0, atol=0)
            for m in (1, 64, 257):
                names = cuda_kernel_names(
                    lambda: fp8_utils.flashinfer_mxfp8_blockscaled_linear(
                        x[:m], w_q, w_sf, backend="cute-dsl"
                    )
                )
                bi_kernels = [k for k in names if "batch_invariant" in k]
                self.assertEqual(len(bi_kernels), 2, names)
                self.assertEqual(len(set(bi_kernels)), 2, names)
            x_q, x_sf = mxfp8_quantize(
                x, is_sf_swizzled_layout=True, backend="auto", batch_invariant=True
            )
            expected = mm_mxfp8(
                x_q,
                w_q.t(),
                x_sf,
                w_sf,
                out_dtype=torch.bfloat16,
                backend="auto",
                batch_invariant=True,
            )
            torch.testing.assert_close(outs[257], expected, rtol=0, atol=0)

    def test_flashinfer_mxfp8_fallbacks(self):
        """Under the mode, an input outside FlashInfer's batch-invariant kernels
        raises FlashInfer's error before any launch (SGLang mirrors none of the
        kernels' shape limits), and the env opt-out runs the previous kernels: the
        output is the pinned path's bit for bit and no batch-invariant kernel is
        launched (profiler kernel names)."""
        from sglang.srt.environ import envs
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.batch_invariant_quant import (
            flashinfer_bi_quant_supported,
        )

        if not flashinfer_bi_quant_supported(torch.cuda.current_device()):
            self.skipTest("FlashInfer batch-invariant MXFP8 kernels are unavailable")
        from flashinfer import mxfp8_quantize
        from flashinfer.batch_invariant import BatchInvariantUnsupportedError

        generator = torch.Generator(device=device_type).manual_seed(0)
        lin = fp8_utils.flashinfer_mxfp8_blockscaled_linear
        with self.subTest(case="unsupported rows"):
            # rows beyond the batch-invariant quantizer's row limit
            x = torch.randn(16, 66048, dtype=torch.bfloat16, generator=generator)
            weight = torch.randn(4096, 66048, dtype=torch.bfloat16, generator=generator)
            w_q, w_sf = mxfp8_quantize(weight, is_sf_swizzled_layout=True)
            with set_batch_invariant_mode(True):
                with self.assertRaises(BatchInvariantUnsupportedError):
                    lin(x, w_q, w_sf, backend="cute-dsl")
        with self.subTest(case="opt-out"):
            x = torch.randn(16, 4096, dtype=torch.bfloat16, generator=generator)
            weight = torch.randn(256, 4096, dtype=torch.bfloat16, generator=generator)
            w_q, w_sf = mxfp8_quantize(weight, is_sf_swizzled_layout=True)
            with set_batch_invariant_mode(True):
                with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(
                    False
                ):
                    pinned = lin(x, w_q, w_sf, backend="cute-dsl", pin_tactic=True)
                    out = lin(x, w_q, w_sf, backend="cute-dsl")
                    names = cuda_kernel_names(
                        lambda: lin(x, w_q, w_sf, backend="cute-dsl")
                    )
            torch.testing.assert_close(out, pinned, rtol=0, atol=0)
            bi_kernels = [k for k in names if "batch_invariant" in k]
            self.assertFalse(bi_kernels, bi_kernels)

    def test_flashinfer_fp8_per_tensor_batch_invariance(self):
        """On SM100-family parts the deterministic mode runs the per-tensor FP8
        linear on FlashInfer's batch-invariant GEMM at every row count, a biased
        call at the row count of the bias epilogue included, so a row's bits do
        not depend on the batch it is in. cuBLAS picks its kernel from the row
        count, so the previous call's bits do. The opt-out launches no
        batch-invariant kernel."""
        from sglang.srt.batch_invariant_ops.flashinfer_support import (
            flashinfer_bi_supported,
        )
        from sglang.srt.layers.quantization import fp8_utils

        if not flashinfer_bi_supported(torch.cuda.current_device(), "bmm_fp8"):
            self.skipTest("FlashInfer batch-invariant FP8 GEMM is unavailable")

        generator = torch.Generator(device=device_type).manual_seed(0)
        K, N = 4096, 256
        epilogue_rows = fp8_utils._FP8_BIAS_EPILOGUE_MIN_ROWS
        x = torch.randn(epilogue_rows, K, dtype=torch.bfloat16, generator=generator)
        weight = torch.randn(N, K, dtype=torch.bfloat16, generator=generator)
        bias = torch.randn(N, dtype=torch.bfloat16, generator=generator)
        input_scale = x.abs().max().float() / 448.0
        weight_scale = weight.abs().max().float() / 448.0
        # [K, N] column-major, as the ModelOpt FP8 method stores the weight.
        w_q = (weight.float() / weight_scale).to(torch.float8_e4m3fn).t()

        def linear(m, bias=None):
            return fp8_utils.apply_fp8_linear_bmm_flashinfer(
                input=x[:m],
                weight=w_q,
                weight_scale=weight_scale,
                input_scale=input_scale,
                bias=bias,
            )

        def bi_kernels(fn):
            return {k for k in cuda_kernel_names(fn) if "batch_invariant" in k}

        with set_batch_invariant_mode(True):
            for b in (None, bias):
                ref = linear(1, b)
                for m in (1, 64, 257, epilogue_rows):
                    with self.subTest(m=m, biased=b is not None):
                        torch.testing.assert_close(
                            linear(m, b)[:1], ref, rtol=0, atol=0
                        )
                        self.assertEqual(len(bi_kernels(lambda: linear(m, b))), 1)
            out = linear(257)
            with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
                self.assertFalse(bi_kernels(lambda: linear(257)))
        x_q, _ = fp8_utils.static_quant_fp8(x[:257], input_scale, repeat_scale=False)
        expected = (x_q.float() * input_scale) @ (w_q.float() * weight_scale)
        self.assertLess(calc_diff(out, expected), 1e-5)

    def test_flashinfer_bf16_batch_invariance(self):
        """On SM100-family parts, mm and addmm in batch-invariant mode run
        FlashInfer's batch-invariant BF16 class at every M: a row's bits do
        not depend on the batch it is in, and are the class's bits."""
        if not batch_invariant_ops._flashinfer_mm_bf16_supported(
            torch.cuda.current_device()
        ):
            self.skipTest("FlashInfer batch-invariant BF16 GEMM is unavailable")
        from flashinfer import mm_bf16

        generator = torch.Generator(device=device_type).manual_seed(0)
        # An unsplit weight, and a narrow long-K weight (K >= 32 * N) that
        # FlashInfer runs with a fixed split-K chunking.
        for N, K in ((4096, 4096), (128, 8192)):
            with self.subTest(N=N, K=K):
                a = torch.randn(257, K, dtype=torch.bfloat16, generator=generator)
                weight = torch.randn(N, K, dtype=torch.bfloat16, generator=generator)
                bias = torch.randn(N, dtype=torch.bfloat16, generator=generator)
                b = weight.T
                self.assertTrue(
                    batch_invariant_ops._can_use_flashinfer_mm_bf16(
                        a, b, torch.bfloat16
                    )
                )
                with set_batch_invariant_mode(True):
                    ref_mm = torch.mm(a[:1], b)
                    ref_addmm = torch.addmm(bias, a[:1], b)
                    for batch_size in (16, 64, 257):
                        out_mm = torch.mm(a[:batch_size], b)
                        out_addmm = torch.addmm(bias, a[:batch_size], b)
                        torch.testing.assert_close(out_mm[:1], ref_mm, rtol=0, atol=0)
                        torch.testing.assert_close(
                            out_addmm[:1], ref_addmm, rtol=0, atol=0
                        )
                expected = mm_bf16(a, b, backend="auto", batch_invariant=True)
                torch.testing.assert_close(out_mm, expected, rtol=0, atol=0)
                self.assertLess(calc_diff(out_mm, a.float() @ b.float()), 1e-4)

    def test_flashinfer_bf16_opt_out(self):
        """SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS=0 returns mm to the
        previous DeepGEMM/Triton kernels, read per call."""
        if not batch_invariant_ops._flashinfer_mm_bf16_supported(
            torch.cuda.current_device()
        ):
            self.skipTest("FlashInfer batch-invariant BF16 GEMM is unavailable")
        generator = torch.Generator(device=device_type).manual_seed(0)
        a = torch.randn(64, 4096, dtype=torch.bfloat16, generator=generator)
        b = torch.randn(4096, 4096, dtype=torch.bfloat16, generator=generator).T

        def no_flashinfer(*args, **kwargs):
            raise AssertionError("FlashInfer ran with the opt-out set")

        with envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False):
            self.assertFalse(
                batch_invariant_ops._can_use_flashinfer_mm_bf16(a, b, torch.bfloat16)
            )
            with (
                unittest.mock.patch.object(
                    batch_invariant_ops, "_matmul_persistent_flashinfer", no_flashinfer
                ),
                set_batch_invariant_mode(True),
            ):
                out = torch.mm(a, b)
        self.assertLess(calc_diff(out, a.float() @ b.float()), 1e-4)
        self.assertTrue(
            batch_invariant_ops._can_use_flashinfer_mm_bf16(a, b, torch.bfloat16)
        )

    def _assert_bf16_bits(self, actual, expected):
        self.assertTrue(
            torch.equal(actual.view(torch.uint16), expected.view(torch.uint16))
        )

    @staticmethod
    def _single_rows(x, weight, bias):
        return torch.cat(
            [torch.nn.functional.linear(row, weight, bias) for row in x.split(1)]
        )

    def test_small_k_bf16_strided_fused_bias_batch_invariance(self):
        if not torch.cuda.is_available() or batch_invariant_ops._is_hip:
            self.skipTest("NVIDIA CUDA required")

        generator = torch.Generator(device=device_type).manual_seed(0)
        fi_supported = batch_invariant_ops._flashinfer_mm_bf16_supported(
            torch.cuda.current_device()
        )
        shapes = (
            (48, 1536, 80),  # Mamba-1 130M dt_proj
            (48, 1536, 82),  # non-16B-aligned row stride
            (64, 2048, 96),  # Mamba-1 370M dt_proj
            (256, 8192, 288),  # Falcon-Mamba 7B dt_proj
            (17, 131, 41),  # non-multiple-of-16 K and N
        )
        with set_batch_invariant_mode(True):
            for K, N, stride in shapes:
                with self.subTest(K=K, N=N, stride=stride):
                    ssm = torch.randn(
                        256, stride, dtype=torch.bfloat16, generator=generator
                    )
                    a = ssm[:, :K]
                    weight = torch.randn(
                        N, K, dtype=torch.bfloat16, generator=generator
                    )
                    bias = torch.randn(N, dtype=torch.bfloat16, generator=generator)
                    singles = self._single_rows(a[:8], weight, bias)
                    for m in (1, 8, 16, 17, 64, 256):
                        out = torch.nn.functional.linear(a[:m], weight, bias)
                        if m > 1:
                            rows = min(m, len(singles))
                            self._assert_bf16_bits(out[:rows], singles[:rows])
                        if fi_supported and K % 8 == 0 and N % 8 == 0:
                            fi_ref = batch_invariant_ops._matmul_persistent_flashinfer(
                                a[:m], weight.t(), bias
                            )
                            self._assert_bf16_bits(out, fi_ref)
                        if (
                            batch_invariant_ops.ENABLE_JIT_DEEPGEMM
                            and K % 8 == 0
                            and N % 8 == 0
                            and N >= 16
                            and m in (1, 8)
                        ):
                            dg_ref = batch_invariant_ops._matmul_persistent_deepgemm(
                                a[:m].clone(memory_format=torch.contiguous_format),
                                weight.t(),
                                torch.bfloat16,
                                bias,
                            )
                            self._assert_bf16_bits(out, dg_ref)

            K, N, stride = 48, 1536, 80
            weight = torch.randn(N, K, dtype=torch.bfloat16, generator=generator)
            bias_buf = torch.randn(2 * N, dtype=torch.bfloat16, generator=generator)
            bias_strided = bias_buf[::2]
            edge_buf = torch.zeros(8, stride, dtype=torch.bfloat16)
            edge_buf[1, :K] = -0.0
            edge_buf[2, :K] = -3.5
            edge_buf[3, :K] = torch.tensor(1e-39, dtype=torch.bfloat16)
            edge_buf[4, :K] = torch.tensor(-1e-39, dtype=torch.bfloat16)
            edge_buf[5:8, :K].normal_(generator=generator)
            edge_buf[5, :K:2] *= 1e4
            edge_buf[5, 1:K:2] *= 1e-3
            edge_buf[6, :K] = -edge_buf[5, :K]
            edge_a = edge_buf[:, :K]
            out_edge = torch.nn.functional.linear(edge_a, weight, bias_strided)
            self._assert_bf16_bits(
                out_edge, self._single_rows(edge_a, weight, bias_strided)
            )
            if fi_supported:
                fi_edge = batch_invariant_ops._matmul_persistent_flashinfer(
                    edge_a, weight.t(), bias_strided
                )
                self._assert_bf16_bits(out_edge, fi_edge)
            empty_out = torch.nn.functional.linear(edge_a[:0], weight, bias_strided)
            self.assertEqual(tuple(empty_out.shape), (0, N))
            self.assertEqual(empty_out.dtype, torch.bfloat16)

            # A misaligned input must not introduce a packing or bias kernel.
            for stride in (80, 82):
                a = torch.randn(8, stride, dtype=torch.bfloat16)[:, :K]
                names = _cuda_kernel_names(
                    lambda a=a: torch.nn.functional.linear(a, weight, bias_strided)
                )
                self.assertEqual(len(names), 1, names)
                self.assertIn("_matmul_small_k_bf16_kernel", names[0])

    def test_small_k_bf16_strided_fallbacks_and_deepgemm_stride_guard(self):
        if not torch.cuda.is_available() or batch_invariant_ops._is_hip:
            self.skipTest("NVIDIA CUDA required")

        generator = torch.Generator(device=device_type).manual_seed(7)
        # With FlashInfer disabled, both small and large K must stay invariant.
        with (
            envs.SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS.override(False),
            set_batch_invariant_mode(True),
        ):
            for K, N, stride in (
                (48, 1536, 80),
                (48, 1536, 82),
                (512, 1536, 544),
                (512, 1536, 546),
            ):
                with self.subTest(K=K, N=N, stride=stride):
                    a_s = torch.randn(
                        8, stride, dtype=torch.bfloat16, generator=generator
                    )[:, :K]
                    w_s = torch.randn(N, K, dtype=torch.bfloat16, generator=generator)
                    bias_s = torch.randn(N, dtype=torch.bfloat16, generator=generator)
                    out_m = torch.nn.functional.linear(a_s, w_s, bias_s)
                    self._assert_bf16_bits(out_m, self._single_rows(a_s, w_s, bias_s))
                    if batch_invariant_ops.ENABLE_JIT_DEEPGEMM:
                        dg_ref = batch_invariant_ops._matmul_persistent_deepgemm(
                            a_s.clone(memory_format=torch.contiguous_format),
                            w_s.t(),
                            torch.bfloat16,
                            bias_s,
                        )
                        self._assert_bf16_bits(out_m, dg_ref)

    def test_small_matrices(self):
        """Test batch invariance with small matrix sizes"""
        test_cases = [
            ("Small-1", 8, 64, 128),
            ("Small-2", 16, 128, 256),
            ("Small-3", 4, 32, 64),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_medium_matrices(self):
        """Test batch invariance with medium matrix sizes"""
        test_cases = [
            ("Medium-1", 32, 128, 1024),
            ("Medium-2", 64, 512, 2048),
            ("Medium-3", 24, 192, 768),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_large_matrices(self):
        """Test batch invariance with large matrix sizes"""
        test_cases = [
            ("Large-1", 128, 1024, 4096),
            ("Large-2", 256, 2048, 8192),
            ("Large-3", 96, 768, 3072),
        ]

        for name, M, K, N in test_cases:
            with self.subTest(name=name, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_multiple_iterations(
                                iters=5, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def _test_bmm_batch_invariance(self, B, M, K, N, dtype):
        """
        Test that BMM operations produce identical results for:
        - Method 1: BMM with subset of batches
        - Method 2: BMM with all batches, then slice
        """
        a = torch.linspace(-100, 100, B * M * K, dtype=dtype).reshape(B, M, K)
        b = torch.linspace(-100, 100, B * K * N, dtype=dtype).reshape(B, K, N)

        # Method 1: BMM with subset (first 2 batches)
        subset_size = min(2, B)
        out1 = torch.bmm(a[:subset_size], b[:subset_size])

        # Method 2: BMM with all batches, then slice
        out2_pre = torch.bmm(a, b)
        out2 = out2_pre[:subset_size]

        # Check if results are identical
        diff = (out1 - out2).abs().max()
        return diff.item()

    def _run_bmm_multiple_iterations(self, iters, B, M, K, N, dtype):
        """Run multiple BMM iterations and collect diff statistics"""
        difflist = []
        for _ in range(iters):
            diff = self._test_bmm_batch_invariance(B, M, K, N, dtype)
            difflist.append(diff)
        return difflist

    def test_bmm_small_matrices(self):
        """Test BMM batch invariance with small matrix sizes"""
        test_cases = [
            ("BMM-Small-1", 4, 8, 64, 128),
            ("BMM-Small-2", 8, 16, 128, 256),
            ("BMM-Small-3", 6, 4, 32, 64),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_medium_matrices(self):
        """Test BMM batch invariance with medium matrix sizes"""
        test_cases = [
            ("BMM-Medium-1", 8, 32, 128, 1024),
            ("BMM-Medium-2", 16, 64, 512, 2048),
            ("BMM-Medium-3", 12, 24, 192, 768),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)

    def test_bmm_large_matrices(self):
        """Test BMM batch invariance with large matrix sizes"""
        test_cases = [
            ("BMM-Large-1", 16, 128, 1024, 4096),
            ("BMM-Large-2", 32, 256, 2048, 8192),
            ("BMM-Large-3", 24, 96, 768, 3072),
        ]

        for name, B, M, K, N in test_cases:
            with self.subTest(name=name, B=B, M=M, K=K, N=N):
                for dtype in [torch.float32, torch.bfloat16]:
                    with self.subTest(dtype=dtype):
                        # Run with batch-invariant mode
                        with set_batch_invariant_mode(True):
                            difflist = self._run_bmm_multiple_iterations(
                                iters=5, B=B, M=M, K=K, N=N, dtype=dtype
                            )
                            self._assert_batch_invariant_results(difflist, dtype, name)


class TestMeanDim(CustomTestCase):
    def test_mean_over_a_middle_dim_of_a_large_tensor(self):
        # 33.5M outputs: one program per output exceeds HIP's 2**32-thread launch
        # limit (hyper-connection contraction at an 8k-token prefill).
        x = torch.randn(8192, 4, 4096, dtype=torch.bfloat16)
        out = batch_invariant_ops.mean_dim(x, dim=-2)
        ref = x.float().mean(dim=-2)
        torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)

    def test_rows_do_not_depend_on_the_batch(self):
        x = torch.randn(8192, 4, 4096, dtype=torch.bfloat16)
        full = batch_invariant_ops.mean_dim(x, dim=-2)
        for m in (1, 7, 300, 4096):
            self.assertTrue(
                torch.equal(batch_invariant_ops.mean_dim(x[:m], dim=-2), full[:m])
            )


if __name__ == "__main__":
    unittest.main()

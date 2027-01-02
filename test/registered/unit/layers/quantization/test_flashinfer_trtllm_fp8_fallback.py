"""Unit test for the FlashInfer TRTLLM block-FP8 GEMM fallback decision.

Regression guard for two coupled behaviors in
``flashinfer_gemm_w8a8_block_fp8_linear_with_fallback``:

* DeepSeek-R1 perf regression (commit 5da265de): with
  ``--fp8-gemm-backend flashinfer_trtllm`` the dense block-FP8 weight scales are
  plain float32 (they are NOT requantized to UE8M0 -- that only happens on the
  DeepGEMM dispatch path). The TRTLLM groupwise GEMM consumes float32 scales, so
  a bf16 layer must use the TRTLLM kernel, not fall back to triton. Gating the
  fallback on a ``format_ue8m0`` weight-scale attribute wrongly forced every such
  layer onto the slow triton path.
* MiniMax-M2.5 accuracy fix (PR #22300): the TRTLLM GEMM is only numerically
  correct for bf16 output, so fp16 output must fall back to triton.

So the fallback must key on output dtype and K (>= 256), independent of any
``format_ue8m0`` scale attribute. Shapes TRT-LLM cannot run (K % 256 != 0 with
K >= 256) or runs slowly (m * n > 2^20) go to the CUTLASS groupwise kernel
instead. These tests pin that exactly, mocking the backend selector and the two
GEMM implementations so they run on CPU CI.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

import unittest
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.quantization.fp8_utils as fp8_utils
from sglang.test.test_utils import CustomTestCase

BLOCK_SIZE = [128, 128]
M = 16
N = 512


class TestTrtllmPrefersCutlass(CustomTestCase):
    def test_prefers_cutlass(self):
        """TRT-LLM -> CUTLASS switch: K % 256 != 0 or m * n > 2^20, K >= 256."""
        prefers = fp8_utils._trtllm_block_fp8_prefers_cutlass
        self.assertFalse(prefers(M, N, 128))  # K < 256: Triton fallback
        self.assertFalse(prefers(4096, 12800, 128))
        self.assertTrue(prefers(1, 5120, 3200))  # TRT-LLM has no tactic
        self.assertFalse(prefers(1024, 1024, 1024))  # m * n == 2^20
        self.assertTrue(prefers(1025, 1024, 1024))
        self.assertFalse(prefers(1, 2048, 4096))  # decode stays on TRT-LLM
        self.assertFalse(prefers(128, 5120, 2048))  # m * n < 2^20
        self.assertTrue(prefers(4096, 12800, 5120))


class TestFlashinferPrequantizedInput(CustomTestCase):
    """A pre-quantized ``(fp8 q, (m, k // 128) scales)`` input goes to the GEMM
    as is, in the scale layout each FlashInfer backend reads, and never through
    the quantizer again."""

    def _invoke(self, backend, k, input_scale):
        q = torch.zeros((M, k), dtype=torch.float8_e4m3fn)
        weight = torch.zeros((N, k), dtype=torch.float32)
        weight_scale = torch.zeros((N // 128, k // 128), dtype=torch.float32)

        triton_spy = MagicMock(return_value=torch.zeros((M, N), dtype=torch.bfloat16))
        gemm_spy = MagicMock(return_value=torch.zeros((M, N), dtype=torch.bfloat16))
        quant_spy = MagicMock()
        row_padded_quant_spy = MagicMock()

        with (
            patch.object(
                fp8_utils,
                "_get_flashinfer_groupwise_backend",
                return_value=backend,
                create=True,
            ),
            patch.object(fp8_utils, "gemm_fp8_nt_groupwise", gemm_spy, create=True),
            patch.object(fp8_utils, "triton_w8a8_block_fp8_linear", triton_spy),
            patch.object(fp8_utils, "sglang_per_token_group_quant_fp8", quant_spy),
            patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8_row_padded",
                row_padded_quant_spy,
            ),
        ):
            out = fp8_utils.flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(
                q, weight, BLOCK_SIZE, weight_scale, input_scale=input_scale
            )
        quant_spy.assert_not_called()
        row_padded_quant_spy.assert_not_called()
        self.assertEqual(out.dtype, torch.bfloat16)
        return q, triton_spy, gemm_spy

    @staticmethod
    def _scales(k, *, column_major):
        scales = torch.arange(M * (k // 128), dtype=torch.float32).view(M, k // 128)
        return scales.t().contiguous().t() if column_major else scales

    def test_cutlass_takes_mn_major_scales(self):
        for column_major in (False, True):
            with self.subTest(column_major=column_major):
                scales = self._scales(512, column_major=column_major)
                q, triton_spy, gemm_spy = self._invoke("cutlass", 512, scales)
                triton_spy.assert_not_called()
                (a, _, x_scale, _), kwargs = gemm_spy.call_args
                self.assertEqual(a.data_ptr(), q.data_ptr())
                self.assertTrue(x_scale.is_contiguous())
                self.assertTrue(torch.equal(x_scale, scales.t()))
                self.assertEqual(kwargs["out_dtype"], torch.bfloat16)
                self.assertEqual(kwargs["backend"], "cutlass")

    def test_trtllm_hands_k_not_multiple_of_256_to_cutlass(self):
        scales = self._scales(384, column_major=False)
        q, triton_spy, gemm_spy = self._invoke("trtllm", 384, scales)
        triton_spy.assert_not_called()
        (a, _, x_scale, _), kwargs = gemm_spy.call_args
        self.assertEqual(a.data_ptr(), q.data_ptr())
        self.assertTrue(torch.equal(x_scale, scales.t()))
        self.assertEqual(kwargs["backend"], "cutlass")

    def test_trtllm_takes_column_major_scales(self):
        for column_major in (False, True):
            with self.subTest(column_major=column_major):
                scales = self._scales(512, column_major=column_major)
                q, triton_spy, gemm_spy = self._invoke("trtllm", 512, scales)
                triton_spy.assert_not_called()
                (a, _, x_scale, _), kwargs = gemm_spy.call_args
                self.assertEqual(a.data_ptr(), q.data_ptr())
                self.assertEqual(x_scale.stride(), (1, M))
                self.assertTrue(torch.equal(x_scale, scales))
                self.assertEqual(kwargs["out_dtype"], torch.bfloat16)
                self.assertEqual(kwargs["backend"], "trtllm")

    def test_trtllm_small_k_falls_back_with_row_major_scales(self):
        scales = self._scales(128, column_major=True)
        q, triton_spy, gemm_spy = self._invoke("trtllm", 128, scales)
        gemm_spy.assert_not_called()
        (a, _, _, _, x_scale, _), _ = triton_spy.call_args
        self.assertEqual(a.data_ptr(), q.data_ptr())
        self.assertTrue(x_scale.is_contiguous())
        self.assertTrue(torch.equal(x_scale, scales))

    def test_rejects_scales_of_the_wrong_shape(self):
        with self.assertRaises(AssertionError):
            self._invoke("cutlass", 512, torch.zeros((M, 3), dtype=torch.float32))


class TestFlashinferGroupwiseFallback(CustomTestCase):
    """FlashInfer groupwise FP8 kernels hardcode (1, 128, 128) scale
    granularity and 128-aligned N/K. Shapes, block sizes, or dtypes outside
    the active backend's contract must fall back to Triton."""

    def _run_case(
        self,
        *,
        backend: str,
        m: int,
        n: int,
        k: int,
        block_size: list[int],
        dtype: torch.dtype = torch.bfloat16,
        prequantized: bool = False,
        column_major_input_scale: bool = False,
    ):
        bn, bk = block_size
        out_dtype = torch.bfloat16 if prequantized else dtype
        if prequantized:
            x = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
            scales = torch.arange(m * (k // bk), dtype=torch.float32).view(m, k // bk)
            input_scale = (
                scales.t().contiguous().t() if column_major_input_scale else scales
            )
        else:
            x = torch.zeros((m, k), dtype=dtype)
            input_scale = None
        weight = torch.zeros((n, k), dtype=torch.float8_e4m3fn)
        weight_scale = torch.ones(
            ((n + bn - 1) // bn, (k + bk - 1) // bk), dtype=torch.float32
        )

        triton_spy = MagicMock(return_value=torch.zeros((m, n), dtype=out_dtype))
        gemm_spy = MagicMock(return_value=torch.zeros((m, n), dtype=out_dtype))

        def fake_row_padded_quant(inp, group_size, row_alignment=4):
            rows = inp.shape[0]
            q = torch.zeros((rows, inp.shape[1]), dtype=torch.float8_e4m3fn)
            s = torch.ones((rows, inp.shape[1] // group_size), dtype=torch.float32)
            return q, s

        def fake_quant(inp, group_size, column_major_scales=False):
            rows = inp.shape[0]
            q = torch.zeros((rows, inp.shape[1]), dtype=torch.float8_e4m3fn)
            s = torch.ones((rows, inp.shape[1] // group_size), dtype=torch.float32)
            return q, s.t().contiguous().t() if column_major_scales else s

        with (
            patch.object(
                fp8_utils,
                "_get_flashinfer_groupwise_backend",
                return_value=backend,
                create=True,
            ),
            patch.object(fp8_utils, "gemm_fp8_nt_groupwise", gemm_spy, create=True),
            patch.object(fp8_utils, "triton_w8a8_block_fp8_linear", triton_spy),
            patch.object(
                fp8_utils, "sglang_per_token_group_quant_fp8", side_effect=fake_quant
            ),
            patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8_row_padded",
                side_effect=fake_row_padded_quant,
            ),
        ):
            out = fp8_utils.flashinfer_gemm_w8a8_block_fp8_linear_with_fallback(
                x, weight, block_size, weight_scale, input_scale=input_scale
            )
        return out, triton_spy, gemm_spy, input_scale

    def test_unaligned_n_falls_back_to_triton(self):
        # DeepSeek-V3/R1 kv_a_proj_with_mqa uses N=576 (576 % 128 == 64).
        for backend in ("cutlass", "trtllm"):
            for prequantized in (False, True):
                with self.subTest(backend=backend, prequantized=prequantized):
                    out, triton_spy, gemm_spy, input_scale = self._run_case(
                        backend=backend,
                        m=M,
                        n=576,
                        k=512,
                        block_size=[128, 128],
                        prequantized=prequantized,
                        column_major_input_scale=prequantized,
                    )
                    self.assertEqual(out.shape, (M, 576))
                    gemm_spy.assert_not_called()
                    triton_spy.assert_called_once()
                    if prequantized:
                        passed_scale = triton_spy.call_args.args[4]
                        self.assertTrue(passed_scale.is_contiguous())
                        self.assertTrue(torch.equal(passed_scale, input_scale))

    def test_non_128_block_size_falls_back_to_triton(self):
        for backend in ("cutlass", "trtllm"):
            for n, k, block_size in (
                (256, 512, [64, 128]),
                (256, 192, [64, 64]),
            ):
                with self.subTest(backend=backend, k=k, block_size=block_size):
                    out, triton_spy, gemm_spy, _ = self._run_case(
                        backend=backend,
                        m=M,
                        n=n,
                        k=k,
                        block_size=block_size,
                    )
                    self.assertEqual(out.shape, (M, n))
                    gemm_spy.assert_not_called()
                    triton_spy.assert_called_once()

    def test_output_dtype_routing_per_backend(self):
        # CUTLASS accepts bf16 and fp16, but fp32 must fall back to Triton.
        out, triton_spy, gemm_spy, _ = self._run_case(
            backend="cutlass",
            m=M,
            n=N,
            k=512,
            block_size=[128, 128],
            dtype=torch.float32,
        )
        self.assertEqual(out.dtype, torch.float32)
        gemm_spy.assert_not_called()
        triton_spy.assert_called_once()

        out, triton_spy, gemm_spy, _ = self._run_case(
            backend="cutlass",
            m=M,
            n=N,
            k=512,
            block_size=[128, 128],
            dtype=torch.float16,
        )
        self.assertEqual(out.dtype, torch.float16)
        triton_spy.assert_not_called()
        gemm_spy.assert_called_once()
        self.assertEqual(gemm_spy.call_args.kwargs["backend"], "cutlass")
        self.assertEqual(gemm_spy.call_args.kwargs["out_dtype"], torch.float16)

        # TRT-LLM remains bf16-only (fp16 falls back to Triton).
        out, triton_spy, gemm_spy, _ = self._run_case(
            backend="trtllm",
            m=M,
            n=N,
            k=512,
            block_size=[128, 128],
            dtype=torch.float16,
        )
        self.assertEqual(out.dtype, torch.float16)
        gemm_spy.assert_not_called()
        triton_spy.assert_called_once()

    def test_empty_batch_returns_empty_without_launching_gemm(self):
        for backend in ("cutlass", "trtllm"):
            with self.subTest(backend=backend):
                out, triton_spy, gemm_spy, _ = self._run_case(
                    backend=backend,
                    m=0,
                    n=N,
                    k=512,
                    block_size=[128, 128],
                )
                self.assertEqual(out.shape, (0, N))
                self.assertEqual(out.dtype, torch.bfloat16)
                gemm_spy.assert_not_called()
                triton_spy.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=3)

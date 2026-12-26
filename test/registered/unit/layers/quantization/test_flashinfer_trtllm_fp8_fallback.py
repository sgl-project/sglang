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


if __name__ == "__main__":
    unittest.main(verbosity=3)

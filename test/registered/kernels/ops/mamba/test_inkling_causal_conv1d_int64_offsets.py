"""Inkling's and Inkling-2's short convolutions must form token row offsets in 64 bits.

``causal_conv1d_kernel`` narrowed ``x_stride_t`` / ``y_stride_t`` to ``int``, so ``row * sxt``
and ``t * syt`` were formed in 32 bits. The Triton kernel that serves the other cases
(non-CUDA backends, inputs that are not bf16) formed ``t_off * stride`` in 32 bits too.
Once ``(T - 1) * stride + D - 1 >= 2**31``, the window loads and the output store wrap
to an address 4 GiB below the tensor. For Inkling's 6144-wide stream that is T >= 349,526
(T >= 349,527 for the Triton kernel, which adds the channel offset to the pointer separately).
Inkling-2's Triton prefill kernel (``short_convolution``, 2048 rows or more) formed
``rows * SX`` and ``rows * D`` in 32 bits in the same way.

  1. SOURCE SCAN (CPU, always runs): the CUDA kernel keeps the row strides 64-bit.
  2. FUNCTIONAL (CUDA, ~8.1 GiB each): T = 349,527, so the last row starts past element
     2**31. The tail rows match an fp32 reference. One case per kernel: Inkling's CUDA
     kernel, Inkling's Triton kernel (non-CUDA dispatch forced, as on ROCm) and
     Inkling-2's prefill kernel.
"""

import re
import unittest
from pathlib import Path
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_SRC = (
    Path(__file__).resolve().parents[5]
    / "python/sglang/kernels/jit/csrc/inkling/causal_conv1d.cuh"
)


class TestInklingCausalConv1dInt64Offsets(unittest.TestCase):
    def test_row_strides_are_not_narrowed(self):
        src = _SRC.read_text()
        self.assertIsNone(re.search(r"\bint\s+s[xy]t\s*=", src))
        self.assertIn("const int64_t sxt = p.x_stride_t;", src)
        self.assertIn("const int64_t syt = p.y_stride_t;", src)

    def _check_rows_past_int32_elements(self, causal_conv1d):
        torch.cuda.empty_cache()  # cached blocks of earlier tests are not counted as free
        free, _ = torch.cuda.mem_get_info()
        if free < 9 * (1 << 30):
            self.skipTest("needs ~9 GiB free")
        D, W, tail = 6144, 4, 4
        T = (1 << 31) // D + 2  # the last row starts past element 2**31
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(0)
        x = torch.full((T, D), 0.5, dtype=torch.bfloat16, device=dev)
        x[-(tail + W) :] = torch.randn(tail + W, D, generator=g, device=dev).bfloat16()
        w = torch.randn(D, W, generator=g, device=dev).bfloat16()
        y = causal_conv1d(
            x,
            w,
            torch.zeros(1, W - 1, D, dtype=torch.bfloat16, device=dev),
            torch.zeros(1, 1, 1, dtype=torch.bool, device=dev),
            torch.zeros(1, dtype=torch.int64, device=dev),
            torch.tensor([0, T], dtype=torch.int64, device=dev),
            torch.zeros(T, dtype=torch.int32, device=dev),
            activation=None,
            use_residual=False,
        )
        xs = x[-(tail + W - 1) :].float()
        ref = torch.stack([(xs[i : i + W] * w.float().t()).sum(0) for i in range(tail)])
        torch.testing.assert_close(y[-tail:].float(), ref, atol=0.1, rtol=0.02)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_rows_past_int32_elements(self):
        from sglang.kernels.ops.mamba.inkling_sconv import causal_conv1d

        self._check_rows_past_int32_elements(causal_conv1d)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_rows_past_int32_elements(self):
        from sglang.kernels.ops.mamba import inkling_sconv, inkling_sconv_triton

        # The dispatcher runs the Triton kernel whenever is_cuda() is false; the CUDA op
        # raises so that the test fails if the dispatch ever picks it instead.
        with (
            mock.patch.object(inkling_sconv_triton, "is_cuda", return_value=False),
            mock.patch.object(
                inkling_sconv,
                "causal_conv1d",
                side_effect=AssertionError("CUDA op ran"),
            ),
        ):
            self._check_rows_past_int32_elements(inkling_sconv_triton.causal_conv1d)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_inkling2_prefill_rows_past_int32_elements(self):
        from sglang.kernels.ops.mamba import inkling2_sconv

        torch.cuda.empty_cache()  # cached blocks of earlier tests are not counted as free
        free, _ = torch.cuda.mem_get_info()
        if free < 9 * (1 << 30):
            self.skipTest("needs ~9 GiB free")
        D, W, tail = 6144, 4, 4
        T = (1 << 31) // D + 2  # the last row starts past element 2**31
        dev = "cuda"
        g = torch.Generator(device=dev).manual_seed(0)
        x = torch.full((T, D), 0.5, dtype=torch.bfloat16, device=dev)
        x[-(tail + W) :] = torch.randn(tail + W, D, generator=g, device=dev).bfloat16()
        w = torch.randn(D, W, generator=g, device=dev).bfloat16()
        metadata = {
            "safe_idx": torch.zeros(1, dtype=torch.int64, device=dev),
            "cache_mask": torch.zeros(1, 1, 1, dtype=torch.bool, device=dev),
            "cu": torch.tensor([0, T], dtype=torch.int64, device=dev),
            "si": torch.zeros(T, dtype=torch.int32, device=dev),
        }
        # Batches of 2048 rows or more take the Triton prefill kernel; the CUDA path
        # raises so that the test fails if that ever changes.
        with mock.patch.object(
            inkling2_sconv, "_cuda_sconv", side_effect=AssertionError("CUDA path ran")
        ):
            y = inkling2_sconv.short_convolution(
                x,
                w,
                torch.zeros(1, W - 1, D, dtype=torch.bfloat16, device=dev),
                metadata,
                use_residual=False,
            )
        xs = x[-(tail + W - 1) :].float()
        ref = torch.stack([(xs[i : i + W] * w.float().t()).sum(0) for i in range(tail)])
        # short_convolution scales its output by (W + use_residual) ** -0.5.
        torch.testing.assert_close(
            y[-tail:].float(), ref * W**-0.5, atol=0.1, rtol=0.02
        )


if __name__ == "__main__":
    unittest.main()

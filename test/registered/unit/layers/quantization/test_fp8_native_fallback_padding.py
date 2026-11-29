"""Regression test for #53652: ROCm native FP8 fallbacks with token padding.

On ROCm without cutlass FP8, ``apply_fp8_linear`` calls ``scaled_fp8_quant``
with ``num_token_padding=17``, so ``output`` (and a per-token ``scale``) have
``max(17, M)`` rows while ``input`` has M rows. With ``SGLANG_USE_AITER=0`` the
native fallbacks copied the M-row results straight into those buffers: M == 1
broadcast silently, 1 < M < 17 raised a shape error (decode CUDA graph capture
at bs > 1, and eager decode with concurrent requests).

The CPU test drives the fallbacks directly with padded buffers allocated the
same way ``scaled_fp8_quant`` does. The AMD test runs ``scaled_fp8_quant``
end-to-end on the GPU.
"""

import unittest

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    _native_dynamic_per_tensor_quant_fp8,
    _native_dynamic_per_token_quant_fp8,
    _native_static_quant_fp8,
    fp8_dtype,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")

PADDING = 17  # apply_fp8_linear's output_padding when pad_output is set
HIDDEN = 64
TOKEN_COUNTS = range(1, 21)  # below, at and above the padding


def _quant(input_2d, mode, num_token_padding):
    """Allocate like scaled_fp8_quant's HIP branch and call the native fallback."""
    rows = input_2d.shape[0]
    if num_token_padding:
        rows = max(num_token_padding, rows)
    output = torch.empty((rows, input_2d.shape[1]), dtype=fp8_dtype)
    if mode == "per_token":
        scale = torch.empty((rows, 1), dtype=torch.float32)
        _native_dynamic_per_token_quant_fp8(output, input_2d, scale)
    elif mode == "per_tensor":
        scale = torch.empty(1, dtype=torch.float32)
        _native_dynamic_per_tensor_quant_fp8(output, input_2d, scale)
    else:
        scale = torch.tensor([0.05], dtype=torch.float32)
        _native_static_quant_fp8(output, input_2d, scale)
    return output, scale


class TestNativeFp8FallbackPadding(CustomTestCase):
    def _check(self, mode):
        torch.manual_seed(0)
        for m in TOKEN_COUNTS:
            with self.subTest(mode=mode, m=m):
                x = torch.randn(m, HIDDEN, dtype=torch.float32) * 3
                q, s = _quant(x, mode, PADDING)
                q_ref, s_ref = _quant(x, mode, None)

                self.assertEqual(q.shape[0], max(PADDING, m))
                self.assertTrue(torch.equal(q[:m].float(), q_ref.float()))
                # Padded tail is deterministic (zeros), not torch.empty garbage.
                self.assertTrue(torch.all(q[m:].float() == 0))
                if mode == "per_token":
                    self.assertTrue(torch.equal(s[:m], s_ref))
                    self.assertTrue(torch.all(s[m:] == 0))
                else:
                    self.assertTrue(torch.equal(s, s_ref))

    def test_dynamic_per_token_padded(self):
        self._check("per_token")

    def test_dynamic_per_tensor_padded(self):
        self._check("per_tensor")

    def test_static_padded(self):
        self._check("static")


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestScaledFp8QuantPaddingHip(CustomTestCase):
    def test_scaled_fp8_quant_per_token_padding(self):
        from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

        torch.manual_seed(0)
        for m in TOKEN_COUNTS:
            with self.subTest(m=m):
                x = torch.randn(m, HIDDEN, dtype=torch.bfloat16, device="cuda")
                q, s = scaled_fp8_quant(
                    x, num_token_padding=PADDING, use_per_token_if_dynamic=True
                )
                q_ref, s_ref = scaled_fp8_quant(x, use_per_token_if_dynamic=True)
                self.assertEqual(q.shape[0], max(PADDING, m))
                self.assertEqual(s.shape[0], max(PADDING, m))
                torch.testing.assert_close(q[:m].float(), q_ref.float())
                torch.testing.assert_close(s[:m], s_ref)


if __name__ == "__main__":
    unittest.main()

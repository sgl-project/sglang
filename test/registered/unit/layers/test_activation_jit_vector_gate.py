"""Act-and-mul gates: JIT vector width and sgl_kernel 16-byte alignment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.arch._cuda import CudaArch
from sglang.srt.layers import activation
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    # Pre-fill the cached device properties so no GPU is queried.
    arch.__dict__["props"] = SimpleNamespace(major=major, minor=minor)
    return arch


class TestJitActVectorGate(CustomTestCase):
    def _supported(self, capability, hidden_size, dtype):
        out = torch.empty(2, hidden_size, dtype=dtype)
        with (
            patch.object(
                activation, "current_arch", return_value=_cuda_arch(*capability)
            ),
            patch.object(activation, "_jit_act_max_vec_bytes", None),
        ):
            return activation._jit_act_supported(out)

    def test_hidden_size_must_fill_whole_vectors_of_the_arch(self):
        """The JIT kernel loads 16-byte vectors before Blackwell and 32-byte
        vectors from SM100 on; a hidden size that is not a whole number of
        vectors must go to the sgl_kernel implementation."""
        # 1368 is DeepSeek-V2-Lite's dense intermediate size at TP8.
        cases = [
            ((8, 0), 1368, torch.bfloat16, True),
            ((9, 0), 1368, torch.bfloat16, True),
            ((9, 0), 1364, torch.bfloat16, False),
            ((9, 0), 1364, torch.float32, True),
            ((10, 0), 1368, torch.bfloat16, False),
            ((10, 3), 1368, torch.bfloat16, False),
            ((12, 0), 1368, torch.bfloat16, False),
            ((10, 0), 1376, torch.bfloat16, True),
            ((10, 0), 1364, torch.float32, False),
            ((12, 1), 1368, torch.float32, True),
        ]
        for capability, hidden_size, dtype, expected in cases:
            with self.subTest(capability=capability, hidden=hidden_size, dtype=dtype):
                self.assertEqual(
                    self._supported(capability, hidden_size, dtype), expected
                )


class TestSglKernelActAlignmentGate(CustomTestCase):
    def test_input_and_output_rows_must_be_multiples_of_16_bytes(self):
        """sgl_kernel silu/gelu_*_and_mul need every input and output row to be
        a multiple of 16 bytes. An aligned input row is not enough when the
        output row is not (bf16/fp16 d=1364, fp32 d=2050)."""
        cases = [
            (torch.bfloat16, 2050, False),
            (torch.float16, 2050, False),
            (torch.float16, 2, False),
            (torch.float32, 2049, False),
            (torch.float32, 1, False),
            (torch.bfloat16, 1364, False),
            (torch.float16, 1364, False),
            (torch.float32, 2050, False),
            (torch.bfloat16, 1368, True),
            (torch.bfloat16, 8, True),
            (torch.float32, 4, True),
            (torch.float32, 2048, True),
        ]
        for dtype, hidden, expected in cases:
            with self.subTest(dtype=dtype, hidden=hidden):
                x = torch.randn(2, 2 * hidden, dtype=dtype)
                out = torch.empty(2, hidden, dtype=dtype)
                self.assertEqual(activation._sgl_kernel_act_supported(x, out), expected)

    def test_aligned_input_row_with_unaligned_output_row_is_rejected(self):
        """bf16/fp16 d=1364 and fp32 d=2050 keep the input row 16-byte aligned
        while the output row is not; sgl_kernel then faults on later rows."""
        cases = [
            (torch.bfloat16, 1364),
            (torch.float16, 1364),
            (torch.float32, 2050),
        ]
        for dtype, hidden in cases:
            with self.subTest(dtype=dtype, hidden=hidden):
                x = torch.randn(4, 2 * hidden, dtype=dtype)
                out = torch.empty(4, hidden, dtype=dtype)
                self.assertEqual(
                    x.shape[-1] * x.element_size() % 16,
                    0,
                )
                self.assertNotEqual(
                    out.shape[-1] * out.element_size() % 16,
                    0,
                )
                self.assertFalse(activation._sgl_kernel_act_supported(x, out))

    def test_unaligned_offset_view_is_not_kernel_ready(self):
        """A contiguous slice can still start at a non-16-byte address, which
        sgl_kernel CUDA rejects even when the row width is aligned."""
        dtype = torch.bfloat16
        hidden = 256
        storage = torch.randn(2 * hidden + 1, dtype=dtype)
        x = storage[1:].view(1, 2 * hidden)
        out = torch.empty(1, hidden, dtype=dtype)
        self.assertTrue(x.is_contiguous())
        self.assertNotEqual(x.data_ptr() % 16, 0)
        self.assertFalse(activation._act_and_mul_kernel_ready(x, out))
        self.assertFalse(activation._sgl_kernel_act_supported(x, out))

    def test_noncontiguous_input_is_not_kernel_ready(self):
        hidden = 256
        x = torch.randn(2 * hidden, 4, dtype=torch.bfloat16).transpose(0, 1)
        out = torch.empty(4, hidden, dtype=torch.bfloat16)
        self.assertFalse(x.is_contiguous())
        self.assertFalse(activation._act_and_mul_kernel_ready(x, out))
        self.assertFalse(activation._sgl_kernel_act_supported(x, out))


if __name__ == "__main__":
    unittest.main()

"""CUDA SiluAndMul/GeluAndMul match native when fused kernels reject the tensor."""

import unittest

import torch

from sglang.srt.layers.activation import GeluAndMul, SiluAndMul, silu_and_mul
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

_OPS = (
    ("silu", lambda: SiluAndMul()),
    ("gelu_none", lambda: GeluAndMul(approximate="none")),
    ("gelu_tanh", lambda: GeluAndMul(approximate="tanh")),
)
_UNALIGNED_CASES = (
    (torch.bfloat16, 2050),
    (torch.float16, 2050),
    (torch.float16, 2),
    (torch.float32, 2049),
    (torch.float32, 1),
    # Input row is a multiple of 16 bytes, but the output row is not, so
    # sgl_kernel vector stores fault on row 1+ with a misaligned address.
    (torch.bfloat16, 1364),
    (torch.float16, 1364),
    (torch.float32, 2050),
)
_ALIGNED_CASES = (
    (torch.bfloat16, 512),
    (torch.float16, 1024),
    (torch.float32, 256),
    (torch.bfloat16, 1368),
)


def _tolerances(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 1e-5
    if dtype == torch.bfloat16:
        return 1e-2, 1e-2
    return 1e-3, 1e-3


class TestActivationUnalignedFallback(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def _assert_cuda_matches_native(self, op, x, *, exact: bool):
        with torch.inference_mode():
            expected = op.forward_native(x)
            actual = op.forward_cuda(x)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        if exact:
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        else:
            atol, rtol = _tolerances(x.dtype)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_unaligned_hidden_matches_native(self):
        """Hidden sizes whose input or output row is not a multiple of 16 bytes
        previously crashed in sgl_kernel (ValueError or misaligned address)."""
        torch.manual_seed(0)
        for op_name, op_factory in _OPS:
            op = op_factory()
            for dtype, hidden in _UNALIGNED_CASES:
                with self.subTest(op=op_name, dtype=dtype, hidden=hidden):
                    x = torch.randn(4, 2 * hidden, device="cuda", dtype=dtype)
                    self._assert_cuda_matches_native(op, x, exact=True)

    def test_aligned_input_row_unaligned_output_row_matches_native(self):
        """bf16/fp16 d=1364 and fp32 d=2050 have 16-byte-aligned input rows but
        output rows that are not; routing those shapes to sgl_kernel faults."""
        torch.manual_seed(5)
        cases = (
            (torch.bfloat16, 1364),
            (torch.float16, 1364),
            (torch.float32, 2050),
        )
        for op_name, op_factory in _OPS:
            op = op_factory()
            for dtype, hidden in cases:
                with self.subTest(op=op_name, dtype=dtype, hidden=hidden):
                    x = torch.randn(4, 2 * hidden, device="cuda", dtype=dtype)
                    out = torch.empty(4, hidden, device="cuda", dtype=dtype)
                    self.assertEqual(x.shape[-1] * x.element_size() % 16, 0)
                    self.assertNotEqual(out.shape[-1] * out.element_size() % 16, 0)
                    self._assert_cuda_matches_native(op, x, exact=True)

    def test_aligned_hidden_matches_native(self):
        torch.manual_seed(1)
        for op_name, op_factory in _OPS:
            op = op_factory()
            for dtype, hidden in _ALIGNED_CASES:
                with self.subTest(op=op_name, dtype=dtype, hidden=hidden):
                    x = torch.randn(4, 2 * hidden, device="cuda", dtype=dtype)
                    self._assert_cuda_matches_native(op, x, exact=False)

    def test_unaligned_offset_view_matches_native(self):
        torch.manual_seed(2)
        hidden = 256
        for op_name, op_factory in _OPS:
            op = op_factory()
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(op=op_name, dtype=dtype):
                    storage = torch.randn(
                        4 * 2 * hidden + 1, device="cuda", dtype=dtype
                    )
                    x = storage[1:].view(4, 2 * hidden)
                    self.assertTrue(x.is_contiguous())
                    self.assertNotEqual(x.data_ptr() % 16, 0)
                    self._assert_cuda_matches_native(op, x, exact=True)

    def test_noncontiguous_input_matches_native(self):
        torch.manual_seed(3)
        hidden = 256
        for op_name, op_factory in _OPS:
            op = op_factory()
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                with self.subTest(op=op_name, dtype=dtype):
                    x = torch.randn(
                        2 * hidden, 4, device="cuda", dtype=dtype
                    ).transpose(0, 1)
                    self.assertFalse(x.is_contiguous())
                    self._assert_cuda_matches_native(op, x, exact=True)

    def test_provided_out_buffer_is_filled_for_unaligned_shape(self):
        torch.manual_seed(4)
        hidden = 2050
        x = torch.randn(3, 2 * hidden, device="cuda", dtype=torch.bfloat16)
        out = torch.empty(3, hidden, device="cuda", dtype=torch.bfloat16)
        result = silu_and_mul(x, out)
        self.assertIs(result, out)
        expected = SiluAndMul().forward_native(x)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

"""
Unit tests for the 16-byte pointer alignment gate on the SM90 tiny BF16 GEMV route.

The kernel reads x and weight with float4 loads. A contiguous view such as
buf[1:] still starts mid-vector, so dispatch must send it to the F.linear
fallback. CUDA eligibility is simulated; tensor contiguity and pointers are real.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.unquant as unquant
from sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv import use_hopper_bf16_tiny_gemv
from sglang.test.test_utils import CustomTestCase

_K = 1024


class _CpuAsCuda(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def _view(rows, offset):
    buf = torch.empty(rows * _K + offset, dtype=torch.bfloat16)
    return buf[offset:].view(rows, _K).as_subclass(_CpuAsCuda)


class TestTinyGemvAlignment(CustomTestCase):
    def _eligible(self, m, x_offset, w_offset):
        x, w = _view(m, x_offset), _view(32, w_offset)
        assert x.is_contiguous() and w.is_contiguous()
        with patch.object(
            unquant, "_use_hopper_bf16_tiny_gemv", use_hopper_bf16_tiny_gemv
        ):
            return unquant._use_bf16_tiny_gemv(x, w, None)

    def test_misaligned_operand_falls_back(self):
        for m in (1, 4):
            for offset in (1, 7):  # 2 and 14 bytes past a 16-byte boundary
                with self.subTest(m=m, operand="x", offset=offset):
                    self.assertFalse(self._eligible(m, offset, 0))
                with self.subTest(m=m, operand="weight", offset=offset):
                    self.assertFalse(self._eligible(m, 0, offset))

    def test_aligned_views_stay_eligible(self):
        for m in (1, 4):
            for offset in (0, 8):  # 8 bf16 = 16 bytes
                with self.subTest(m=m, offset=offset):
                    self.assertTrue(self._eligible(m, offset, offset))


if __name__ == "__main__":
    unittest.main()

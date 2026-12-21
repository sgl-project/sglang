"""CPU tests for NVFP4 checkpoint dequantization."""

import unittest

import torch

from sglang.srt.layers.quantization.dequantization import dequantize_nvfp4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestNVFP4Dequantization(CustomTestCase):
    def test_block_and_row_scales(self):
        # Each 0xB2 holds +1 and -1.5. There are two 16-value blocks per row.
        packed = torch.full((2, 3, 16), 0xB2, dtype=torch.uint8)
        scales = torch.arange(1, 13).reshape(2, 3, 2).to(torch.float8_e4m3fn)
        row_scales = torch.tensor([[0.5], [1.0], [2.0]])
        for high_first, extra, dtype in (
            (False, None, torch.bfloat16),
            (True, row_scales, torch.float32),
        ):
            with self.subTest(high_first=high_first, dtype=dtype):
                actual = dequantize_nvfp4(packed, scales, extra, dtype, high_first)
                pair = [-1.5, 1.0] if high_first else [1.0, -1.5]
                decoded = torch.tensor(pair).repeat(16)
                scale = scales.float() if extra is None else scales.float() * extra
                expected = decoded * scale.repeat_interleave(16, dim=-1)
                torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

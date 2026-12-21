"""CPU tests for packed MXFP4 weight dequantization."""

import unittest

import torch

from sglang.srt.layers.quantization.mxfp4_tensor import MXFP4QuantizeUtil
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestMXFP4Dequantize(CustomTestCase):
    def test_all_packed_bytes(self):
        packed = torch.arange(256, dtype=torch.uint8).reshape(16, 16).t()
        scale = torch.full((16,), 127, dtype=torch.uint8)
        actual = MXFP4QuantizeUtil.dequantize(packed, torch.float32, scale, [32])

        magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        values = torch.cat((magnitudes, -magnitudes))
        expected = torch.empty((16, 32), dtype=torch.float32)
        expected[:, 0::2] = values[(packed & 0xF).long()]
        expected[:, 1::2] = values[(packed >> 4).long()]
        self.assertEqual(actual.dtype, torch.float32)
        # Compare bit patterns so that -0.0 and +0.0 remain distinct.
        self.assertTrue(
            torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        )

    def test_batched_block_scales(self):
        # 0xB2 encodes +1.0 followed by -1.5, with a separate scale per block.
        packed = torch.full((1, 2, 2, 16), 0xB2, dtype=torch.uint8)
        scale = torch.tensor([[[126, 127], [128, 129]]], dtype=torch.uint8)
        actual = MXFP4QuantizeUtil.dequantize(packed, torch.bfloat16, scale, [32])

        expected = torch.tensor(
            [[0.5, -0.75], [1.0, -1.5], [2.0, -3.0], [4.0, -6.0]],
            dtype=torch.bfloat16,
        )
        expected = expected.repeat(1, 16).reshape(1, 2, 2, 32)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

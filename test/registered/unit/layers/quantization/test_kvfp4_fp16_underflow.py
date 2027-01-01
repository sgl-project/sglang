import unittest

import torch

from sglang.srt.layers.quantization.kvfp4_tensor import FP4MXBlock16KVQuantizeUtil
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestFP4MXBlock16KV(CustomTestCase):
    def test_small_blocks(self):
        for dtype, power in [(torch.float16, -24), (torch.bfloat16, -126)]:
            with self.subTest(dtype=dtype), torch._dynamo.config.patch(disable=True):
                x = torch.zeros((1, 1, 48), dtype=dtype)
                x[..., 16:32:2] = 2.0**power
                x[..., 17:32:2] = -(2.0**power)
                x[..., 32:] = 1.0
                packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
                restored = FP4MXBlock16KVQuantizeUtil.batched_dequantize(
                    packed, scales, dtype=dtype
                )
                torch.testing.assert_close(restored, x, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

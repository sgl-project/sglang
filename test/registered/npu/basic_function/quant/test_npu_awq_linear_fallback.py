import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.awq.schemes.awq_linear import AWQAscendLinearScheme
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=6, suite="extra-b-test-1-npu-a3")


class TestNPUAWQLinearFallback(CustomTestCase):
    def test_single_group_fallback_preserves_scale_dtype(self):
        input_size, output_size = 128, 64
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                layer = torch.nn.Module()
                # Every packed nibble is 10 for weights and 9 for zero points.
                layer.qweight = torch.nn.Parameter(
                    torch.full(
                        (input_size, output_size // 8),
                        0xAAAAAAAA - (1 << 32),
                        dtype=torch.int32,
                        device="npu",
                    ),
                    requires_grad=False,
                )
                layer.qzeros = torch.nn.Parameter(
                    torch.full(
                        (1, output_size // 8),
                        0x99999999 - (1 << 32),
                        dtype=torch.int32,
                        device="npu",
                    ),
                    requires_grad=False,
                )
                scale = torch.tensor(0.10028076171875, dtype=dtype)
                layer.scales = torch.nn.Parameter(
                    scale.expand(1, output_size).contiguous().to("npu"),
                    requires_grad=False,
                )
                scheme = AWQAscendLinearScheme(SimpleNamespace(pack_factor=8))
                scheme.process_weights_after_loading(layer)
                self.assertFalse(layer.use_npu_matmul)
                self.assertEqual(layer.weight.dtype, dtype)
                x = torch.ones((2, input_size), dtype=dtype, device="npu")
                expected = (scale * input_size).expand(2, output_size)
                torch.testing.assert_close(
                    scheme.apply_weights(layer, x, bias=None).cpu(),
                    expected,
                    atol=0,
                    rtol=0,
                )


if __name__ == "__main__":
    unittest.main()

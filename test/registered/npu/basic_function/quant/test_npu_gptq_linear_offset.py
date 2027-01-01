import unittest
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.quantization.gptq_kernels import (
    GPTQLinearAscendKernel,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-b-test-1-npu-a3")


def _packed_word(value, bits):
    word = sum(value << offset for offset in range(0, 32, bits))
    return word - (1 << 32) if word >= 1 << 31 else word


class TestNPUGPTQLinearOffset(CustomTestCase):
    def test_symmetric_and_asymmetric_checkpoint_zero_points(self):
        input_size, output_size, group_size = 256, 128, 128
        for bits in (4, 8):
            midpoint = 1 << (bits - 1)
            weight = midpoint + 2
            pack_factor = 32 // bits
            for checkpoint_format in ("gptq", "gptq_v2"):
                for zero in (midpoint, midpoint + 1):
                    with self.subTest(
                        bits=bits, checkpoint_format=checkpoint_format, zero=zero
                    ):
                        config = SimpleNamespace(
                            weight_bits=bits,
                            group_size=group_size,
                            checkpoint_format=checkpoint_format,
                        )
                        layer = torch.nn.Module()
                        packed_zero = zero - int(checkpoint_format == "gptq")
                        layer.qweight = torch.nn.Parameter(
                            torch.full(
                                (input_size // pack_factor, output_size),
                                _packed_word(weight, bits),
                                dtype=torch.int32,
                                device="npu",
                            ),
                            requires_grad=False,
                        )
                        layer.qzeros = torch.nn.Parameter(
                            torch.full(
                                (input_size // group_size, output_size // pack_factor),
                                _packed_word(packed_zero, bits),
                                dtype=torch.int32,
                                device="npu",
                            ),
                            requires_grad=False,
                        )
                        layer.scales = torch.nn.Parameter(
                            torch.full(
                                (input_size // group_size, output_size),
                                0.5,
                                dtype=torch.float16,
                                device="npu",
                            ),
                            requires_grad=False,
                        )
                        kernel = GPTQLinearAscendKernel(config)
                        kernel.process_weights_after_loading(layer)
                        x = torch.ones(
                            (2, input_size), dtype=torch.float16, device="npu"
                        )
                        expected = torch.full(
                            (2, output_size),
                            input_size * (weight - zero) * 0.5,
                            dtype=x.dtype,
                        )
                        torch.testing.assert_close(
                            kernel.apply(layer, x).cpu(), expected, atol=0, rtol=0
                        )


if __name__ == "__main__":
    unittest.main()

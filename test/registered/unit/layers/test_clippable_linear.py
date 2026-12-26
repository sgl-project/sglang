"""Weight loading of the clamped linears in the Gemma 4 audio and vision towers."""

import unittest

import torch

from sglang.srt.layers.clippable_linear import ClippableGLUParallelLinear
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestClippableGLUWeightLoader(CustomTestCase):
    def setUp(self):
        publish(
            ServerArgs(model_path="dummy", device="cpu"),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=0),
        )
        self.addCleanup(reset_context)

    def test_fused_checkpoint_weight_loads_with_and_without_fp8(self):
        """`--quantization fp8` on google/gemma-4-E4B-it creates a parameter whose
        weight_loader is a read-only property."""
        for quant_config in (None, Fp8Config()):
            with self.subTest(quantized=quant_config is not None):
                layer = ClippableGLUParallelLinear(4, 6, quant_config=quant_config)
                weight = layer.linear.weight
                checkpoint = torch.arange(48, dtype=weight.dtype).reshape(12, 4)
                weight.weight_loader(weight, checkpoint)
                torch.testing.assert_close(weight.data, checkpoint)


if __name__ == "__main__":
    unittest.main()

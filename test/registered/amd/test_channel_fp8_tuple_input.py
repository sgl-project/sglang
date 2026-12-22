"""Per-channel FP8 linear layers of GLM-4.5-Air-FP8 and GLM-4.6-FP8 with AITER on."""

import unittest

import torch

from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

QUANTIZATION_CONFIG = {
    "quant_method": "compressed-tensors",
    "format": "float-quantized",
    "ignore": ["lm_head"],
    "config_groups": {
        "group_0": {
            "targets": ["Linear"],
            "weights": {
                "num_bits": 8,
                "type": "float",
                "strategy": "channel",
                "symmetric": True,
                "dynamic": False,
            },
            "input_activations": {
                "num_bits": 8,
                "type": "float",
                "strategy": "token",
                "symmetric": True,
                "dynamic": True,
            },
        }
    },
}


@unittest.skipUnless(use_aiter(), "requires a ROCm build with SGLANG_USE_AITER=1")
class TestChannelFp8Linear(CustomTestCase):
    def setUp(self):
        self.generator = torch.Generator("cuda").manual_seed(0)

    def randn(self, *shape):
        return torch.randn(shape, generator=self.generator, device="cuda")

    def build(self, inputs, outputs):
        from sglang.srt.layers.linear import ReplicatedLinear
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )

        linear = ReplicatedLinear(
            inputs,
            outputs,
            params_dtype=torch.bfloat16,
            quant_config=CompressedTensorsConfig.from_config(QUANTIZATION_CONFIG),
            prefix="proj",
        ).cuda()
        weight = self.randn(outputs, inputs)
        scale = weight.abs().amax(dim=1, keepdim=True) / 448
        linear.weight.copy_((weight / scale).to(torch.float8_e4m3fn))
        linear.weight_scale.copy_(scale)
        linear.bias.normal_(generator=self.generator)
        weight = linear.weight.float() * scale
        linear.quant_method.process_weights_after_loading(linear)
        return linear, weight

    def assert_matches(self, linear, output, inputs, weight, tolerance):
        expected = inputs.float() @ weight.T + linear.bias.float()
        error = (output.float() - expected).norm() / expected.norm()
        self.assertLess(error.item(), tolerance)

    @torch.no_grad()
    def test_input_from_the_fused_rmsnorm(self):
        from sglang.srt.layers.layer_boundary.residual.add_norm import (
            _fused_rmsnorm_fp8_per_token_quant,
        )

        # qkv_proj of GLM-4.6-FP8 at TP8.
        linear, weight = self.build(5120, 1792)
        norm_weight = torch.ones(5120, dtype=torch.bfloat16, device="cuda")
        for tokens in (1, 24, 300):
            with self.subTest(tokens=tokens):
                codes, scale = _fused_rmsnorm_fp8_per_token_quant(
                    self.randn(tokens, 5120).bfloat16(), norm_weight, 1e-5
                )
                output, _ = linear((codes, scale))
                inputs = codes.float() * scale.view(-1, 1)
                self.assert_matches(linear, output, inputs, weight, 0.01)

    @torch.no_grad()
    def test_input_size_not_a_multiple_of_128(self):
        # mlp.down_proj of GLM-4.5-Air-FP8. FP8 rounds the input by about 2%.
        linear, weight = self.build(10944, 4096)
        for tokens in (1, 24, 300):
            with self.subTest(tokens=tokens):
                inputs = self.randn(tokens, 10944).bfloat16()
                output, _ = linear(inputs)
                self.assert_matches(linear, output, inputs, weight, 0.05)


if __name__ == "__main__":
    unittest.main()

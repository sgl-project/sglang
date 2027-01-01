"""GPT-OSS MXFP4 checkpoints are served as bfloat16 on gfx942 (MI300X, MI325X)."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

import json
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs import model_config
from sglang.srt.layers.quantization import QUANTIZATION_METHODS
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models import gpt_oss
from sglang.test.test_utils import CustomTestCase

EXPERTS, INTERMEDIATE, HIDDEN = 4, 64, 32
FP4_VALUES = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def random_mxfp4(rows, columns, seed):
    """Return packed blocks, scales, and the matrix they stand for."""
    generator = torch.Generator().manual_seed(seed)
    shape = (EXPERTS, rows, columns // 32)
    codes = torch.randint(0, 16, (*shape, 32), generator=generator)
    exponents = torch.randint(-8, 1, shape, generator=generator)
    values = FP4_VALUES[codes % 8] * torch.where(codes < 8, 1, -1)
    values = values * torch.exp2(exponents.float()).unsqueeze(-1)
    blocks = (codes[..., 0::2] + 16 * codes[..., 1::2]).to(torch.uint8)
    scales = (exponents + 127).to(torch.uint8)
    return blocks, scales, values.flatten(-2).bfloat16()


def unquantized_model():
    experts = torch.nn.Module()
    for name, shape in (
        ("w13_weight", (EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
        ("w2_weight", (EXPERTS, HIDDEN, INTERMEDIATE)),
    ):
        param = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16), False)
        param.weight_loader = lambda param, weight, *_, **__: param.data.copy_(weight)
        experts.register_parameter(name, param)
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = experts
    model = gpt_oss.GptOssForCausalLM.__new__(gpt_oss.GptOssForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_hidden_layers=1)
    model.quant_config = None
    model.model = torch.nn.Module()
    model.model.layers = torch.nn.ModuleList([layer])
    return model, experts


class TestGptOssMxfp4Gfx942(CustomTestCase):
    def test_config_is_unquantized_on_gfx942_only(self):
        config = {
            "architectures": ["GptOssForCausalLM"],
            "model_type": "gpt_oss",
            "quantization_config": {"quant_method": "mxfp4"},
        }
        with TemporaryDirectory() as path:
            with open(os.path.join(path, "config.json"), "w") as f:
                json.dump(config, f)
            for on_gfx942, expected in ((True, None), (False, "mxfp4")):
                with (
                    self.subTest(on_gfx942=on_gfx942),
                    patch.dict(QUANTIZATION_METHODS, {"mxfp4": QuantizationConfig}),
                    patch.object(
                        model_config, "is_gfx942_supported", return_value=on_gfx942
                    ),
                ):
                    self.assertEqual(
                        model_config.ModelConfig(path).quantization, expected
                    )

    def test_loader_expands_the_experts(self):
        gate_up = random_mxfp4(2 * INTERMEDIATE, HIDDEN, seed=0)
        down = random_mxfp4(HIDDEN, INTERMEDIATE, seed=1)
        prefix = "model.layers.0.mlp.experts"
        checkpoint = (
            (f"{prefix}.gate_up_proj_blocks", gate_up[0]),
            (f"{prefix}.gate_up_proj_scales", gate_up[1]),
            (f"{prefix}.down_proj_blocks", down[0]),
            (f"{prefix}.down_proj_scales", down[1]),
        )
        model, experts = unquantized_model()
        with (
            patch.object(gpt_oss, "get_device", return_value="cpu"),
            patch.object(
                gpt_oss, "get_parallel", return_value=SimpleNamespace(tp_rank=1)
            ),
        ):
            model.load_weights(checkpoint)
        self.assertTrue(torch.equal(experts.w13_weight, gate_up[2]))
        self.assertTrue(torch.equal(experts.w2_weight, down[2]))


if __name__ == "__main__":
    unittest.main()

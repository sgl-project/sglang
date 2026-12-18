"""Load Llama FP8 scales without rewriting block-scale checkpoint keys."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.models.llama import LlamaForCausalLM, LlamaMLP  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestLlamaFp8WeightLoader(CustomTestCase):
    def test_loads_fp8_weight_scales(self):
        for use_v2 in (False, True):
            for blockwise in (False, True):
                with self.subTest(use_v2=use_v2, blockwise=blockwise):
                    model = LlamaForCausalLM.__new__(LlamaForCausalLM)
                    nn.Module.__init__(model)
                    model.config = SimpleNamespace(tie_word_embeddings=False)
                    model.quant_config = SimpleNamespace(
                        weight_block_size=[128, 128] if blockwise else None
                    )

                    layer = nn.Module()
                    layer.mlp = LlamaMLP.__new__(LlamaMLP)
                    nn.Module.__init__(layer.mlp)
                    down_proj = layer.mlp.down_proj = nn.Module()
                    model.model = nn.Module()
                    model.model.layers = nn.ModuleList([layer])

                    destination = "weight_scale_inv" if blockwise else "weight_scale"
                    scales = (
                        torch.tensor([[0.25, 0.5, 1.0], [1.5, 2.0, 3.0]])
                        if blockwise
                        else torch.tensor([0.25])
                    )
                    param = nn.Parameter(torch.zeros_like(scales), requires_grad=False)
                    down_proj.register_parameter(destination, param)

                    checkpoint_key = "model.layers.0.mlp.down_proj.weight_scale_inv"
                    with patch.object(
                        envs.SGLANG_ENABLE_WEIGHT_LOADER_V2, "get", return_value=use_v2
                    ):
                        model.load_weights([(checkpoint_key, scales)])

                    torch.testing.assert_close(param, scales, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

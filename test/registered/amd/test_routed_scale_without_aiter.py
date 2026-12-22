"""Without AITER, a MoE block must apply routed_scaling_factor to its experts once."""

import os

os.environ["SGLANG_USE_AITER"] = "0"

import unittest

import torch
from transformers import PretrainedConfig

from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.models.glm4_moe import Glm4MoeSparseMoeBlock
from sglang.srt.models.glm4_moe_lite import Glm4MoeLiteSparseMoeBlock
from sglang.srt.models.minicpm5 import MiniCPM5Moe
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

SCALE = 2.5
CONFIG = dict(
    hidden_size=256,
    moe_intermediate_size=128,
    n_routed_experts=8,
    num_experts_per_tok=2,
    n_shared_experts=1,
    n_group=1,
    topk_group=1,
    topk_method="noaux_tc",
    scoring_func="sigmoid",
    norm_topk_prob=True,
    hidden_act="silu",
)


class TestRoutedScaleWithoutAiter(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29643)

    def _routed_output(self, block_cls, scale):
        generator = torch.Generator("cuda").manual_seed(0)
        with (
            get_context().override_server_args(model_path="dummy"),
            set_default_torch_dtype(torch.bfloat16),
            torch.inference_mode(),
        ):
            config = PretrainedConfig(**CONFIG, routed_scaling_factor=scale)
            block = block_cls(config=config, layer_id=0).cuda()
            for name, param in block.named_parameters():
                param.normal_(std=0.1, generator=generator)
                if name.startswith("shared_experts"):
                    param.zero_()
            hidden_states = torch.empty((32, CONFIG["hidden_size"]), device="cuda")
            hidden_states.normal_(generator=generator)
            return block(hidden_states, None).float()

    def test_scale_applies_once(self):
        for block_cls in (
            DeepseekV2MoE,
            Glm4MoeSparseMoeBlock,
            Glm4MoeLiteSparseMoeBlock,
            MiniCPM5Moe,
        ):
            with self.subTest(block=block_cls.__name__):
                expected = SCALE * self._routed_output(block_cls, 1.0)
                error = self._routed_output(block_cls, SCALE) - expected
                self.assertLess((error.norm() / expected.norm()).item(), 0.05)


if __name__ == "__main__":
    unittest.main()

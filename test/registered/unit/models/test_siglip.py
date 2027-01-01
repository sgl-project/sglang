"""SigLIP's vision tower against the Hugging Face reference."""

import unittest

import torch
from transformers import SiglipVisionConfig
from transformers import SiglipVisionModel as HFSiglipVisionModel

from sglang.srt.model_loader.auto_loader import STANDARD_QKV_MAPPING
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.siglip import SiglipVisionModel
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _load_hf_weights(tower, hf_state):
    params = dict(tower.named_parameters())
    for name, weight in hf_state.items():
        name = f"vision_model.{name}".replace(".out_proj.", ".proj.")
        if STANDARD_QKV_MAPPING.try_load(name, weight, params) is None:
            param = params[name]
            getattr(param, "weight_loader", default_weight_loader)(param, weight)


class TestSiglipAgainstHF(CustomTestCase):
    def test_tower_uses_the_checkpoint_hidden_act(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        torch.manual_seed(0)
        pixels = torch.randn(1, 3, 28, 28)

        # get_act_fn has no quick_gelu, so the tower resolves it separately.
        for hidden_act in ("gelu_pytorch_tanh", "quick_gelu"):
            with self.subTest(hidden_act=hidden_act):
                config = SiglipVisionConfig(
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    image_size=28,
                    patch_size=14,
                    vision_use_head=False,
                    hidden_act=hidden_act,
                )
                hf = HFSiglipVisionModel(config).eval()
                tower = SiglipVisionModel(config, qkv_backend="sdpa").eval()
                _load_hf_weights(tower, hf.state_dict())
                with torch.no_grad():
                    torch.testing.assert_close(
                        tower(pixels), hf(pixel_values=pixels).last_hidden_state
                    )


if __name__ == "__main__":
    unittest.main()

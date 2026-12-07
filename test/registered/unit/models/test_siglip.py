"""SigLIP vision tower against the Hugging Face reference."""

import unittest

import torch
from transformers import SiglipVisionConfig
from transformers import SiglipVisionModel as HFSiglipVisionModel

from sglang.srt.models import siglip
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VISION = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    # 8x8 patches, so the padded VocabParallelEmbedding matches HF exactly.
    image_size=112,
    patch_size=14,
)


def _load_hf_weights(tower: siglip.SiglipVisionModel, hf: HFSiglipVisionModel):
    hf_state = {
        # transformers 5.x dropped the `vision_model.` wrapper on SiglipVisionModel.
        (name if name.startswith("vision_model.") else f"vision_model.{name}"): w
        for name, w in hf.state_dict().items()
    }
    state = {}
    for name in tower.state_dict():
        if ".self_attn.qkv_proj." in name:
            state[name] = torch.cat(
                [
                    hf_state[name.replace("qkv_proj", f"{p}_proj")]
                    for p in ("q", "k", "v")
                ]
            )
        else:
            state[name] = hf_state[
                name.replace(".self_attn.proj.", ".self_attn.out_proj.")
            ]
    tower.load_state_dict(state)


class TestSiglipAgainstHF(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        torch.manual_seed(0)
        self.pixels = torch.randn(1, 3, VISION["image_size"], VISION["image_size"])

    def test_tower_uses_the_config_activation(self):
        """Without an explicit act_layer the tower must run config.hidden_act;
        a QuickGELU default put Gemma-3's vision tower 0.5 rel L2 off HF."""
        for hidden_act in ("gelu_pytorch_tanh", "gelu"):
            with self.subTest(hidden_act=hidden_act):
                config = SiglipVisionConfig(hidden_act=hidden_act, **VISION)
                hf = HFSiglipVisionModel(config).eval()
                tower = siglip.SiglipVisionModel(config, qkv_backend="sdpa").eval()
                _load_hf_weights(tower, hf)

                with torch.no_grad():
                    ref = hf(pixel_values=self.pixels).last_hidden_state
                    out = tower(self.pixels)

                torch.testing.assert_close(out, ref)


if __name__ == "__main__":
    unittest.main()

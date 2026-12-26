"""CPU regression for InternVL with a GPT-OSS language backbone."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.model_loader.weight_utils import RUNAI_STREAMER_TENSOR_ATTR
from sglang.srt.models.internvl import InternVLChatModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestInternVLGptOssLoader(CustomTestCase):
    def test_interleaved_weights(self):
        """GPT-OSS needs unprefixed weights while InternVL remaps vision QKV."""
        vision = torch.zeros(3)
        projector = torch.zeros(1)
        language = []
        model = SimpleNamespace(
            config=SimpleNamespace(
                llm_config=SimpleNamespace(architectures=["GptOssForCausalLM"]),
                vision_config=SimpleNamespace(num_dummy_heads=0),
            ),
            language_model=SimpleNamespace(load_weights=language.extend),
            named_parameters=lambda: [
                ("vision_model.attn.attn.qkv_proj.bias", vision),
                ("mlp1.0.weight", projector),
            ],
        )

        def weights():
            yield "language_model.model.embed_tokens.weight", torch.tensor([1])
            buffer = torch.arange(3.0)
            setattr(buffer, RUNAI_STREAMER_TENSOR_ATTR, True)
            yield "vision_model.attn.qkv.bias", buffer
            # RunAI can reuse the staging buffer for the next tensor.
            buffer.zero_()
            yield "language_model.model.norm.weight", torch.tensor([2])
            yield "mlp1.0.weight", torch.tensor([3.0])

        InternVLChatModel.load_weights(model, weights())

        self.assertEqual(
            [(name, value.item()) for name, value in language],
            [("model.embed_tokens.weight", 1), ("model.norm.weight", 2)],
        )
        torch.testing.assert_close(vision, torch.arange(3.0))
        self.assertEqual(projector.item(), 3.0)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for srt/models/qwen3_next.py."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.qwen3_next import Qwen3NextConfig
from sglang.srt.models import qwen3_next
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# A multiple of 64, so the embedding table carries no padding rows.
_VOCAB_SIZE = 64
_HIDDEN_SIZE = 16


class TestQwen3Next(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        override = get_parallel().override(pp_group=pp_group)
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)

    def _load(self, tie_word_embeddings, weights):
        # The head does not depend on the layers, so build none.
        model = qwen3_next.Qwen3NextForCausalLM(
            Qwen3NextConfig(
                vocab_size=_VOCAB_SIZE,
                hidden_size=_HIDDEN_SIZE,
                num_hidden_layers=0,
                full_attention_interval=4,
                tie_word_embeddings=tie_word_embeddings,
            )
        )
        with torch.no_grad():
            model.lm_head.weight.zero_()
        loaded = model.load_weights(weights)
        self.assertLessEqual({"model.embed_tokens.weight", "lm_head.weight"}, loaded)
        return model

    def test_tied_checkpoint_without_a_head_fills_the_head(self):
        embed = torch.randn(_VOCAB_SIZE, _HIDDEN_SIZE)
        model = self._load(True, [("model.embed_tokens.weight", embed)])

        torch.testing.assert_close(model.model.embed_tokens.weight.float(), embed)
        torch.testing.assert_close(model.lm_head.weight.float(), embed)

    def test_untied_checkpoint_keeps_its_own_head(self):
        embed = torch.randn(_VOCAB_SIZE, _HIDDEN_SIZE)
        model = self._load(
            False,
            [("lm_head.weight", -embed), ("model.embed_tokens.weight", embed)],
        )

        torch.testing.assert_close(model.model.embed_tokens.weight.float(), embed)
        torch.testing.assert_close(model.lm_head.weight.float(), -embed)

    def test_full_attention_uses_the_rope_base_of_the_checkpoint(self):
        transformers_4 = {"full_attention_interval": 1, "rope_theta": 5000000}
        transformers_5 = {
            "layer_types": ["full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 5000000},
        }
        for saved in (transformers_4, transformers_5):
            config = Qwen3NextConfig(
                vocab_size=_VOCAB_SIZE,
                hidden_size=_HIDDEN_SIZE,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                num_experts=2,
                num_experts_per_tok=1,
                moe_intermediate_size=16,
                shared_expert_intermediate_size=16,
                **saved,
            )
            with (
                self.subTest(saved=saved),
                patch.object(
                    qwen3_next, "get_rope", return_value=torch.nn.Identity()
                ) as get_rope,
            ):
                qwen3_next.Qwen3NextForCausalLM(config)
                self.assertEqual(get_rope.call_args.kwargs["base"], 5000000)


if __name__ == "__main__":
    unittest.main()

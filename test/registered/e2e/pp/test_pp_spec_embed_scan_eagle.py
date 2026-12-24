"""EAGLE draft embedding lookup in the PP+spec checkpoint scan."""

import unittest

import torch
from transformers import MistralConfig

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.draft_embed_scan import setup_draft_embed_scan
from sglang.test.test_utils import (
    CustomTestCase,
)

register_cuda_ci(est_time=13, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small-amd")


class TestDraftEmbedScan(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        setup_draft_embed_scan()

    def test_mistral_eagle_embedding_is_found(self):
        from sglang.srt.models.mistral_eagle import MistralForCausalLMEagle
        from sglang.srt.speculative.pp_draft_embedding import (
            find_draft_embedding_param,
        )

        config = MistralConfig(
            vocab_size=1024,
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
        with torch.device("cuda"):
            model = MistralForCausalLMEagle(config)
        _, param = find_draft_embedding_param(model)
        self.assertIs(param, model.model.embed_tokens.weight)


if __name__ == "__main__":
    unittest.main()

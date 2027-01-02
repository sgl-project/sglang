"""Tied Llama EAGLE drafts share target embeddings without double-deleting weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from transformers import LlamaConfig

from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.llama_eagle import LlamaForCausalLMEagle
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _tiny_llama_config(*, tie_word_embeddings: bool) -> LlamaConfig:
    return LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=tie_word_embeddings,
    )


class TestLlamaEagleSetEmbedAndHead(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cuda", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )

    def test_tied_draft_shares_target_embed_and_head(self):
        cfg = _tiny_llama_config(tie_word_embeddings=True)
        target = LlamaForCausalLM(cfg)
        draft = LlamaForCausalLMEagle(cfg)

        embed, head = target.get_embed_and_head()
        draft.set_embed_and_head(embed, head)

        self.assertIs(draft.model.embed_tokens.weight, embed)
        self.assertIs(draft.lm_head.weight, embed)

    def test_tied_draft_rejects_distinct_embed_and_head(self):
        draft = LlamaForCausalLMEagle(_tiny_llama_config(tie_word_embeddings=True))
        target = LlamaForCausalLM(_tiny_llama_config(tie_word_embeddings=False))
        original_weight = draft.model.embed_tokens.weight

        embed, head = target.get_embed_and_head()
        with self.assertRaises(ValueError):
            draft.set_embed_and_head(embed, head)

        self.assertIs(draft.model.embed_tokens.weight, original_weight)
        self.assertIs(draft.lm_head.weight, original_weight)

    def test_untied_draft_binds_embed_and_head_separately(self):
        cfg = _tiny_llama_config(tie_word_embeddings=False)
        target = LlamaForCausalLM(cfg)
        draft = LlamaForCausalLMEagle(cfg)

        embed, head = target.get_embed_and_head()
        draft.set_embed_and_head(embed, head)

        self.assertIs(draft.model.embed_tokens.weight, embed)
        self.assertIs(draft.lm_head.weight, head)
        self.assertIsNot(draft.model.embed_tokens.weight, draft.lm_head.weight)


if __name__ == "__main__":
    unittest.main()

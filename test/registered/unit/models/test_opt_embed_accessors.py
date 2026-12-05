"""OPT embedding accessors must reach the embedding at ``model.decoder.embed_tokens``.

``OPTModel`` keeps its embedding in ``self.decoder``, not on itself. EAGLE/EAGLE3
workers call ``get_embed_and_head`` / ``set_embed_and_head`` / ``get_embed`` /
``set_embed`` on the target model, so an accessor that reads
``self.model.embed_tokens`` fails at startup with
``AttributeError: 'OPTModel' object has no attribute 'embed_tokens'``
(sgl-project/sglang#54854).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models.opt import OPTForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

VOCAB_SIZE = 16
HIDDEN_SIZE = 8


def _make_model(tie_word_embeddings: bool) -> OPTForCausalLM:
    """An OPTForCausalLM shell with only the attributes the accessors touch.

    The real constructor needs a tensor-parallel group; the accessors only read
    ``self.model.decoder.embed_tokens``, ``self.lm_head`` and ``self.config``.
    """
    model = OPTForCausalLM.__new__(OPTForCausalLM)
    nn.Module.__init__(model)
    embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
    # Mirrors OPTModel: the embedding lives on `decoder`, not on `model`.
    model.model = nn.Module()
    model.model.decoder = nn.Module()
    model.model.decoder.embed_tokens = embed_tokens
    model.lm_head = (
        embed_tokens
        if tie_word_embeddings
        else nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
    )
    model.config = SimpleNamespace(
        tie_word_embeddings=tie_word_embeddings, hidden_size=HIDDEN_SIZE
    )
    return model


class TestOPTEmbedAccessors(CustomTestCase):
    def test_getters_read_the_decoder_embedding(self):
        model = _make_model(tie_word_embeddings=False)
        embed, head = model.get_embed_and_head()
        self.assertIs(embed, model.model.decoder.embed_tokens.weight)
        self.assertIs(head, model.lm_head.weight)
        self.assertIs(model.get_embed(), model.model.decoder.embed_tokens.weight)
        self.assertIs(model.get_input_embeddings(), model.model.decoder.embed_tokens)

    def test_set_embed_replaces_the_decoder_embedding_weight(self):
        model = _make_model(tie_word_embeddings=False)
        new_embed = nn.Parameter(torch.zeros(VOCAB_SIZE, HIDDEN_SIZE))
        with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
            model.set_embed(new_embed)
        self.assertIs(model.model.decoder.embed_tokens.weight, new_embed)

    def test_set_embed_and_head_replaces_both_weights(self):
        model = _make_model(tie_word_embeddings=False)
        new_embed = nn.Parameter(torch.zeros(VOCAB_SIZE, HIDDEN_SIZE))
        new_head = nn.Parameter(torch.ones(VOCAB_SIZE, HIDDEN_SIZE))
        with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
            model.set_embed_and_head(new_embed, new_head)
        self.assertIs(model.model.decoder.embed_tokens.weight, new_embed)
        self.assertIs(model.lm_head.weight, new_head)

    def test_set_embed_and_head_with_tied_embeddings(self):
        # facebook/opt-125m ties lm_head to the embedding module; deleting
        # `lm_head.weight` after the embedding weight raised AttributeError.
        model = _make_model(tie_word_embeddings=True)
        new_embed = nn.Parameter(torch.zeros(VOCAB_SIZE, HIDDEN_SIZE))
        with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
            model.set_embed_and_head(new_embed, new_embed)
        self.assertIs(model.model.decoder.embed_tokens.weight, new_embed)
        self.assertIs(model.lm_head.weight, new_embed)
        self.assertIs(model.lm_head, model.model.decoder.embed_tokens)

    def test_set_embed_and_head_rejects_a_different_head_when_tied(self):
        model = _make_model(tie_word_embeddings=True)
        new_embed = nn.Parameter(torch.zeros(VOCAB_SIZE, HIDDEN_SIZE))
        narrowed_head = nn.Parameter(torch.ones(VOCAB_SIZE // 2, HIDDEN_SIZE))
        with patch("torch.cuda.empty_cache"), patch("torch.cuda.synchronize"):
            with self.assertRaises(ValueError):
                model.set_embed_and_head(new_embed, narrowed_head)


if __name__ == "__main__":
    unittest.main()

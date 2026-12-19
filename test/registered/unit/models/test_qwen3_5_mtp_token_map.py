import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.models import qwen3_5_mtp
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

VOCAB, HIDDEN = 10, 4
HOT = torch.tensor([9, 0, 6, 3, 5])


@pytest.fixture(autouse=True)
def _no_device_sync(monkeypatch):
    monkeypatch.setattr(
        qwen3_5_mtp,
        "current_platform",
        SimpleNamespace(empty_cache=lambda: None, synchronize=lambda: None),
    )


def _draft(tied: bool) -> Qwen3_5ForCausalLMMTP:
    model = object.__new__(Qwen3_5ForCausalLMMTP)
    nn.Module.__init__(model)
    model.config = PretrainedConfig(tie_word_embeddings=tied)
    model.model = nn.Module()
    model.model.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
    model.lm_head = (
        model.model.embed_tokens if tied else nn.Linear(HIDDEN, VOCAB, bias=False)
    )
    return model


def _target_weight() -> nn.Parameter:
    return nn.Parameter(
        torch.arange(VOCAB * HIDDEN, dtype=torch.float32).view(VOCAB, HIDDEN),
        requires_grad=False,
    )


def test_tied_draft_drafts_over_the_token_map_rows():
    model, embed = _draft(tied=True), _target_weight()
    model.set_embed_and_head(embed, embed[HOT])

    assert model.model.embed_tokens.weight is embed
    assert model.lm_head is not model.model.embed_tokens
    assert torch.equal(model.lm_head.weight, embed[HOT])


def test_tied_draft_without_a_token_map_stays_tied():
    model, embed = _draft(tied=True), _target_weight()
    model.set_embed_and_head(embed, embed)

    assert model.lm_head is model.model.embed_tokens
    assert model.lm_head.weight is embed


def test_untied_draft_takes_the_token_map_rows():
    model, embed = _draft(tied=False), _target_weight()
    head = embed[HOT]
    model.set_embed_and_head(embed, head)

    assert model.lm_head.weight is head


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

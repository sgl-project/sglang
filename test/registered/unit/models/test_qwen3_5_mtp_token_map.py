import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.models import qwen3_5_mtp
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.runtime_context import get_context, get_model, get_parallel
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


def _backbone(*args, **kwargs) -> nn.Module:
    backbone = nn.Module()
    backbone.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
    return backbone


def _draft(monkeypatch, tied: bool) -> Qwen3_5ForCausalLMMTP:
    # The real constructor, around a backbone that is only an embedding.
    monkeypatch.setattr(qwen3_5_mtp, "Qwen3_5ForCausalLM", _backbone)
    monkeypatch.setattr(qwen3_5_mtp, "ReplicatedLinear", lambda *a, **k: nn.Module())
    monkeypatch.setattr(
        qwen3_5_mtp,
        "ParallelLMHead",
        lambda *a, **k: nn.Linear(HIDDEN, VOCAB, bias=False),
    )
    monkeypatch.setattr(qwen3_5_mtp, "LogitsProcessor", lambda *a, **k: nn.Module())
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        vocab_size=VOCAB,
        rms_norm_eps=1e-6,
        tie_word_embeddings=tied,
    )
    with (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_parallel().override(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True)
        ),
        get_model().override(shared_experts=SharedExpertsConfig()),
    ):
        return Qwen3_5ForCausalLMMTP(config)


def _target_weight() -> nn.Parameter:
    return nn.Parameter(
        torch.arange(VOCAB * HIDDEN, dtype=torch.float32).view(VOCAB, HIDDEN),
        requires_grad=False,
    )


def test_tied_draft_drafts_over_the_token_map_rows(monkeypatch):
    """A tied draft given a token map scores only the map's rows, while its
    embedding stays the target's full table."""
    model, embed = _draft(monkeypatch, tied=True), _target_weight()
    model.set_embed_and_head(embed, embed[HOT])

    assert model.model.embed_tokens.weight is embed
    assert model.lm_head is not model.model.embed_tokens
    assert torch.equal(model.lm_head.weight, embed[HOT])


def test_tied_draft_without_a_token_map_stays_tied(monkeypatch):
    model, embed = _draft(monkeypatch, tied=True), _target_weight()
    model.set_embed_and_head(embed, embed)

    assert model.lm_head is model.model.embed_tokens
    assert model.lm_head.weight is embed


def test_untied_draft_takes_the_token_map_rows(monkeypatch):
    model, embed = _draft(monkeypatch, tied=False), _target_weight()
    head = embed[HOT]
    model.set_embed_and_head(embed, head)

    assert model.lm_head.weight is head


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

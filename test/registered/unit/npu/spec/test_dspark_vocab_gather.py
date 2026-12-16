"""Check DSpark vocabulary selection and loading without a device process group."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers import vocab_parallel_embedding as vocab
from sglang.srt.models import dspark_minimax
from sglang.srt.models.dspark import DSparkDraftMixin, VanillaMarkov
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    "npu, enabled, expected",
    [
        (True, True, False),
        (True, False, False),
        (False, True, True),
        (False, False, False),
    ],
)
def test_markov_vocab_gather_skips_nvlink_on_npu(npu, enabled, expected):
    head = VanillaMarkov(vocab_size=32, markov_rank=4)
    draft = SimpleNamespace(
        is_nemotron_35_draft=False,
        supports_vocab_parallel_draft_logits=True,
        markov_head=head,
    )
    lm_head = SimpleNamespace(tp_size=8)
    with (
        patch("sglang.srt.models.dspark.is_npu", return_value=npu),
        envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.override(True),
        envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.override(enabled),
        patch.object(head, "configure_tp_shard") as configure,
    ):
        DSparkDraftMixin.attach_shared_modules(
            draft, embed_tokens=object(), lm_head=lm_head
        )
    configure.assert_called_once_with(lm_head=lm_head, prefer_nvlink=expected)


@pytest.mark.parametrize("local", [False, True])
def test_minimax_draft_checkpoint_vocabulary(local):
    config = SimpleNamespace(
        hidden_size=4,
        vocab_size=8,
        num_hidden_layers=1,
        block_size=3,
        markov_rank=2,
        markov_head_type="vanilla",
        enable_confidence_head=False,
        use_gemma_norm=False,
        rms_norm_eps=1e-6,
        dflash_config={"target_layer_ids": [0]},
    )
    if local:
        config.dspark_use_local_vocab = True
    with (
        patch.object(dspark_minimax, "layer_stack"),
        patch.object(
            dspark_minimax, "DSparkMiniMaxDecoder", return_value=nn.Identity()
        ),
        patch.object(dspark_minimax, "RMSNorm", return_value=nn.Identity()),
        patch.object(
            dspark_minimax, "ColumnParallelLinear", return_value=nn.Identity()
        ),
        patch.object(dspark_minimax, "MultimemAllGatherer"),
        patch.object(dspark_minimax, "recommended_max_tokens", return_value=1),
        patch.object(vocab, "get_embedding_tp_kwargs", return_value={}),
        patch.object(vocab, "VocabParallelEmbedding", return_value=nn.Embedding(8, 4)),
        patch.object(vocab, "ParallelLMHead", return_value=nn.Linear(4, 8, bias=False)),
        envs.SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT.override(False),
    ):
        model = dspark_minimax.DSparkMiniMaxDraftModel(config)
    assert model.draft_has_local_vocab is local
    assert getattr(model, "uses_own_vocab_modules", False) is local
    if not local:
        assert model.embed_tokens is None and model.lm_head is None
        return

    prefix = "language_model.model.dspark."
    tables = {
        prefix + name: torch.ones_like(param)
        for name, param in model.named_parameters()
    }
    head = tables.pop(prefix + "lm_head.weight")
    with pytest.raises(ValueError, match="Missing DSpark checkpoint tensors.*lm_head"):
        model.load_weights(tables.items())
    tables[prefix + "lm_head.weight"] = 2 * head
    model.load_weights(tables.items())
    torch.testing.assert_close(model.embed_tokens.weight, torch.ones(8, 4))
    torch.testing.assert_close(model.lm_head.weight, torch.full((8, 4), 2.0))

"""Check DSpark vocabulary selection and loading without a device process group."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import dspark_quarot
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


def _quarot_args(tmp_path):
    draft = tmp_path / "dspark"
    draft.mkdir()
    save_file({"global_rotation": torch.eye(4).roll(1, 0)}, tmp_path / "q.safetensors")
    description = {
        "optional": {"quarot": {"rotation_map": {"global_rotation": "q.safetensors"}}}
    }
    return dict(
        device="npu",
        glm_enabled=False,
        target_model_config=SimpleNamespace(
            model_path=tmp_path,
            hf_text_config=SimpleNamespace(
                architectures=["MiniMaxM3SparseForCausalLM"], hidden_size=4
            ),
        ),
        target_model=SimpleNamespace(
            quant_config=SimpleNamespace(
                get_name=lambda: "modelslim", quant_description=description
            )
        ),
        draft_model_config=SimpleNamespace(
            model_path=draft,
            hf_config=SimpleNamespace(architectures=["DSparkMiniMaxDraftModel"]),
            hf_quant_config={"quant_method": "mxfp8"},
        ),
    )


def test_quarot_selection(tmp_path):
    args = _quarot_args(tmp_path)
    build = dspark_quarot.build_dspark_quarot_config
    assert build(**{**args, "device": "cuda"}) is None
    with pytest.raises(ValueError, match="original model"):
        build(**args)
    desc = args["target_model"].quant_config.quant_description
    optional = desc.pop("optional")
    assert build(**args) is None
    desc["optional"] = optional
    desc["is_rot_used"] = False
    assert build(**args) is None
    del desc["is_rot_used"]
    args["draft_model_config"].hf_quant_config = {"quant_method": "fp8"}
    assert build(**args) is None
    args["target_model_config"].hf_text_config.architectures = ["GlmMoeDsaForCausalLM"]
    args["draft_model_config"] = None
    assert build(**args) is None
    args["glm_enabled"] = True
    with pytest.raises(ValueError, match="ModelSlim QuaRot"):
        build(**args)
    desc["is_rot_used"] = True
    plan = build(**args)
    plan.validate_draft(4, None)
    with pytest.raises(ValueError, match="draft quantization"):
        plan.validate_draft(4, SimpleNamespace(get_name=lambda: "mxfp8"))
    with pytest.raises(ValueError, match="hidden sizes"):
        plan.validate_draft(8, None)


def test_minimax_vocab_reads_only_original_tables(tmp_path):
    embed = "language_model.model.embed_tokens.weight"
    head = "language_model.lm_head.weight"
    weights = {
        embed: torch.ones(8, 4, dtype=torch.bfloat16),
        head: torch.full((8, 4), 2, dtype=torch.bfloat16),
    }
    mapping = {embed: "embed.safetensors", head: "head.safetensors"}
    for key, tensor in weights.items():
        save_file({key: tensor}, tmp_path / mapping[key])
    # Only the shards containing the two original tables need to be present.
    mapping["model.embed_tokens.weight"] = "unrelated.safetensors"
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": mapping}))
    plan = dspark_quarot.build_dspark_quarot_config(**_quarot_args(tmp_path))
    tables = dict(dspark_quarot.minimax_draft_vocab(plan, 8))
    prefix = "language_model.model.dspark."
    torch.testing.assert_close(tables[prefix + "embed_tokens.weight"], weights[embed])
    torch.testing.assert_close(tables[prefix + "lm_head.weight"], weights[head])

    del mapping[head]
    index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="Missing language_model.lm_head.weight"):
        list(dspark_quarot.minimax_draft_vocab(plan, 8))


@pytest.mark.parametrize("local", [False, True])
def test_minimax_draft_checkpoint_vocabulary(tmp_path, local):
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
        dflash_config={"target_layer_ids": list(range(5))},
    )
    plan = None
    if local:
        args = _quarot_args(tmp_path)
        vocab_weights = {
            "language_model.model.embed_tokens.weight": torch.ones(
                8, 4, dtype=torch.bfloat16
            ),
            "language_model.lm_head.weight": torch.full(
                (8, 4), 2, dtype=torch.bfloat16
            ),
        }
        save_file(vocab_weights, tmp_path / "vocab.safetensors")
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {"weight_map": dict.fromkeys(vocab_weights, "vocab.safetensors")}
            )
        )
        plan = dspark_quarot.build_dspark_quarot_config(**args)
        args["draft_model_config"].hf_config.dspark_use_local_vocab = True
        with pytest.raises(ValueError, match="unmodified"):
            dspark_quarot.build_dspark_quarot_config(**args)
    fc = nn.Linear(20, 2, bias=False)

    def load_second_shard(param, value):
        param.detach().copy_(value.chunk(2)[1])

    fc.weight.weight_loader = load_second_shard
    with (
        dspark_quarot.dspark_quarot_scope(plan),
        patch("sglang.srt.models.dspark.is_npu", return_value=True),
        patch.object(dspark_minimax, "layer_stack"),
        patch.object(
            dspark_minimax, "DSparkMiniMaxDecoder", return_value=nn.Identity()
        ),
        patch.object(dspark_minimax, "RMSNorm", return_value=nn.Identity()),
        patch.object(
            dspark_minimax,
            "ColumnParallelLinear",
            return_value=fc,
        ),
        patch.object(dspark_minimax, "MultimemAllGatherer"),
        patch.object(dspark_minimax, "recommended_max_tokens", return_value=1),
        patch.object(vocab, "get_embedding_tp_kwargs", return_value={}),
        patch.object(vocab, "VocabParallelEmbedding", return_value=nn.Embedding(8, 4)),
        patch.object(vocab, "ParallelLMHead", return_value=nn.Linear(4, 8, bias=False)),
        envs.SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT.override(False),
    ):
        model = dspark_minimax.DSparkMiniMaxDraftModel(
            config, quant_config=SimpleNamespace(get_name=lambda: "mxfp8")
        )
    assert dspark_quarot.get_dspark_quarot_config() is None
    assert model.use_draft_embedding_for_anchor is local
    assert getattr(model, "uses_own_vocab_modules", False) is local
    if not local:
        assert model.embed_tokens is None and model.lm_head is None
        return

    prefix = "language_model.model.dspark."
    tables = {
        prefix + name: torch.ones_like(param)
        for name, param in model.named_parameters()
        if name not in ("embed_tokens.weight", "lm_head.weight")
    }
    original = torch.arange(80, dtype=torch.bfloat16).reshape(4, 20)
    tables[prefix + "fc.weight"] = original.clone()
    expected = (original.float().reshape(4, 5, 4) @ torch.eye(4).roll(1, 0)).reshape(
        4, 20
    )
    for _ in range(2):
        model.load_weights(tables.items())
        torch.testing.assert_close(model.fc.weight, expected[2:])
        torch.testing.assert_close(tables[prefix + "fc.weight"], original)
    torch.testing.assert_close(model.embed_tokens.weight, torch.ones(8, 4))
    torch.testing.assert_close(model.lm_head.weight, torch.full((8, 4), 2.0))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

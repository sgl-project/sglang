"""Validate packed MLX weights before Qwen3's standard loaders slice or cast them."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.quantization.mlx_affine import MlxAffineInt4Config
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture
def checkpoint():
    class Model(nn.Module):
        load_weights = Qwen3ForCausalLM.load_weights

    model = Model()
    model.config = SimpleNamespace(tie_word_embeddings=True, vocab_size=5)
    model.pp_group = SimpleNamespace(is_last_rank=True)
    model.quant_config = MlxAffineInt4Config.from_config({"bits": 4, "group_size": 64})
    attrs = dict(params_dtype=torch.bfloat16, quant_config=model.quant_config)
    model.model = nn.Module()
    model.model.embed_tokens = VocabParallelEmbedding(5, 128, enable_tp=False, **attrs)
    model.lm_head = model.model.embed_tokens
    model.model.qkv_proj = QKVParallelLinear(
        128, 8, 4, 1, bias=False, parallel_group="replicated", **attrs
    )
    model.model.gate_up_proj = MergedColumnParallelLinear(
        128, [64, 64], bias=False, parallel_group="replicated", **attrs
    )
    weights = {}
    modules = [
        ("embed_tokens", 5),
        ("q_proj", 32),
        ("k_proj", 8),
        ("v_proj", 8),
        ("gate_proj", 64),
        ("up_proj", 64),
    ]
    for i, (name, rows) in enumerate(modules):
        prefix = f"model.{name}."
        words = torch.arange(rows * 16, dtype=torch.int64).view(rows, 16)
        weights[prefix + "weight"] = (words + 0xFED00000 + 2048 * i).to(torch.uint32)
        weights[prefix + "scales"] = torch.full(
            (rows, 2), i + 0.25, dtype=torch.bfloat16
        )
        weights[prefix + "biases"] = torch.full(
            (rows, 2), -i - 0.5, dtype=torch.bfloat16
        )
    return model, weights


def test_packed_qkv_mlp_and_tied_padded_vocab(checkpoint):
    model, weights = checkpoint
    model.load_weights(weights.items())
    vocab = model.model.embed_tokens
    assert vocab is model.lm_head
    assert should_apply_lm_head_quant_method(model.lm_head, vocab.quant_method)
    for attr in ("weight", "scales", "biases"):
        actual = getattr(vocab, attr).detach()
        expected = weights[f"model.embed_tokens.{attr}"]
        assert actual.dtype == expected.dtype
        assert torch.equal(actual[:5], expected)
        for layer, projections in (
            (model.model.qkv_proj, ("q_proj", "k_proj", "v_proj")),
            (model.model.gate_up_proj, ("gate_proj", "up_proj")),
        ):
            actual = getattr(layer, attr).detach()
            expected = torch.cat([weights[f"model.{p}.{attr}"] for p in projections])
            assert actual.dtype == expected.dtype
            assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("name", "tensor", "error"),
    [
        ("model.embed_tokens.biases", None, "Missing"),
        ("model.v_proj.scales", None, "Missing"),
        ("model.q_proj.weight", torch.zeros(32, 16, dtype=torch.int32), "expects"),
        ("model.k_proj.biases", torch.zeros(8, 2, dtype=torch.float16), "expects"),
        (
            "model.embed_tokens.weight",
            torch.zeros(5, 128, dtype=torch.bfloat16),
            "expects",
        ),
        ("model.gate_proj.weight", torch.zeros(65, 16, dtype=torch.uint32), "expects"),
        ("lm_head.weight", torch.zeros(5, 16, dtype=torch.uint32), "Unexpected"),
    ],
)
def test_reject_invalid_tensor(checkpoint, name, tensor, error):
    model, weights = checkpoint
    if tensor is None:
        del weights[name]
    else:
        weights[name] = tensor
    with pytest.raises(ValueError, match=error):
        model.load_weights(weights.items())


def test_reject_duplicate_shard(checkpoint):
    model, weights = checkpoint
    name = "model.k_proj.weight"
    with pytest.raises(ValueError, match="duplicate"):
        model.load_weights([*weights.items(), (name, weights[name])])


@pytest.mark.parametrize(
    "override",
    [
        {"bits": 4.0},
        {"group_size": 128},
        {"bits": 8},
        {"mode": "mxfp4"},
        {"model.layers.0.mlp.up_proj": {"bits": 8}},
        {"quant_method": "awq"},
    ],
)
def test_reject_unsupported_metadata(override):
    with pytest.raises(ValueError, match="requires a prepacked affine checkpoint"):
        MlxAffineInt4Config.from_config({"bits": 4, "group_size": 64, **override})


def test_online_update_rejects_subset_before_writing(checkpoint):
    model, weights = checkpoint
    model.load_weights(weights.items())
    before = model.model.qkv_proj.scales.detach().clone()
    name = "model.q_proj.scales"
    updater = WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=lambda **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    with patch(
        "sglang.srt.weight_cache.utils.get_model",
        return_value=SimpleNamespace(weight_cache_mode="off"),
    ):
        success, msg = updater.load_weights_from_distributed(
            [(name, torch.full_like(weights[name], 8))]
        )
    assert not success and "complete packed checkpoint" in msg
    assert torch.equal(model.model.qkv_proj.scales, before)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

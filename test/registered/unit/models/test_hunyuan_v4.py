import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.srt.layers.rotary_embedding import factory as rope_factory
from sglang.srt.layers.rotary_embedding.factory import get_rope
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.models import hunyuan_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def _publish_fake_bags(monkeypatch, context_length=32768, steps=2, draft=3):
    monkeypatch.setattr(
        load_model_utils,
        "get_model",
        lambda: SimpleNamespace(context_length=context_length),
    )
    monkeypatch.setattr(
        load_model_utils,
        "get_spec",
        lambda: SimpleNamespace(
            speculative_num_steps=steps, speculative_num_draft_tokens=draft
        ),
    )


def _rope(max_position, head_size=36, rotary_dim=36, base=10000.0):
    return get_rope(
        head_size,
        rotary_dim,
        max_position,
        base,
        is_neox_style=True,
        dtype=torch.float32,
    )


def test_reserve_rope_cache_expands_text_rope_but_skips_mm_towers(monkeypatch):
    monkeypatch.setattr(rope_factory, "_ROPE_DICT", {})
    _publish_fake_bags(monkeypatch)
    model = nn.Module()
    model.visual = nn.Module()
    model.visual.rotary_emb = _rope(129)  # HYV4VisionTransformer 2D RoPE
    model.vision_model = nn.Module()
    model.vision_model.rotary_emb = _rope(8192)
    model.audio_tower = nn.Module()
    model.audio_tower.rotary_emb = _rope(512)
    text = nn.Module()
    text.rotary_emb = get_rope(64, 64, 1024, 10000.0, dtype=torch.float32)
    model.model = text

    load_model_utils.reserve_rope_cache_for_long_sequences(model, None)

    for tower, own_max in (
        (model.visual, 129),
        (model.vision_model, 8192),
        (model.audio_tower, 512),
    ):
        assert tower.rotary_emb.max_position_embeddings == own_max
        assert tower.rotary_emb.cos_sin_cache.shape[0] == own_max

    expected = load_model_utils.resolve_rope_cache_reserve_length(1024)
    assert expected == (32768 + 2 * 3 * 2 + 256 + 127) // 128 * 128
    assert text.rotary_emb.cos_sin_cache.shape[0] == expected
    assert text.rotary_emb.max_position_embeddings == 1024  # grown, not reset


def test_resolve_rope_cache_reserve_length_context_variants(monkeypatch):
    _publish_fake_bags(monkeypatch)
    assert load_model_utils.resolve_rope_cache_reserve_length(999) == 33152

    # context_length unset -> model_config.context_len
    _publish_fake_bags(monkeypatch, context_length=None)
    cfg = SimpleNamespace(context_len=8192, hf_text_config=None)
    assert load_model_utils.resolve_rope_cache_reserve_length(4096, cfg) == 8576

    # Unpublished runtime context falls back to the declared maximum
    monkeypatch.setattr(
        load_model_utils,
        "get_model",
        lambda: (_ for _ in ()).throw(ValueError("not published")),
    )
    assert load_model_utils.resolve_rope_cache_reserve_length(1048576) == 1048576


def test_hyv4_rope_max_position_default_bounded_yarn_preserved(monkeypatch):
    _publish_fake_bags(monkeypatch, context_length=32768)
    default_params = {"rope_type": "default", "rope_theta": 10000.0}
    bounded = hunyuan_v4.resolve_hyv4_rope_max_position(default_params, 1048576)
    assert bounded == 33152 and bounded < 1048576

    # Faithfulness: bounded table is bit-exact against the full-length table
    full = _rope(65536, 64, 32)
    short = _rope(bounded, 64, 32)
    assert torch.equal(short.cos_sin_cache, full.cos_sin_cache[:bounded])

    yarn = {"rope_type": "yarn", "rope_theta": 10000.0}
    assert hunyuan_v4.resolve_hyv4_rope_max_position(yarn, 1048576) == 1048576


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

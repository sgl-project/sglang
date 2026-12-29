# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness of the fused Qwen-VL vision Q/K RoPE against the eager chain."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_fused_vision_rope_bitexact,
    fused_vision_rope_bitexact,
)
from sglang.multimodal_gen.runtime.models.encoders import qwen_vl_vision
from sglang.srt.layers.attention import vision
from sglang.srt.layers.attention.vision import (
    _apply_rotary_pos_emb_eager,
    apply_rotary_pos_emb_vision,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    fresh = BitExactFusionGate("test Qwen-VL vision RoPE", per_signature=True)
    monkeypatch.setattr(vision, "_VISION_ROPE_BITEXACT", fresh)
    return fresh


def _inputs(tokens, heads, kv_heads, head_dim, dtype, cos_dtype, strided=False):
    if strided:
        qkv = torch.randn(tokens, 3, heads, head_dim, device="cuda", dtype=dtype)
        q, k, _ = qkv.unbind(1)
    else:
        q = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
        k = torch.randn(tokens, kv_heads, head_dim, device="cuda", dtype=dtype)
    angles = torch.randn(tokens, head_dim // 2, device="cuda", dtype=torch.float32)
    angles = torch.cat((angles, angles), dim=-1)
    return q, k, angles.cos().to(cos_dtype), angles.sin().to(cos_dtype)


def _bits_equal(left, right):
    return all(
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(left, right, strict=True)
    )


@pytest.mark.parametrize(
    "tokens,heads,head_dim,dtype,cos_dtype,strided",
    [
        (1, 16, 72, torch.bfloat16, torch.float32, False),
        (7, 16, 72, torch.bfloat16, torch.float32, False),
        (257, 16, 72, torch.bfloat16, torch.float32, False),
        (1024, 16, 72, torch.bfloat16, torch.float32, True),
        (333, 16, 80, torch.bfloat16, torch.float32, False),
        (1024, 16, 80, torch.bfloat16, torch.float32, True),
        (64, 16, 64, torch.bfloat16, torch.float32, False),
        (64, 16, 128, torch.bfloat16, torch.float32, False),
        (128, 16, 72, torch.float16, torch.float32, False),
        (128, 16, 72, torch.bfloat16, torch.bfloat16, False),
    ],
)
def test_kernel_matches_eager(tokens, heads, head_dim, dtype, cos_dtype, strided):
    q, k, cos, sin = _inputs(tokens, heads, heads, head_dim, dtype, cos_dtype, strided)
    assert can_use_fused_vision_rope_bitexact(q, k, cos, sin)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    actual = fused_vision_rope_bitexact(q, k, cos, sin)
    assert _bits_equal(actual, expected)
    if strided:
        assert actual[0].is_contiguous() and actual[1].is_contiguous()


def test_gqa_kernel_matches_eager():
    q, k, cos, sin = _inputs(128, 16, 4, 128, torch.bfloat16, torch.float32)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    assert _bits_equal(fused_vision_rope_bitexact(q, k, cos, sin), expected)


def test_mixed_magnitudes_and_zero_cos_sin_match_eager():
    q, k, cos, sin = _inputs(96, 16, 16, 72, torch.bfloat16, torch.float32)
    q[0, :, :] = 0.0
    k[-1] *= 64.0
    cos[3].zero_()
    sin[5].fill_(1.0)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    assert _bits_equal(fused_vision_rope_bitexact(q, k, cos, sin), expected)


def test_gate_verifies_then_fuses(monkeypatch):
    calls = []
    real = fused_vision_rope_bitexact

    def spy(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(vision, "fused_vision_rope_bitexact", spy)
    q, k, cos, sin = _inputs(256, 16, 16, 72, torch.bfloat16, torch.float32, True)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    out = apply_rotary_pos_emb_vision(
        q, k, cos, sin, use_eager=True, allow_fused=False, bit_exact=True
    )
    assert _bits_equal(out, expected)
    assert vision._VISION_ROPE_BITEXACT.verified
    assert calls == [1]
    # Verified signature runs the fused kernel alone.
    out = apply_rotary_pos_emb_vision(
        q, k, cos, sin, use_eager=True, allow_fused=False, bit_exact=True
    )
    assert _bits_equal(out, expected)
    assert calls == [1, 1]


def test_gate_disables_on_mismatch(monkeypatch):
    def wrong(q, k, cos, sin):
        out_q, out_k = fused_vision_rope_bitexact(q, k, cos, sin)
        return out_q.clone(), out_k.clone() + 1.0

    monkeypatch.setattr(vision, "fused_vision_rope_bitexact", wrong)
    q, k, cos, sin = _inputs(64, 16, 16, 72, torch.bfloat16, torch.float32)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    out = apply_rotary_pos_emb_vision(
        q, k, cos, sin, use_eager=True, allow_fused=False, bit_exact=True
    )
    assert _bits_equal(out, expected)
    assert vision._VISION_ROPE_BITEXACT.disabled


def test_bit_exact_flag_not_set_stays_eager():
    q, k, cos, sin = _inputs(64, 16, 16, 72, torch.bfloat16, torch.float32)
    expected = _apply_rotary_pos_emb_eager(q, k, cos, sin)
    out = apply_rotary_pos_emb_vision(q, k, cos, sin, use_eager=True, allow_fused=False)
    assert _bits_equal(out, expected)
    assert not vision._VISION_ROPE_BITEXACT.verified


def test_rejects_unsupported_inputs():
    q, k, cos, sin = _inputs(64, 16, 16, 72, torch.bfloat16, torch.float32)
    assert not can_use_fused_vision_rope_bitexact(q.float(), k.float(), cos, sin)
    assert not can_use_fused_vision_rope_bitexact(q, k, cos, sin.clone()[::2])
    assert not can_use_fused_vision_rope_bitexact(q, k, cos, sin.t().contiguous().t())
    assert not can_use_fused_vision_rope_bitexact(q[:, :, :71], k[:, :, :71], cos, sin)
    assert not can_use_fused_vision_rope_bitexact(q, k, cos[:, :36], sin[:, :36])


def test_qwen_vl_vision_attention_requests_bit_exact_rotary(monkeypatch):
    captured = {}

    class FakeVisionAttention:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(qwen_vl_vision, "VisionAttention", FakeVisionAttention)
    monkeypatch.setattr(
        qwen_vl_vision, "_vision_qkv_backend", lambda **kwargs: FakeVisionAttention()
    )
    monkeypatch.setattr(
        qwen_vl_vision, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1)
    )
    cfg = SimpleNamespace(hidden_size=1280, num_heads=16)
    qwen_vl_vision.qwen_vl_vision_attention(
        cfg,
        prefix="visual.blocks.0.attn",
        model_name="Qwen2.5-VL",
        allow_autotune=False,
    )
    assert captured["eager_rotary"] is True
    assert captured["bit_exact_rotary"] is True

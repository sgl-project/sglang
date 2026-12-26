# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness of the fused Qwen-VL text M-RoPE kernel against eager."""

import pytest
import torch

import sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope as qwen_vl_rope
from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_fused_qwen_vl_mrope,
    fused_qwen_vl_mrope,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope import (
    apply_qwen_vl_text_rope,
)
from sglang.srt.layers.rotary_embedding import get_rope

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def gate(monkeypatch):
    fresh = BitExactFusionGate("test Qwen-VL encoder M-RoPE", per_signature=True)
    monkeypatch.setattr(qwen_vl_rope, "_MROPE_GATE", fresh)
    return fresh


def _rope(head_dim, section, *, interleaved, rotary_dim=None):
    return get_rope(
        head_size=head_dim,
        rotary_dim=head_dim if rotary_dim is None else rotary_dim,
        max_position=2048,
        base=1_000_000.0,
        is_neox_style=True,
        rope_scaling={
            "rope_type": "default",
            "rope_theta": 1_000_000.0,
            "mrope_section": list(section),
            "mrope_interleaved": interleaved,
        },
    ).cuda()


def _positions(batch, seq, *, mixed=True):
    t = torch.arange(seq, device="cuda").unsqueeze(0).expand(batch, seq)
    if mixed:
        h = (t * 3 + 7) % 1000
        w = (t * 5 + 13) % 1000
    else:
        h = t
        w = t
    return torch.stack([t, h, w], 0).to(torch.long).contiguous()


def _bits_equal(left, right):
    return all(
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
        )
        for a, b in zip(left, right, strict=True)
    )


def _sig(query, key, rotary_dim):
    batch, hq, seq, head_dim = query.shape
    return (
        batch,
        seq,
        hq,
        key.shape[1],
        head_dim,
        rotary_dim,
        query.stride(),
        key.stride(),
        query.dtype,
        query.device,
    )


@pytest.mark.parametrize(
    ("batch", "seq", "hq", "hk", "interleaved", "section", "rotary_dim"),
    [
        (1, 256, 28, 4, False, [16, 24, 24], None),  # Qwen2.5-VL-7B text tower
        (2, 96, 16, 2, False, [16, 24, 24], None),  # Qwen2.5-VL-3B, batched
        (1, 192, 32, 8, True, [16, 8, 8], 64),  # Qwen3.5 interleaved, partial
        (1, 64, 8, 8, True, [16, 24, 24], None),  # interleaved, full rotary
    ],
)
@pytest.mark.parametrize("mixed_axes", [True, False])
def test_fused_mrope_matches_eager_bitwise(
    gate, batch, seq, hq, hk, interleaved, section, rotary_dim, mixed_axes
):
    torch.manual_seed(0)
    head_dim = 128
    rope = _rope(head_dim, section, interleaved=interleaved, rotary_dim=rotary_dim)
    query = torch.randn(batch, hq, seq, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(batch, hk, seq, head_dim, device="cuda", dtype=torch.bfloat16)
    position_ids = _positions(batch, seq, mixed=mixed_axes)
    positions = position_ids.reshape(3, -1)

    assert can_use_fused_qwen_vl_mrope(rope, positions, query, key)
    expected = qwen_vl_rope._apply_qwen_vl_text_rope_native(rope, positions, query, key)
    actual = apply_qwen_vl_text_rope(rope, position_ids, query, key)

    assert _bits_equal(actual, expected)
    assert gate.is_verified(_sig(query, key, rope.rotary_dim))
    assert not gate.disabled

    out_q, out_k = fused_qwen_vl_mrope(
        query, key, rope.cos_sin_cache, positions, rope.axis_map, rope.rotary_dim
    )
    out_q = out_q.view(batch, seq, hq, head_dim).transpose(1, 2)
    out_k = out_k.view(batch, seq, hk, head_dim).transpose(1, 2)
    assert _bits_equal((out_q, out_k), expected)


def test_mixed_axes_change_the_rotation(gate):
    torch.manual_seed(0)
    rope = _rope(128, [16, 24, 24], interleaved=False)
    query = torch.randn(1, 4, 64, 128, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
    mixed = apply_qwen_vl_text_rope(rope, _positions(1, 64, mixed=True), query, key)
    uniform = apply_qwen_vl_text_rope(rope, _positions(1, 64, mixed=False), query, key)
    assert not torch.equal(mixed[0], uniform[0])
    assert not torch.equal(mixed[1], uniform[1])


def test_fused_mrope_accepts_strided_q_and_rejects_unsupported(gate):
    torch.manual_seed(0)
    rope = _rope(128, [16, 8, 8], interleaved=True, rotary_dim=64)
    padded = torch.randn(1, 64, 8, 256, device="cuda", dtype=torch.bfloat16)
    query = padded.chunk(2, dim=-1)[0].transpose(1, 2)
    key = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.bfloat16)
    position_ids = _positions(1, 64)
    positions = position_ids.reshape(3, -1)

    assert query.stride(-1) == 1 and query.stride(1) == 256
    expected = qwen_vl_rope._apply_qwen_vl_text_rope_native(rope, positions, query, key)
    actual = apply_qwen_vl_text_rope(rope, position_ids, query, key)
    assert _bits_equal(actual, expected)
    assert gate.is_verified(_sig(query, key, rope.rotary_dim))

    fp32_query = torch.randn(1, 2, 64, 128, device="cuda", dtype=torch.float32)
    assert not can_use_fused_qwen_vl_mrope(rope, positions, fp32_query, fp32_query)

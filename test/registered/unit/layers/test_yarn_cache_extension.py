import math
import sys

import pytest
import torch
from torch.testing import assert_close

from sglang.srt.layers.rotary_embedding import base, factory, rope_variant
from sglang.srt.layers.rotary_embedding.yarn import deepseek_yarn_inv_freq
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize("kind", ("yarn", "deepseek_yarn", "mrope"))
@pytest.mark.parametrize("factor", (1.0, 2.0))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_cache_extension(monkeypatch, kind, factor, dtype):
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(rope_variant, "get_device", lambda: "cpu")
    monkeypatch.setattr(rope_variant, "_is_npu", True)
    monkeypatch.setattr(factory, "_ROPE_DICT", {})
    scaling = {"rope_type": kind, "factor": factor, "attn_factor": 1.3}
    if kind == "mrope":
        scaling.update(rope_type="yarn", mrope_section=[16, 8, 8])
    rope = factory.get_rope(
        head_size=64,
        rotary_dim=64,
        max_position=4096,
        base=10000,
        dtype=torch.float32,
        rope_scaling=scaling,
    )
    rope.cos_sin_cache = rope.cos_sin_cache.to(dtype)
    prefix = rope.cos_sin_cache.clone()
    for needed in (len(prefix) - 1, len(prefix), len(prefix) + 256):
        rope._ensure_cos_sin_cache_length(needed)
        assert len(rope.cos_sin_cache) > needed
        assert rope.max_position_embeddings == 4096
        positions = torch.arange(len(rope.cos_sin_cache), dtype=torch.float32)
        phase = torch.outer(positions, rope._compute_inv_freq(factor))
        expected = torch.cat((phase.cos(), phase.sin()), dim=-1) * rope.mscale
        assert_close(rope.cos_sin_cache, expected.to(dtype), rtol=0, atol=0)
        assert torch.equal(rope.cos_sin_cache[: len(prefix)], prefix)
        if kind == "deepseek_yarn":
            assert_close(rope.cos_cached_total, expected[:, :32].repeat(1, 2))
            assert_close(rope.sin_cached_total, expected[:, 32:].repeat(1, 2))


@pytest.mark.parametrize("is_neox_style", (True, False))
@pytest.mark.parametrize("rotary_dim", (32, 64))
def test_deepseek_yarn_rotation_matches_fp32_reference(
    monkeypatch, is_neox_style, rotary_dim
):
    """Apply cached phases with explicit FP32 pairs and preserve input shapes."""
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(rope_variant, "get_device", lambda: "cpu")
    monkeypatch.setattr(rope_variant, "npu_rope_ops", None, raising=False)
    monkeypatch.setattr(factory, "_ROPE_DICT", {})
    rope = factory.get_rope(
        head_size=64,
        rotary_dim=rotary_dim,
        max_position=64,
        base=10000,
        is_neox_style=is_neox_style,
        dtype=torch.float32,
        rope_scaling={
            "rope_type": "deepseek_yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 64,
        },
    )
    positions = torch.tensor([0, 18, 76, 123])
    offsets = torch.tensor([1, 2, 3, 5])
    rng = torch.Generator().manual_seed(0)
    query = torch.randn(4, 4, 64, dtype=torch.float32, generator=rng)
    key = torch.randn(4, 1, 64, dtype=torch.float32, generator=rng)
    cos, sin = rope.cos_sin_cache[positions + offsets, None].float().chunk(2, dim=-1)

    def rotate(tensor):
        rotary = tensor[..., :rotary_dim]
        if is_neox_style:
            first, second = rotary.chunk(2, dim=-1)
        else:
            first, second = rotary[..., ::2], rotary[..., 1::2]
        rotated_first = first * cos - second * sin
        rotated_second = first * sin + second * cos
        if is_neox_style:
            rotated = torch.cat((rotated_first, rotated_second), dim=-1)
        else:
            rotated = torch.stack((rotated_first, rotated_second), dim=-1).flatten(-2)
        return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)

    expected_q, expected_k = rotate(query), rotate(key)
    # The DeepSeek native path accepts batched inputs. NPU callers use [T, H, D].
    native_q, native_k = rope.forward_native(
        positions[None], query[None], key[None], offsets[None]
    )
    actual_q, actual_k = rope.forward_npu(positions, query, key, offsets)

    assert_close(native_q, expected_q[None])
    assert_close(native_k, expected_k[None])
    assert_close(actual_q, expected_q)
    assert_close(actual_k, expected_k)
    for actual, original in (
        (actual_q, query),
        (actual_k, key),
        (native_q, query[None]),
        (native_k, key[None]),
    ):
        assert_close(
            actual[..., rotary_dim:], original[..., rotary_dim:], rtol=0, atol=0
        )


def test_deepseek_yarn_cache_matches_fp32_formula(monkeypatch):
    """Catch wrong frequency ramps, original context lengths, or amplitude scaling."""
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(rope_variant, "get_device", lambda: "cpu")
    monkeypatch.setattr(factory, "_ROPE_DICT", {})
    theta, rotary_dim, original_length, factor = 10000, 64, 256, 4.0
    attn_factor, mscale, mscale_all_dim = 1.1, 1.0, 0.5
    rope = factory.get_rope(
        head_size=64,
        rotary_dim=rotary_dim,
        max_position=2048,
        base=theta,
        dtype=torch.float32,
        rope_scaling={
            "rope_type": "deepseek_yarn",
            "factor": factor,
            "original_max_position_embeddings": original_length,
            "attn_factor": attn_factor,
            "mscale": mscale,
            "mscale_all_dim": mscale_all_dim,
        },
    )

    # Solve original_length / (2 * pi * theta ** (2 * i / rotary_dim))
    # for the frequency pair at 32 rotations and at one rotation.
    wavelengths = original_length / math.tau
    pairs_per_log_base = rotary_dim / (2 * math.log(theta))
    low = max(0, math.floor(math.log(wavelengths / 32) * pairs_per_log_base))
    high = min(rotary_dim - 1, math.ceil(math.log(wavelengths) * pairs_per_log_base))
    pairs = torch.arange(rotary_dim // 2, dtype=torch.float32)
    unscaled_inv_freq = theta ** (-2 * pairs / rotary_dim)
    interpolation = ((pairs - low) / (high - low)).clamp(0, 1)
    inv_freq = unscaled_inv_freq * (1 - interpolation + interpolation / factor)
    log_scale = 0.1 * math.log(factor)
    amplitude = (
        attn_factor * (1 + mscale * log_scale) / (1 + mscale_all_dim * log_scale)
    )
    phases = torch.arange(int(original_length * factor), dtype=torch.float32)[:, None]
    phases = phases * inv_freq
    expected = amplitude * torch.cat((phases.cos(), phases.sin()), dim=-1)

    # FP32 rounding in inverse frequencies can shift late phases by a few ULPs.
    assert_close(rope.cos_sin_cache, expected, rtol=0, atol=7e-5)


def test_lerope_refresh_rebuilds_grown_rows(monkeypatch):
    """A LeRoPE refresh after the table grew past its built length (startup reserve)
    rebuilds every row in place, the appended tail included."""
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    rope = rope_variant.DeepseekScalingRotaryEmbedding(
        head_size=64,
        rotary_dim=64,
        max_position_embeddings=512,
        base=10000,
        is_neox_style=False,
        scaling_factor=4.0,
        dtype=torch.float32,
        device="cpu",
    )
    rope._ensure_cos_sin_cache_length(len(rope.cos_sin_cache) + 256)
    address = rope.cos_sin_cache.data_ptr()
    alpha = torch.linspace(-0.5, 0.5, 32)

    rope.set_lerope_alpha(alpha)

    inv_freq = deepseek_yarn_inv_freq(
        base=10000,
        rotary_dim=64,
        max_position_embeddings=512,
        scaling_factor=4.0,
        beta_fast=32,
        beta_slow=1,
        extrapolation_factor=1,
        device="cpu",
        lerope_alpha=alpha,
    )
    tail = len(rope.cos_sin_cache) - 1
    phase = tail * inv_freq
    expected = torch.cat((phase.cos(), phase.sin())) * rope.mscale
    assert rope.cos_sin_cache.data_ptr() == address
    assert_close(rope.cos_sin_cache[tail], expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

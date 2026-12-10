import sys

import pytest
import torch
from torch.testing import assert_close

from sglang.srt.layers.rotary_embedding import base, factory, rope_variant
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


@pytest.mark.parametrize("factor", [1.0, 4.0])
def test_lerope_preserves_yarn_blend_and_cache_identity(monkeypatch, factor):
    from sglang.srt.layers.rotary_embedding.yarn import (
        yarn_find_correction_range,
        yarn_linear_ramp_mask,
    )

    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(rope_variant, "_is_npu", False)
    rope = rope_variant.DeepseekScalingRotaryEmbedding(
        64, 64, 128, 10000, False, factor, torch.float32, device="cpu"
    )
    cache = rope.cos_sin_cache
    original = cache.clone()
    alpha = torch.linspace(-0.5, 0.5, 32)
    rope.set_lerope_alpha(alpha)
    # Preserve upstream's operation order: scale both frequencies before blending.
    pos = 10000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64)
    scale = alpha.exp()
    low, high = yarn_find_correction_range(32, 1, 64, 10000, 128)
    mask = 1 - yarn_linear_ramp_mask(low, high, 32, torch.float32)
    expected = (1 / (factor * pos) * scale) * (1 - mask) + (1 / pos * scale) * mask
    assert_close(rope._compute_inv_freq(factor), expected, rtol=0, atol=0)
    assert rope.cos_sin_cache is cache
    phase = torch.outer(torch.arange(len(cache), dtype=torch.float32), expected)
    assert_close(
        cache,
        torch.cat((phase.cos(), phase.sin()), dim=-1) * rope.mscale,
        rtol=0,
        atol=0,
    )
    assert not torch.equal(cache, original)
    rope.set_lerope_alpha(torch.zeros(32))
    assert_close(cache, original, rtol=0, atol=0)


def test_lerope_reload_refreshes_the_reserved_rows_in_place(monkeypatch):
    """A weight reload refreshes LeRoPE on a cache the startup reserve extended."""
    monkeypatch.setattr(base, "_is_cpu", True)
    monkeypatch.setattr(base, "publish_role", lambda: None)
    monkeypatch.setattr(rope_variant, "get_device", lambda: "cpu")
    monkeypatch.setattr(factory, "_ROPE_DICT", {})

    def startup(alpha):
        factory._ROPE_DICT.clear()
        rope = factory.get_rope(
            head_size=64,
            rotary_dim=64,
            max_position=4096,
            base=10000,
            dtype=torch.float32,
            rope_scaling={
                "rope_type": "deepseek_yarn",
                "factor": 2.0,
                "attn_factor": 1.3,
            },
        )
        rope.set_lerope_alpha(alpha)
        rope._ensure_cos_sin_cache_length(len(rope.cos_sin_cache) + 256)
        return rope

    alphas = torch.rand(2, 32, generator=torch.Generator().manual_seed(0)) / 4
    rope = startup(alphas[0])
    cache = rope.cos_sin_cache
    rope.set_lerope_alpha(alphas[1])
    # Captured CUDA graphs keep reading the same tensor.
    assert rope.cos_sin_cache.data_ptr() == cache.data_ptr()
    assert torch.equal(rope.cos_sin_cache, startup(alphas[1]).cos_sin_cache)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

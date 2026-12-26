# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wan2.2-Animate-2 RoPE/QKV fusion, FFN residual chaining, and lazy block_mask."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.wan_animate_2 import (
    WanAnimate2Transformer3DModel,
)
from sglang.multimodal_gen.runtime.models.dits.wan_animate_2_block import (
    WanAnimate2TransformerBlock,
    _apply_qk_rope_fast,
    _apply_rope_interleaved,
    _InContextLayout,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_apply_qk_rope_fast_matches_interleaved_cpu(dtype):
    torch.manual_seed(0)
    b, s, h, d = 1, 16, 4, 32
    q = torch.randn(b, s, h, d, dtype=dtype)
    k = torch.randn(b, s, h, d, dtype=dtype)
    angles = torch.randn(s, d // 2, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    cache = torch.cat([cos, sin], dim=-1).contiguous()

    q_fast, k_fast = _apply_qk_rope_fast(q, k, cos, sin, cache)
    q_ref = _apply_rope_interleaved(q, cos, sin)
    k_ref = _apply_rope_interleaved(k, cos, sin)
    assert torch.equal(q_fast, q_ref)
    assert torch.equal(k_fast, k_ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_apply_qk_rope_fast_matches_fp64_oracle_cuda(dtype):
    torch.manual_seed(42)
    b, s, h, d = 1, 128, 8, 64
    q = torch.randn(b, s, h, d, device="cuda", dtype=dtype)
    k = torch.randn(b, s, h, d, device="cuda", dtype=dtype)
    angles = torch.randn(s, d // 2, device="cuda", dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    cache = torch.cat([cos, sin], dim=-1).contiguous()

    q_fast, k_fast = _apply_qk_rope_fast(q, k, cos, sin, cache)
    q_ref = _apply_rope_interleaved(q, cos, sin)
    k_ref = _apply_rope_interleaved(k, cos, sin)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(q_fast, q_ref, atol=atol, rtol=1e-2)
    torch.testing.assert_close(k_fast, k_ref, atol=atol, rtol=1e-2)


def test_rope_cos_sin_cache_lru_and_contents():
    model = WanAnimate2Transformer3DModel.__new__(WanAnimate2Transformer3DModel)
    cos = torch.ones(8, 16, dtype=torch.float32)
    sin = torch.zeros(8, 16, dtype=torch.float32)
    c1 = model._rope_cos_sin_cache(cos, sin)
    c2 = model._rope_cos_sin_cache(cos, sin)
    assert c1 is c2
    assert c1.shape == (8, 32)
    assert torch.equal(c1[:, :16], cos)
    assert torch.equal(c1[:, 16:], sin)


def test_run_generation_blocks_chains_ffn_residual_and_skips_block_9():
    calls = []

    class _FakeBlock:
        chains_ffn_residual = True

        def __init__(self, idx: int):
            self.idx = idx

        def __call__(self, **kwargs):
            calls.append(
                (
                    self.idx,
                    kwargs["ffn_residual"] is not None,
                    kwargs["defer_ffn_residual"],
                )
            )
            x = kwargs["hidden_states"] + 1.0
            if kwargs["defer_ffn_residual"]:
                return x, (torch.ones_like(x), torch.ones(1, 1, x.shape[-1]))
            return x

    model = WanAnimate2Transformer3DModel.__new__(WanAnimate2Transformer3DModel)
    model.blocks = [_FakeBlock(i) for i in range(12)]
    layout = _InContextLayout(
        generation_video_grid=(2, 2, 2),
        reference_video_grid=(2, 2, 2),
        full_clip_grid=(2, 2, 2),
    )
    model._generation_video_rope = lambda f, h, w: (
        torch.ones(f * h * w, 4),
        torch.zeros(f * h * w, 4),
    )
    block_mask_called = []
    model._get_block_mask_from_layout = lambda lay: (
        block_mask_called.append(True) or "MASK"
    )

    ref_kv = SimpleNamespace(
        k={i: None for i in range(12)},
        v={i: None for i in range(12)},
        k_scale=None,
        v_scale=None,
    )
    hs = torch.zeros(1, 8, 8)
    with patch(
        "sglang.multimodal_gen.runtime.models.dits.wan_animate_2._split_attention_is_exact",
        return_value=True,
    ):
        out = model._run_generation_blocks(
            hs,
            encoder_hidden_states=torch.zeros(1, 4, 8),
            timestep_modulation=torch.zeros(1, 6, 8),
            layout=layout,
            reference_kv=ref_kv,
            is_unconditional=True,
        )

    # Lazy block_mask skipped when split attention is exact.
    assert block_mask_called == []
    # Block 9 skipped on unconditional branch; remaining 11 blocks chained cleanly.
    assert [c[0] for c in calls] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    assert calls[0] == (0, False, True)
    assert calls[-1] == (11, True, False)
    assert all(c[1] and c[2] for c in calls[1:-1])
    assert isinstance(out, torch.Tensor)


def test_forward_ref_uses_fused_qkv_rope_when_sp1():
    called = {}

    class _Stub:
        local_num_heads = 2

        def _modulate(self, tm):
            z = torch.zeros(1, 1, 8)
            return z, z, z, z, z, z

        def norm1(self, x, s, sc):
            return x

        def _qkv_rope(self, x, heads, cache):
            called["used_qkv_rope"] = True
            b, seq, _ = x.shape
            q = torch.ones(b, seq, heads, 4)
            k = torch.ones(b, seq, heads, 4) * 2
            v = torch.ones(b, seq, heads, 4) * 3
            return q, k, v, True

        def attn1(self, q, k, v, **kw):
            return q

        def _cross_and_ffn(self, hs, ao, enc, g, cs, csc, cg, dt, **kw):
            called["defer"] = kw.get("defer_ffn_residual", False)
            return hs

    stub = _Stub()
    k_cache, v_cache = {}, {}
    cos = torch.ones(6, 2)
    sin = torch.zeros(6, 2)
    cache = torch.cat([cos, sin], dim=-1)
    with patch(
        "sglang.multimodal_gen.runtime.models.dits.wan_animate_2_block.get_sp_world_size",
        return_value=1,
    ):
        WanAnimate2TransformerBlock.forward_ref(
            stub,
            hidden_states=torch.zeros(1, 6, 8),
            encoder_hidden_states=torch.zeros(1, 4, 8),
            timestep_modulation=torch.zeros(1, 6, 8),
            reference_video_rope_cos=cos,
            reference_video_rope_sin=sin,
            reference_video_num_tokens=6,
            index=0,
            k_cache=k_cache,
            v_cache=v_cache,
            reference_video_rope_cos_sin=cache,
        )
    assert called["used_qkv_rope"] is True
    assert called["defer"] is False
    assert 0 in k_cache and 0 in v_cache

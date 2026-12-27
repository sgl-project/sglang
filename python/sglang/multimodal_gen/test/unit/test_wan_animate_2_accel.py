# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.configs.models.dits.wan_animate_2 import WanAnimate2Config
from sglang.multimodal_gen.runtime.models.dits.wan_animate_2 import (
    WanAnimate2Transformer3DModel,
)
from sglang.multimodal_gen.runtime.models.dits.wan_animate_2_block import (
    WanAnimate2TransformerBlock,
    _apply_qk_rope_fast,
    _apply_rope_interleaved,
    _InContextLayout,
)
from sglang.multimodal_gen.runtime.models.dits.wan_animate_2_clip_conditioning import (
    WanAnimate2ReferenceKV,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.mark.parametrize(
    "device,dtype",
    [
        ("cpu", torch.bfloat16),
        ("cpu", torch.float16),
        ("cpu", torch.float32),
        pytest.param("cuda", torch.bfloat16, marks=requires_cuda),
        pytest.param("cuda", torch.float16, marks=requires_cuda),
    ],
)
def test_fast_rope_matches_interleaved(device, dtype):
    torch.manual_seed(42 if device == "cuda" else 0)
    seq, heads, dim = (128, 8, 64) if device == "cuda" else (16, 4, 32)
    q = torch.randn(1, seq, heads, dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    angles = torch.randn(seq, dim // 2, device=device, dtype=torch.float32)
    cos, sin = angles.cos(), angles.sin()
    refs = [_apply_rope_interleaved(x, cos, sin) for x in (q, k)]
    q_out, k_out = _apply_qk_rope_fast(q, k, cos, sin, torch.cat((cos, sin), dim=-1))
    for actual, expected in zip((q_out, k_out), refs, strict=True):
        if device == "cpu":
            assert torch.equal(actual, expected)
        else:
            atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            torch.testing.assert_close(actual, expected, atol=atol, rtol=1e-2)


@pytest.fixture
def model(single_process_model_parallel):
    config = WanAnimate2Config()
    config.arch_config.num_layers = 1
    with torch.device("meta"):
        return WanAnimate2Transformer3DModel(config)


def test_rope_cache_evicts_least_recently_used(model):
    tables = [(torch.randn(8, 16), torch.randn(8, 16)) for _ in range(5)]
    cached = [model._rope_cos_sin_cache(*pair) for pair in tables[:4]]
    assert torch.equal(cached[0], torch.cat(tables[0], dim=-1))
    assert model._rope_cos_sin_cache(*tables[0]) is cached[0]
    model._rope_cos_sin_cache(*tables[4])
    assert model._rope_cos_sin_cache(*tables[0]) is cached[0]
    assert model._rope_cos_sin_cache(*tables[1]) is not cached[1]


def test_run_generation_blocks_chains_ffn_residual_and_skips_block_9(model):
    calls = []

    class Block(torch.nn.Module):
        chains_ffn_residual = True

        def __init__(self, idx):
            super().__init__()
            self.idx = idx

        def forward(self, **kwargs):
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

    model.blocks = torch.nn.ModuleList(Block(i) for i in range(12))
    layout = _InContextLayout(
        generation_video_grid=(2, 2, 2),
        reference_video_grid=(2, 2, 2),
        full_clip_grid=(2, 2, 2),
    )
    hs = torch.zeros(1, 8, 8)
    with (
        patch.object(
            model,
            "_generation_video_rope",
            return_value=(torch.ones(8, 4), torch.zeros(8, 4)),
        ),
        patch.object(model, "_get_block_mask_from_layout") as build_mask,
        patch(
            "sglang.multimodal_gen.runtime.models.dits.wan_animate_2._split_attention_is_exact",
            return_value=True,
        ),
    ):
        out = model._run_generation_blocks(
            hs,
            encoder_hidden_states=torch.zeros(1, 4, 8),
            timestep_modulation=torch.zeros(1, 6, 8),
            layout=layout,
            reference_kv=WanAnimate2ReferenceKV(k={}, v={}),
            is_unconditional=True,
        )

    build_mask.assert_not_called()
    assert [c[0] for c in calls] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]
    assert calls[0] == (0, False, True)
    assert calls[-1] == (11, True, False)
    assert all(c[1] and c[2] for c in calls[1:-1])
    assert torch.equal(out, torch.full_like(hs, 11))


@pytest.mark.usefixtures("single_process_model_parallel")
def test_forward_ref_caches_fused_keys_and_values():
    block = WanAnimate2TransformerBlock(
        dim=8,
        ffn_dim=16,
        num_heads=2,
        cross_attn_norm=True,
        supported_attention_backends=WanAnimate2Transformer3DModel._supported_attention_backends,
    )
    k_cache, v_cache = {}, {}
    cos, sin = torch.ones(6, 2), torch.zeros(6, 2)
    cache = torch.cat((cos, sin), dim=-1)
    q, k, v = [torch.full((1, 6, 2, 4), value) for value in (1.0, 2.0, 3.0)]
    hidden = torch.zeros(1, 6, 8)
    with (
        patch(
            "sglang.multimodal_gen.runtime.models.dits.wan_animate_2_block.get_sp_world_size",
            return_value=1,
        ),
        patch.object(block, "_qkv_rope", return_value=(q, k, v, True)),
        patch.object(block.attn1, "forward", return_value=q),
        patch.object(block, "_cross_and_ffn", return_value=hidden) as finish,
    ):
        block.forward_ref(
            hidden_states=hidden,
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
    assert not finish.call_args.kwargs.get("defer_ffn_residual", False)
    assert torch.equal(k_cache[0], k)
    assert torch.equal(v_cache[0], v)

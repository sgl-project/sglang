# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SenseNova-U1 CUDA generation-path fusions."""

import sys

import pytest
import torch
from transformers import Qwen3Config
from transformers.cache_utils import DynamicCache

from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_neo_chat import (
    prepare_flash_kv_cache,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    _flash_or_sdpa,
    _precompute_3d_rope,
    _sdpa_attn_func,
    get_attn_backend,
    set_attn_backend,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=30, stage="base-b-diffusion-unit", runner_config="1-gpu-large"
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA GPU",
)


def _make_config(hq: int, hkv: int, num_layers: int = 2) -> Qwen3Config:
    cfg = Qwen3Config(
        hidden_size=hq * 128,
        intermediate_size=hq * 256,
        num_hidden_layers=num_layers,
        num_attention_heads=hq,
        num_key_value_heads=hkv,
        head_dim=128,
        attention_bias=False,
    )
    cfg.rope_theta = 5000000.0
    cfg.rope_theta_hw = 10000.0
    cfg.max_position_embeddings_hw = 10000
    return cfg


def _make_indexes(seq_len: int, device: torch.device) -> torch.Tensor:
    return torch.stack(
        [
            torch.full((seq_len,), 10, device=device, dtype=torch.long),
            torch.arange(seq_len, device=device, dtype=torch.long) // 16,
            torch.arange(seq_len, device=device, dtype=torch.long) % 16,
        ],
        dim=0,
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hq,hkv,seq_len", [(32, 8, 256), (4, 2, 65), (6, 1, 129)])
@torch.no_grad()
def test_sensenova_attention_forward_gen_fused_matches_eager(
    dtype: torch.dtype, hq: int, hkv: int, seq_len: int
) -> None:
    torch.manual_seed(0)
    device = torch.device("cuda")
    cfg = _make_config(hq, hkv, num_layers=1)
    attn = Qwen3Attention(cfg, layer_idx=0).eval().to(device=device, dtype=dtype)
    for p in attn.parameters():
        p.normal_(mean=0.0, std=0.02)

    hidden = torch.randn(1, seq_len, cfg.hidden_size, dtype=dtype, device=device)
    idx = _make_indexes(seq_len, device)
    rope = _precompute_3d_rope(attn, hidden, idx)

    assert attn._can_fuse_qknorm_3d_rope
    fused_out, _ = attn.forward_gen(
        hidden, idx, attention_mask=None, precomputed_rope=rope
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out, _ = attn.forward_gen(
            hidden, idx, attention_mask=None, precomputed_rope=rope
        )
    graph.replay()
    torch.cuda.synchronize()

    attn._can_fuse_qknorm_3d_rope = False
    eager_out, _ = attn.forward_gen(
        hidden, idx, attention_mask=None, precomputed_rope=rope
    )

    rtol, atol = (2e-2, 5e-2) if dtype == torch.bfloat16 else (5e-3, 5e-3)
    torch.testing.assert_close(fused_out, eager_out, rtol=rtol, atol=atol)
    torch.testing.assert_close(captured_out, eager_out, rtol=rtol, atol=atol)


@torch.no_grad()
def test_sensenova_bnsd_gqa_sdpa_and_heterogeneous_kv() -> None:
    torch.manual_seed(1)
    device, dtype = torch.device("cuda"), torch.bfloat16

    q_bnsd = torch.randn(2, 32, 256, 128, dtype=dtype, device=device)
    k_bnsd = torch.randn(2, 8, 320, 128, dtype=dtype, device=device)
    v_bnsd = torch.randn(2, 8, 320, 128, dtype=dtype, device=device)

    q_bsnd = q_bnsd.transpose(1, 2).contiguous()
    k_bsnd = k_bnsd.transpose(1, 2).contiguous()
    v_bsnd = v_bnsd.transpose(1, 2).contiguous()

    # Manual repeat_interleave reference vs BNSD native enable_gqa
    k_rep = k_bnsd.repeat_interleave(4, dim=1)
    v_rep = v_bnsd.repeat_interleave(4, dim=1)
    ref_out = (
        torch.nn.functional.scaled_dot_product_attention(
            q_bnsd, k_rep, v_rep, scale=128**-0.5
        )
        .transpose(1, 2)
        .contiguous()
    )

    out_bsnd = _sdpa_attn_func(q_bsnd, k_bsnd, v_bsnd, softmax_scale=128**-0.5)
    out_bnsd = _sdpa_attn_func(
        q_bnsd, k_bnsd, v_bnsd, softmax_scale=128**-0.5, input_layout="BNSD"
    )
    torch.testing.assert_close(out_bnsd, ref_out, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(out_bsnd, ref_out, rtol=1e-2, atol=1e-2)

    # Heterogeneous batch KV lengths via _flash_or_sdpa
    out_var_bsnd = _flash_or_sdpa(
        q_bsnd,
        k_bsnd,
        v_bsnd,
        softmax_scale=128**-0.5,
        actual_seq_lengths_kv=[320, 290],
        input_layout="BSND",
    )
    out_var_bnsd = _flash_or_sdpa(
        q_bnsd,
        k_bnsd,
        v_bnsd,
        softmax_scale=128**-0.5,
        actual_seq_lengths_kv=[320, 290],
        input_layout="BNSD",
    )
    torch.testing.assert_close(out_var_bnsd, out_var_bsnd, rtol=1e-2, atol=1e-2)


@torch.no_grad()
def test_sensenova_prepare_flash_kv_cache_uses_cuda_bnsd_for_sdpa() -> None:
    prev_backend = get_attn_backend()
    set_attn_backend("sdpa")
    try:
        device, dtype = torch.device("cuda"), torch.bfloat16
        cfg = _make_config(4, 2, num_layers=1)
        cache = DynamicCache(config=cfg)
        past_k = torch.randn(2, 2, 16, 128, dtype=dtype, device=device)
        past_v = torch.randn(2, 2, 16, 128, dtype=dtype, device=device)
        cache.update(past_k, past_v, 0)

        prepare_flash_kv_cache(
            cache,
            current_len=32,
            batch_size=2,
            prefix_lengths=torch.tensor([16, 10]),
        )
        layer = cache.layers[0]
        assert layer.flash_cache_layout == "BNSD"
        assert layer.flash_k_cache.shape == (2, 2, 48, 128)
        assert layer.flash_v_cache.shape == (2, 2, 48, 128)
        assert layer.flash_actual_seq_lengths_kv == [48, 42]
        assert torch.equal(layer.flash_k_cache[:, :, :16], past_k)
        assert torch.equal(layer.flash_v_cache[:, :, :16], past_v)
    finally:
        set_attn_backend(prev_backend)


@pytest.mark.parametrize("hq,hkv", [(4, 2), (6, 1)])
@torch.no_grad()
def test_sensenova_decoder_layers_residual_and_precomputed_rope(
    hq: int, hkv: int
) -> None:
    torch.manual_seed(2)
    device, dtype = torch.device("cuda"), torch.bfloat16
    cfg = _make_config(hq, hkv, num_layers=2)

    layers = [
        Qwen3DecoderLayer(cfg, layer_idx=i).eval().to(device=device, dtype=dtype)
        for i in range(2)
    ]
    for layer in layers:
        for p in layer.parameters():
            p.normal_(mean=0.0, std=0.02)

    x_in = torch.randn(1, 256, cfg.hidden_size, dtype=dtype, device=device)
    x_orig = x_in.clone()
    idx = _make_indexes(256, device)

    ref = x_in.clone()
    for layer in layers:
        ref = layer.forward_gen(
            ref, None, False, True, indexes=idx, attention_mask=None, use_cache=False
        )

    rope = _precompute_3d_rope(layers[0].self_attn, x_in, idx)
    h, res = x_in, None
    for layer in layers:
        h, res = layer.forward_gen_residual(
            h,
            res,
            indexes=idx,
            attention_mask=None,
            use_cache=False,
            precomputed_rope=rope,
        )
    out = res + h

    # Layer 0 must keep the CUDA graph input buffer read-only.
    assert torch.equal(x_in, x_orig)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

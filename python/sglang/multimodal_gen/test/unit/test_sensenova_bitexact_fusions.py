# SPDX-License-Identifier: Apache-2.0
"""Bit-exact unit tests for SenseNova-U1 BNSD GQA SDPA, fused 3D QK-Norm+RoPE, and add+RMSNorm."""

import pytest
import torch
from transformers import Qwen3Config

from sglang.kernels.ops.diffusion.rope.sensenova_qknorm_3d_rope_jit import (
    fused_sensenova_qknorm_3d_rope,
)
from sglang.multimodal_gen.runtime.models.sensenova_u1.neo_unify.modeling_qwen3 import (
    Qwen3DecoderLayer,
    _flash_or_sdpa,
    _precompute_3d_rope,
    _sdpa_attn_func,
    apply_rotary_pos_emb,
    make_qwen3_rms_norm,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA GPU",
)


@requires_cuda
@pytest.mark.parametrize("batch,seq_len", [(1, 1024), (1, 4096), (2, 1024)])
@torch.no_grad()
def test_sensenova_qknorm_3d_rope_bitexact(batch: int, seq_len: int):
    torch.manual_seed(0)
    device, dtype = torch.device("cuda"), torch.bfloat16
    hq, hkv, d = 32, 8, 128

    q = torch.randn(batch, seq_len, hq, d, dtype=dtype, device=device)
    k = torch.randn(batch, seq_len, hkv, d, dtype=dtype, device=device)
    v = torch.randn(batch, seq_len, hkv, d, dtype=dtype, device=device)

    n_qt = make_qwen3_rms_norm(64, 1e-6).to(device=device, dtype=dtype)
    n_qhw = make_qwen3_rms_norm(64, 1e-6).to(device=device, dtype=dtype)
    n_kt = make_qwen3_rms_norm(64, 1e-6).to(device=device, dtype=dtype)
    n_khw = make_qwen3_rms_norm(64, 1e-6).to(device=device, dtype=dtype)
    for norm in (n_qt, n_qhw, n_kt, n_khw):
        norm.weight.data.normal_(1.0, 0.2)

    cos_t = torch.randn(batch, seq_len, 64, dtype=dtype, device=device)
    sin_t = torch.randn(batch, seq_len, 64, dtype=dtype, device=device)
    cos_h = torch.randn(batch, seq_len, 32, dtype=dtype, device=device)
    sin_h = torch.randn(batch, seq_len, 32, dtype=dtype, device=device)
    cos_w = torch.randn(batch, seq_len, 32, dtype=dtype, device=device)
    sin_w = torch.randn(batch, seq_len, 32, dtype=dtype, device=device)

    # Eager reference chain
    qt, qhw = q.chunk(2, dim=-1)
    qt = n_qt(qt).transpose(1, 2)
    qhw = n_qhw(qhw).transpose(1, 2)
    qh, qw = qhw.chunk(2, dim=-1)
    kt, khw = k.chunk(2, dim=-1)
    kt = n_kt(kt).transpose(1, 2)
    khw = n_khw(khw).transpose(1, 2)
    kh, kw = khw.chunk(2, dim=-1)
    vr = v.transpose(1, 2).contiguous()
    qt, kt = apply_rotary_pos_emb(qt, kt, cos_t, sin_t)
    qh, kh = apply_rotary_pos_emb(qh, kh, cos_h, sin_h)
    qw, kw = apply_rotary_pos_emb(qw, kw, cos_w, sin_w)
    qr = torch.cat([qt, qh, qw], dim=-1)
    kr = torch.cat([kt, kh, kw], dim=-1)

    qf, kf, vf = fused_sensenova_qknorm_3d_rope(
        q,
        k,
        v,
        n_qt.weight,
        n_qhw.weight,
        n_kt.weight,
        n_khw.weight,
        cos_t,
        sin_t,
        cos_h,
        sin_h,
        cos_w,
        sin_w,
        1e-6,
        True,
    )
    assert torch.equal(qf, qr)
    assert torch.equal(kf, kr)
    assert torch.equal(vf, vr)

    # CUDA graph capture + bit-exact replay determinism
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qg, kg, vg = fused_sensenova_qknorm_3d_rope(
            q,
            k,
            v,
            n_qt.weight,
            n_qhw.weight,
            n_kt.weight,
            n_khw.weight,
            cos_t,
            sin_t,
            cos_h,
            sin_h,
            cos_w,
            sin_w,
            1e-6,
            True,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(qg, qr)
    assert torch.equal(kg, kr)
    assert torch.equal(vg, vr)


@requires_cuda
@torch.no_grad()
def test_sensenova_bnsd_gqa_sdpa_bitexact_and_heterogeneous_kv():
    torch.manual_seed(1)
    device, dtype = torch.device("cuda"), torch.bfloat16

    q_bnsd = torch.randn(2, 32, 256, 128, dtype=dtype, device=device)
    k_bnsd = torch.randn(2, 8, 320, 128, dtype=dtype, device=device)
    v_bnsd = torch.randn(2, 8, 320, 128, dtype=dtype, device=device)

    # Compare BNSD enable_gqa against manual repeat_interleave BSND reference
    q_bsnd = q_bnsd.transpose(1, 2).contiguous()
    k_bsnd = k_bnsd.transpose(1, 2).contiguous()
    v_bsnd = v_bnsd.transpose(1, 2).contiguous()
    out_bsnd = _sdpa_attn_func(q_bsnd, k_bsnd, v_bsnd, softmax_scale=128**-0.5)
    out_bnsd = _sdpa_attn_func(
        q_bnsd, k_bnsd, v_bnsd, softmax_scale=128**-0.5, input_layout="BNSD"
    )
    assert torch.equal(out_bnsd, out_bsnd)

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
    assert torch.equal(out_var_bnsd, out_var_bsnd)


@requires_cuda
@torch.no_grad()
def test_sensenova_decoder_layers_residual_and_precomputed_rope_bitexact():
    torch.manual_seed(2)
    device, dtype = torch.device("cuda"), torch.bfloat16
    cfg = Qwen3Config(
        hidden_size=512,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        attention_bias=False,
    )
    cfg.rope_theta = 5000000.0
    cfg.rope_theta_hw = 10000.0
    cfg.max_position_embeddings_hw = 10000

    layers = [
        Qwen3DecoderLayer(cfg, layer_idx=i).eval().to(device=device, dtype=dtype)
        for i in range(2)
    ]
    for layer in layers:
        for p in layer.parameters():
            p.normal_(mean=0.0, std=0.02)

    x_in = torch.randn(1, 256, 512, dtype=dtype, device=device)
    x_orig = x_in.clone()
    idx = torch.stack(
        [
            torch.full((256,), 10, device=device, dtype=torch.long),
            torch.arange(256, device=device, dtype=torch.long) // 16,
            torch.arange(256, device=device, dtype=torch.long) % 16,
        ],
        dim=0,
    )

    # Eager reference loop
    ref = x_in.clone()
    for layer in layers:
        ref = layer.forward_gen(
            ref, None, False, True, indexes=idx, attention_mask=None, use_cache=False
        )

    # Fused loop with precomputed RoPE + cross-layer fused_add_rmsnorm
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

    # Graph input buffer must remain unmodified AND output must be bit-exact!
    assert torch.equal(x_in, x_orig)
    assert torch.equal(out, ref)

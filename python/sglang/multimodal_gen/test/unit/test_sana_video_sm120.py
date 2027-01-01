# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Blackwell SM120 SANA-Video CuTe-DSL and fused kernels."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.sites.sana_video_sm120_site import (
    SANA_VIDEO_SM120,
    is_sana_video_sm120_supported,
    sana_video_sm120_ops,
)
from sglang.multimodal_gen.configs.models.dits.sana_video import SanaVideoConfig
from sglang.multimodal_gen.runtime.layers.lora.linear import wrap_with_lora_layer
from sglang.multimodal_gen.runtime.models.dits.sana_video import (
    SanaVideoTransformer3DModel,
    apply_interleaved_rotary_emb,
)

requires_sm120 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sana_video_sm120_supported()),
    reason="requires NVIDIA Blackwell SM120 GPU",
)


def _make_mini_sana_video(num_layers: int = 2) -> SanaVideoTransformer3DModel:
    cfg = SanaVideoConfig()
    arch = cfg.arch_config
    arch.num_layers = num_layers
    arch.num_attention_heads = 4
    arch.attention_head_dim = 112
    arch.num_cross_attention_heads = 4
    arch.cross_attention_head_dim = 112
    arch.cross_attention_dim = 448
    arch.caption_channels = 256
    arch.mlp_ratio = 2.0
    arch.in_channels = 16
    arch.out_channels = 16
    arch.patch_size = (1, 2, 2)
    arch.rope_max_seq_len = 64

    model = (
        SanaVideoTransformer3DModel(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    )
    torch.manual_seed(0)
    for name, p in model.named_parameters():
        if "norm" in name and "weight" in name:
            p.data.uniform_(0.8, 1.2)
        else:
            p.data.normal_(0.0, 0.02)
    model.post_load_weights()
    return model


@requires_sm120
@torch.no_grad()
def test_linear_attention_kernels_fp64_oracle():
    torch.manual_seed(1)
    ops = sana_video_sm120_ops()
    B, S, H, HD = 1, 257, 4, 112
    D = H * HD

    qkv = torch.randn(B, S, 3 * D, device="cuda", dtype=torch.bfloat16) * 0.5
    w_q = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    w_k = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    theta = torch.randn(S, HD // 2, device="cuda", dtype=torch.float64)
    cos_f64 = torch.cos(theta).repeat_interleave(2, dim=-1).view(1, S, 1, HD)
    sin_f64 = torch.sin(theta).repeat_interleave(2, dim=-1).view(1, S, 1, HD)
    cos_half = cos_f64[0, :, 0, 0::2].float().contiguous()
    sin_half = sin_f64[0, :, 0, 1::2].float().contiguous()

    n_splits = min(64, S)
    q_rstd = torch.empty((B, S), device="cuda", dtype=torch.float32)
    k_rot = torch.empty((B * H, S, HD), device="cuda", dtype=torch.bfloat16)
    v_out = torch.empty_like(k_rot)
    k_sum_part = torch.empty((B, n_splits, D), device="cuda", dtype=torch.float32)
    k_sum = torch.empty((B * H, HD), device="cuda", dtype=torch.float32)
    out = torch.empty((B, S, D), device="cuda", dtype=torch.bfloat16)

    ops.sana_video_kv_prep(
        q_rstd,
        k_rot,
        v_out,
        k_sum_part,
        k_sum,
        qkv,
        w_k,
        cos_half,
        sin_half,
        1e-5,
        1e-5,
    )
    scores = torch.bmm(v_out.transpose(1, 2), k_rot, out_dtype=torch.float32)
    ops.sana_video_q_scores_norm_out_d112(
        out, qkv, w_q, q_rstd, cos_half, sin_half, scores, k_sum
    )

    # Reference eager BF16 path
    q_r, k_r, v_r = qkv.split(D, dim=-1)
    qn = (
        (
            q_r.float()
            * torch.rsqrt(q_r.float().pow(2).mean(-1, keepdim=True) + 1e-5)
            * w_q.float()
        )
        .to(torch.bfloat16)
        .view(B, S, H, HD)
    )
    kn = (
        (
            k_r.float()
            * torch.rsqrt(k_r.float().pow(2).mean(-1, keepdim=True) + 1e-5)
            * w_k.float()
        )
        .to(torch.bfloat16)
        .view(B, S, H, HD)
    )
    vn = v_r.view(B, S, H, HD)
    qp, kp = F.relu(qn), F.relu(kn)
    qr = apply_interleaved_rotary_emb(qp, cos_f64, sin_f64).permute(0, 2, 3, 1)
    kr = apply_interleaved_rotary_emb(kp, cos_f64, sin_f64).permute(0, 2, 3, 1)
    qp_h, kp_h, vn_h = (
        qp.permute(0, 2, 3, 1),
        kp.permute(0, 2, 3, 1),
        vn.permute(0, 2, 3, 1),
    )
    norm_ref = 1.0 / (kp_h.sum(dim=-1, keepdim=True).transpose(-2, -1) @ qp_h + 1e-15)
    out_ref = (
        ((vn_h.float() @ kr.float().transpose(-1, -2)) @ qr.float() * norm_ref)
        .flatten(1, 2)
        .transpose(1, 2)
        .to(torch.bfloat16)
    )

    # FP64 ground-truth oracle
    q64 = F.relu(
        (
            q_r.double()
            * torch.rsqrt(q_r.double().pow(2).mean(-1, keepdim=True) + 1e-5)
            * w_q.double()
        ).view(B, S, H, HD)
    )
    k64 = F.relu(
        (
            k_r.double()
            * torch.rsqrt(k_r.double().pow(2).mean(-1, keepdim=True) + 1e-5)
            * w_k.double()
        ).view(B, S, H, HD)
    )
    v64 = v_r.double().view(B, S, H, HD).permute(0, 2, 3, 1)

    def _rope64(t):
        t1, t2 = t.unflatten(-1, (-1, 2)).unbind(-1)
        c0, s1 = cos_f64[..., 0::2], sin_f64[..., 1::2]
        res = torch.empty_like(t)
        res[..., 0::2] = t1 * c0 - t2 * s1
        res[..., 1::2] = t1 * s1 + t2 * c0
        return res

    qr64 = _rope64(q64).permute(0, 2, 3, 1)
    kr64 = _rope64(k64).permute(0, 2, 3, 1)
    q64_h, k64_h = q64.permute(0, 2, 3, 1), k64.permute(0, 2, 3, 1)
    norm64 = 1.0 / (k64_h.sum(dim=-1, keepdim=True).transpose(-2, -1) @ q64_h + 1e-15)
    out64 = (
        ((v64 @ kr64.transpose(-1, -2)) @ qr64 * norm64).flatten(1, 2).transpose(1, 2)
    )

    rms_ref = (out_ref.double() - out64).square().mean().sqrt().item()
    rms_ours = (out.double() - out64).square().mean().sqrt().item()
    assert rms_ours <= rms_ref * 1.15 + 1e-6
    assert torch.allclose(out, out_ref, rtol=1e-2, atol=2e-2)

    # Bit-exact determinism
    out2 = torch.empty_like(out)
    ops.sana_video_kv_prep(
        q_rstd,
        k_rot,
        v_out,
        k_sum_part,
        k_sum,
        qkv,
        w_k,
        cos_half,
        sin_half,
        1e-5,
        1e-5,
    )
    scores2 = torch.bmm(v_out.transpose(1, 2), k_rot, out_dtype=torch.float32)
    ops.sana_video_q_scores_norm_out_d112(
        out2, qkv, w_q, q_rstd, cos_half, sin_half, scores2, k_sum
    )
    assert torch.equal(out, out2)


@requires_sm120
@torch.no_grad()
def test_elementwise_norm_modulate_kernels():
    torch.manual_seed(2)
    ops = sana_video_sm120_ops()
    B, S, D = 2, 131, 448
    x = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    gate = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.3
    scale = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.2
    shift = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.2

    out_rms = torch.empty_like(x)
    ops.sana_video_rmsnorm_bf16(out_rms.view(B * S, D), x.view(B * S, D), w, 1e-5)
    ref_rms = (
        x.float()
        * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        * w.float()
    ).to(torch.bfloat16)
    assert torch.allclose(out_rms, ref_rms, rtol=1e-2, atol=1e-2)

    out_hs = torch.empty_like(x)
    out_mod = torch.empty_like(x)
    ops.sana_video_add_ln_modulate_bf16(out_hs, out_mod, x, y, scale, shift, 1e-6)
    ref_hs = (x.float() + y.float()).to(torch.bfloat16)
    ref_mod = (
        F.layer_norm(ref_hs.float(), (D,), eps=1e-6)
        * (1.0 + scale.unsqueeze(1).float())
        + shift.unsqueeze(1).float()
    ).to(torch.bfloat16)
    assert torch.equal(out_hs, ref_hs)
    assert torch.allclose(out_mod, ref_mod, rtol=1e-2, atol=2e-2)

    ops.sana_video_rga_ln_modulate_bf16(out_hs, out_mod, x, y, gate, scale, shift, 1e-6)
    ref_hs64 = x.double() + gate.unsqueeze(1).double() * y.double()
    ref_mod64 = (
        F.layer_norm(ref_hs64, (D,), eps=1e-6) * (1.0 + scale.unsqueeze(1).double())
        + shift.unsqueeze(1).double()
    )
    assert (out_hs.double() - ref_hs64).abs().max().item() <= 0.0625
    assert (out_mod.double() - ref_mod64).square().mean().sqrt().item() < 2e-2


@requires_sm120
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_sana_video_model_parity_cfg_prefix_cudagraph_and_unmount():
    model = _make_mini_sana_video(num_layers=2)
    B, C, T, H, W = 1, 16, 3, 8, 8
    torch.manual_seed(7)
    x = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(B, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    enc_neg = torch.randn(B, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    mask = torch.zeros(B, 32, device="cuda", dtype=torch.int64)
    mask[:, :12] = 1
    mask_neg = torch.zeros(B, 32, device="cuda", dtype=torch.int64)
    mask_neg[:, :5] = 1
    ts = torch.tensor([500.0], device="cuda", dtype=torch.bfloat16)

    # Reference unmounted
    ref = model(x, enc, ts, encoder_attention_mask=mask)
    p_ref: list[torch.Tensor] = []
    ref_pos = model(
        x, enc, ts, encoder_attention_mask=mask, first_block_cfg_prefix=p_ref
    )
    ref_neg = model(
        x, enc_neg, ts, encoder_attention_mask=mask_neg, first_block_cfg_prefix=p_ref
    )

    assert SANA_VIDEO_SM120.mount(model)
    try:
        cand = model(x, enc, ts, encoder_attention_mask=mask)
        cand2 = model(x, enc, ts, encoder_attention_mask=mask)
        assert torch.equal(cand, cand2)
        assert torch.allclose(cand, ref, rtol=3e-2, atol=3e-2)

        # first_block_cfg_prefix pos + neg pair
        p_cand: list[torch.Tensor] = []
        cand_pos = model(
            x, enc, ts, encoder_attention_mask=mask, first_block_cfg_prefix=p_cand
        )
        cand_neg = model(
            x,
            enc_neg,
            ts,
            encoder_attention_mask=mask_neg,
            first_block_cfg_prefix=p_cand,
        )
        assert torch.equal(cand_pos, cand)
        assert torch.allclose(cand_pos, ref_pos, rtol=3e-2, atol=3e-2)
        assert torch.allclose(cand_neg, ref_neg, rtol=3e-2, atol=3e-2)

        # CUDA Graph capture + replay with dynamic mask length
        x_s, enc_s, ts_s, m_s = x.clone(), enc.clone(), ts.clone(), mask.clone()
        s_cap = torch.cuda.Stream()
        s_cap.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_cap):
            _ = model(x_s, enc_s, ts_s, encoder_attention_mask=m_s)
        torch.cuda.current_stream().wait_stream(s_cap)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s_cap):
            out_g = model(x_s, enc_s, ts_s, encoder_attention_mask=m_s)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_g, cand)

        enc_s.copy_(enc_neg)
        m_s.copy_(mask_neg)
        graph.replay()
        torch.cuda.synchronize()
        cand_neg_eager = model(x, enc_neg, ts, encoder_attention_mask=mask_neg)
        assert torch.equal(out_g, cand_neg_eager)

        # Non-prefix arbitrary mask cleanly falls back to SDPA inside cross-attn
        arb_mask = torch.zeros(B, 32, device="cuda", dtype=torch.int64)
        arb_mask[:, [2, 5, 11, 19]] = 1
        cand_arb = model(x, enc, ts, encoder_attention_mask=arb_mask)
        SANA_VIDEO_SM120.unmount(model)
        ref_arb = model(x, enc, ts, encoder_attention_mask=arb_mask)
        assert torch.allclose(cand_arb, ref_arb, rtol=3e-2, atol=3e-2)

        # Re-mount and verify T == 1 and B == 2 edge cases
        assert SANA_VIDEO_SM120.mount(model)
        x_t1 = torch.randn(1, C, 1, H, W, device="cuda", dtype=torch.bfloat16)
        cand_t1 = model(x_t1, enc, ts, encoder_attention_mask=None)
        x_b2 = torch.randn(2, C, T, H, W, device="cuda", dtype=torch.bfloat16)
        enc_b2 = torch.randn(2, 32, 256, device="cuda", dtype=torch.bfloat16) * 0.25
        ts_b2 = torch.tensor([500.0, 250.0], device="cuda", dtype=torch.bfloat16)
        cand_b2 = model(x_b2, enc_b2, ts_b2, encoder_attention_mask=None)
    finally:
        SANA_VIDEO_SM120.unmount(model)

    # Unmounted path (quality="exact") must be 100% bit-exact with baseline
    assert torch.equal(model(x, enc, ts, encoder_attention_mask=mask), ref)
    assert torch.allclose(
        cand_t1, model(x_t1, enc, ts, encoder_attention_mask=None), rtol=3e-2, atol=3e-2
    )
    assert torch.allclose(
        cand_b2,
        model(x_b2, enc_b2, ts_b2, encoder_attention_mask=None),
        rtol=3e-2,
        atol=3e-2,
    )


@requires_sm120
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_sana_video_sm120_lora_and_weight_mutation_guards():
    model = _make_mini_sana_video(num_layers=1)
    B, C, T, H, W = 1, 16, 2, 8, 8
    torch.manual_seed(9)
    x = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16)
    enc = torch.randn(B, 16, 256, device="cuda", dtype=torch.bfloat16) * 0.25
    ts = torch.tensor([400.0], device="cuda", dtype=torch.bfloat16)

    # 1. Weight mutation on conv_temp must invalidate cached transposed slices
    assert SANA_VIDEO_SM120.mount(model)
    try:
        out_before = model(x, enc, ts)
        model.transformer_blocks[0].ff.conv_temp.weight.mul_(2.0)
        out_after = model(x, enc, ts)
        assert not torch.equal(out_before, out_after)
    finally:
        SANA_VIDEO_SM120.unmount(model)

    ref_mutated = model(x, enc, ts)
    assert torch.allclose(out_after, ref_mutated, rtol=3e-2, atol=3e-2)

    # 2. Wrapping any linear with BaseLayerWithLoRA must cleanly disable SM120 fusion
    attn1 = model.transformer_blocks[0].attn1
    linear = attn1.to_qkv
    wrapper = wrap_with_lora_layer(linear, lora_rank=4, lora_alpha=4)
    wrapper.set_lora_weights(
        torch.randn(4, linear.weight.shape[1], device="cuda", dtype=torch.bfloat16)
        * 0.1,
        torch.randn(linear.weight.shape[0], 4, device="cuda", dtype=torch.bfloat16)
        * 0.1,
        merge_weights=False,
    )
    attn1.register_module("to_qkv", wrapper)
    ref_lora = model(x, enc, ts)

    assert SANA_VIDEO_SM120.mount(model)
    try:
        # Must fall back to exact LoRA-aware path!
        assert torch.equal(model(x, enc, ts), ref_lora)
    finally:
        SANA_VIDEO_SM120.unmount(model)

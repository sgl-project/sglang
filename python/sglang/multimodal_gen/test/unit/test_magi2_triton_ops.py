"""Unit tests for MAGI-2 fused Triton backbone ops."""

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits import magi2_triton_ops as ops
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityRMSNorm,
    apply_partial_rope,
    swiglu7_interleaved,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import (
    Magi2MHC,
    sinkhorn_knopp,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("width", [128, 3072, 12288])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_fused_modality_rmsnorm_parity(num_modality, width, out_dtype):
    """Fused ModalityRMSNorm matches eager FP32 reference across 1/3 modalities and widths."""
    torch.manual_seed(11)
    t = 129
    x = torch.randn(t, width, device="cuda", dtype=torch.bfloat16)
    norm = Magi2ModalityRMSNorm(width, num_modality=num_modality).cuda().bfloat16()
    norm.weight.data.normal_(1.0, 0.1)
    mod_ids = (
        torch.randint(0, num_modality, (t,), device="cuda", dtype=torch.int64)
        if num_modality > 1
        else None
    )

    out = ops.fused_modality_rmsnorm(
        x,
        norm.weight,
        mod_ids,
        num_modality=num_modality,
        eps=norm.eps,
        out_dtype=out_dtype,
    )
    assert out is not None and out.dtype == out_dtype

    # Eager FP32 oracle
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
    if num_modality == 1:
        ref = ref * norm.weight.float()
    else:
        w = norm.weight.float().view(num_modality, width).index_select(0, mod_ids)
        ref = ref * w
    ref = ref.to(out_dtype)

    if out_dtype == torch.bfloat16:
        assert (out == ref).float().mean().item() >= 0.999
    else:
        assert (out - ref).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_modality", [1, 3])
@torch.inference_mode()
def test_fused_mhc_norm_project_and_mix_parity(num_modality):
    """Fused mHC norm+project, mix_input, and 20-iter 4x4 Sinkhorn match eager FP32 reference."""
    torch.manual_seed(23)
    t, s, c = 257, 4, 3072
    streams = torch.randn(t, s, c, device="cuda", dtype=torch.bfloat16)
    norm = Magi2ModalityRMSNorm(s * c, num_modality=num_modality).cuda().bfloat16()
    norm.weight.data.normal_(1.0, 0.1)
    mhc = Magi2MHC(num_stream=s, hidden_size=c).cuda()
    mhc.phi_fused.data.normal_(0.0, 0.02)
    mhc.bias_pre.data.normal_(0.0, 0.1)
    mhc.bias_post.data.normal_(0.0, 0.1)
    mhc.bias_res.data.normal_(0.0, 0.1)
    mod_ids = torch.randint(0, num_modality, (t,), device="cuda", dtype=torch.int64)

    # Eager norm + project
    flat = streams.reshape(t, -1).float()
    normed = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + norm.eps)
    if num_modality == 1:
        normed = normed * norm.weight.float()
    else:
        normed = normed * norm.weight.float().view(num_modality, s * c).index_select(
            0, mod_ids
        )
    hp_ref, hpo_ref, hr_ref = mhc.project(normed)

    # Fused norm + project
    fused = ops.fused_mhc_norm_project(
        streams,
        norm.weight,
        mhc.phi_fused,
        mod_ids,
        num_modality=num_modality,
        num_stream=s,
        eps=norm.eps,
    )
    assert fused is not None
    hp_f, hpo_f, hr_f = fused
    assert (hp_f - hp_ref).abs().max().item() < 1e-4
    assert (hpo_f - hpo_ref).abs().max().item() < 1e-4
    assert (hr_f - hr_ref).abs().max().item() < 1e-4

    # Fused mix_input (zero-copy strided h_pre!)
    gate_ref = torch.sigmoid(mhc.alpha_pre * mhc.matmul_scale * hp_ref + mhc.bias_pre)
    mix_ref = torch.einsum("tn,tnc->tc", gate_ref.to(streams.dtype), streams)
    mix_f = ops.fused_mhc_mix_input(
        streams, hp_ref, mhc.alpha_pre, mhc.bias_pre, mhc.matmul_scale
    )
    assert mix_f is not None
    assert (mix_f == mix_ref).float().mean().item() >= 0.999

    # Fused post + 20-iter 4x4 Sinkhorn
    post_ref = 2.0 * torch.sigmoid(
        mhc.alpha_post * mhc.matmul_scale * hpo_ref + mhc.bias_post
    )
    res_ref = sinkhorn_knopp(
        mhc.alpha_res * mhc.matmul_scale * hr_ref.float() + mhc.bias_res,
        num_iters=20,
        eps=1e-12,
    )
    sr_f = ops.fused_mhc_post_sinkhorn_4x4(
        hpo_ref,
        hr_ref,
        mhc.alpha_post,
        mhc.bias_post,
        mhc.alpha_res,
        mhc.bias_res,
        scale=mhc.matmul_scale,
        num_iters=20,
        eps=1e-12,
    )
    assert sr_f is not None
    post_f, res_f = sr_f
    assert (post_f - post_ref).abs().max().item() < 1e-6
    assert (res_f - res_ref).abs().max().item() < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("q_heads,kv_heads", [(24, 24), (32, 8)])
@torch.inference_mode()
def test_fused_qkv_qk_norm_partial_rope_parity(num_modality, q_heads, kv_heads):
    """Fused QKV split + FP32 QK ModalityRMSNorm + partial RoPE matches eager."""
    torch.manual_seed(37)
    t, d = 193, 128
    qkv = torch.randn(
        t, (q_heads + 2 * kv_heads) * d, device="cuda", dtype=torch.bfloat16
    )
    rope = torch.randn(t, 96, device="cuda", dtype=torch.float32)
    qn = Magi2ModalityRMSNorm(d, num_modality=num_modality).cuda().bfloat16()
    kn = Magi2ModalityRMSNorm(d, num_modality=num_modality).cuda().bfloat16()
    qn.weight.data.normal_(1.0, 0.1)
    kn.weight.data.normal_(1.0, 0.1)
    mod_ids = (
        torch.randint(0, num_modality, (t,), device="cuda", dtype=torch.int64)
        if num_modality > 1
        else None
    )

    # Eager reference (FP32 through RoPE, cast at boundary)
    q_r, k_r, _ = qkv.split([q_heads * d, kv_heads * d, kv_heads * d], dim=-1)
    q_r = q_r.view(t, q_heads, d).float()
    k_r = k_r.view(t, kv_heads, d).float()
    q_r = q_r * torch.rsqrt(q_r.pow(2).mean(-1, keepdim=True) + qn.eps)
    k_r = k_r * torch.rsqrt(k_r.pow(2).mean(-1, keepdim=True) + kn.eps)
    if num_modality == 1:
        q_r = q_r * qn.weight.float()
        k_r = k_r * kn.weight.float()
    else:
        q_r = q_r * qn.weight.float().view(num_modality, d).index_select(
            0, mod_ids
        ).unsqueeze(1)
        k_r = k_r * kn.weight.float().view(num_modality, d).index_select(
            0, mod_ids
        ).unsqueeze(1)
    sin, cos = rope.tensor_split(2, -1)
    q_ref = apply_partial_rope(q_r, cos, sin).to(torch.bfloat16)
    k_ref = apply_partial_rope(k_r, cos, sin).to(torch.bfloat16)

    fused = ops.fused_qkv_qk_norm_partial_rope(
        qkv,
        rope,
        qn.weight,
        kn.weight,
        mod_ids,
        num_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=d,
        num_modality=num_modality,
        q_eps=qn.eps,
        k_eps=kn.eps,
    )
    assert fused is not None
    q_f, k_f = fused
    assert (q_f == q_ref).float().mean().item() >= 0.999
    assert (k_f == k_ref).float().mean().item() >= 0.999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_fused_attn_head_gate_and_swiglu7_parity():
    """Fused attn head gate and SwiGLU7 interleaved match eager bit-closely."""
    torch.manual_seed(41)
    t, h, d = 257, 24, 128
    out = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    ref_g = out * torch.sigmoid(gate).unsqueeze(-1)
    f_g = ops.fused_attn_head_gate(out, gate)
    assert f_g is not None
    assert (f_g == ref_g).float().mean().item() >= 0.999

    ug = torch.randn(t, 2560, device="cuda", dtype=torch.bfloat16) * 4.0
    xf = ug.float()
    g0, u0 = xf[..., ::2].clamp(max=7.0), xf[..., 1::2].clamp(-7.0, 7.0)
    ref_sw = (g0 * torch.sigmoid(1.702 * g0) * (u0 + 1.0)).to(torch.bfloat16)
    f_sw = swiglu7_interleaved(ug)
    assert (f_sw == ref_sw).float().mean().item() >= 0.999

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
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

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _modality_rmsnorm_ref(x, norm, mod_ids):
    x = x.float()
    weight = norm.weight.float()
    if norm.num_modality > 1:
        weight = weight.view(norm.num_modality, norm.width).index_select(0, mod_ids)
        if x.ndim == 3:
            weight = weight.unsqueeze(1)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps) * weight


def _assert_bf16_parity(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert (actual == expected).float().mean().item() >= 0.999


@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("width", [128, 3072, 12288])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_fused_modality_rmsnorm_parity(num_modality, width, out_dtype):
    torch.manual_seed(11)
    t = 129
    x = torch.randn(t, width, device="cuda", dtype=torch.bfloat16)
    norm = Magi2ModalityRMSNorm(width, num_modality=num_modality).cuda().bfloat16()
    norm.weight.normal_(1.0, 0.1)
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

    ref = _modality_rmsnorm_ref(x, norm, mod_ids).to(out_dtype)

    if out_dtype == torch.bfloat16:
        _assert_bf16_parity(out, ref)
    else:
        assert (out - ref).abs().max().item() < 1e-5


@pytest.mark.parametrize(
    "num_modality,norm_dtype",
    [(1, torch.bfloat16), (3, torch.bfloat16), (3, torch.float32)],
)
@torch.inference_mode()
def test_fused_mhc_norm_project_and_mix_parity(num_modality, norm_dtype):
    """Preview loads FP32 norm weights even with BF16 streams."""
    torch.manual_seed(23)
    t, s, c = 257, 4, 3072
    streams = torch.randn(t, s, c, device="cuda", dtype=torch.bfloat16)
    norm = Magi2ModalityRMSNorm(s * c, num_modality=num_modality).to(
        device="cuda", dtype=norm_dtype
    )
    norm.weight.normal_(1.0, 0.1)
    mhc = Magi2MHC(num_stream=s, hidden_size=c).cuda()
    mhc.phi_fused.normal_(0.0, 0.02)
    mhc.bias_pre.normal_(0.0, 0.1)
    mhc.bias_post.normal_(0.0, 0.1)
    mhc.bias_res.normal_(0.0, 0.1)
    mod_ids = torch.randint(0, num_modality, (t,), device="cuda", dtype=torch.int64)

    normed = _modality_rmsnorm_ref(streams.flatten(1), norm, mod_ids)
    hp_ref, hpo_ref, hr_ref = mhc.project(normed)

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

    # hp_ref is a strided slice of the joint projection.
    gate_ref = torch.sigmoid(mhc.alpha_pre * mhc.matmul_scale * hp_ref + mhc.bias_pre)
    mix_ref = torch.einsum("tn,tnc->tc", gate_ref.to(streams.dtype), streams)
    mix_f = ops.fused_mhc_mix_input(
        streams, hp_ref, mhc.alpha_pre, mhc.bias_pre, mhc.matmul_scale
    )
    assert mix_f is not None
    _assert_bf16_parity(mix_f, mix_ref)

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


@pytest.mark.parametrize("num_modality", [1, 3])
@pytest.mark.parametrize("q_heads,kv_heads", [(24, 24), (32, 8)])
@torch.inference_mode()
def test_fused_qkv_qk_norm_partial_rope_parity(num_modality, q_heads, kv_heads):
    torch.manual_seed(37)
    t, d = 193, 128
    qkv = torch.randn(
        t, (q_heads + 2 * kv_heads) * d, device="cuda", dtype=torch.bfloat16
    )
    rope = torch.randn(t, 96, device="cuda", dtype=torch.float32)
    qn = Magi2ModalityRMSNorm(d, num_modality=num_modality).cuda().bfloat16()
    kn = Magi2ModalityRMSNorm(d, num_modality=num_modality).cuda().bfloat16()
    qn.weight.normal_(1.0, 0.1)
    kn.weight.normal_(1.0, 0.1)
    mod_ids = (
        torch.randint(0, num_modality, (t,), device="cuda", dtype=torch.int64)
        if num_modality > 1
        else None
    )

    q_r, k_r, _ = qkv.split([q_heads * d, kv_heads * d, kv_heads * d], dim=-1)
    q_r = _modality_rmsnorm_ref(q_r.view(t, q_heads, d), qn, mod_ids)
    k_r = _modality_rmsnorm_ref(k_r.view(t, kv_heads, d), kn, mod_ids)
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
    _assert_bf16_parity(q_f, q_ref)
    _assert_bf16_parity(k_f, k_ref)


@torch.inference_mode()
def test_fused_attn_head_gate_and_swiglu7_parity():
    torch.manual_seed(41)
    t, h, d = 257, 24, 128
    out = torch.randn(t, h, d, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(t, h, device="cuda", dtype=torch.bfloat16)
    ref_g = out * torch.sigmoid(gate).unsqueeze(-1)
    f_g = ops.fused_attn_head_gate(out, gate)
    assert f_g is not None
    _assert_bf16_parity(f_g, ref_g)

    ug = torch.randn(t, 2560, device="cuda", dtype=torch.bfloat16) * 4.0
    xf = ug.float()
    g0, u0 = xf[..., ::2].clamp(max=7.0), xf[..., 1::2].clamp(-7.0, 7.0)
    ref_sw = (g0 * torch.sigmoid(1.702 * g0) * (u0 + 1.0)).to(torch.bfloat16)
    f_sw = ops.fused_swiglu7_interleaved(ug)
    assert f_sw is not None
    _assert_bf16_parity(f_sw, ref_sw)

    exact_batch = SimpleNamespace(sampling_params=SimpleNamespace(quality="exact"))
    with set_forward_context(0, None, forward_batch=exact_batch, quality="exact"):
        assert torch.equal(swiglu7_interleaved(ug), ref_sw)

    lossless_batch = SimpleNamespace(
        sampling_params=SimpleNamespace(quality="lossless")
    )
    with set_forward_context(0, None, forward_batch=lossless_batch, quality="lossless"):
        assert torch.equal(swiglu7_interleaved(ug), f_sw)


@torch.inference_mode()
def test_single_modality_cuda_graph_capture_and_small_stream_out_pad():
    torch.manual_seed(53)
    num_modality = 3
    mod_id = torch.tensor([2], device="cuda", dtype=torch.int64)

    # Small num_stream=2 gives out_dim=8 < 16, exercising OUT_PAD=max(16, ...).
    t_bcast, s_small, c = 17, 2, 256
    streams_small = torch.randn(
        t_bcast, s_small, c, device="cuda", dtype=torch.bfloat16
    )
    norm_small = (
        Magi2ModalityRMSNorm(s_small * c, num_modality=num_modality).cuda().bfloat16()
    )
    norm_small.weight.normal_(1.0, 0.1)
    mhc_small = Magi2MHC(num_stream=s_small, hidden_size=c).cuda()
    mhc_small.phi_fused.normal_(0.0, 0.02)

    normed_ref = _modality_rmsnorm_ref(
        streams_small.flatten(1), norm_small, mod_id.expand(t_bcast)
    )
    hp_ref, hpo_ref, hr_ref = mhc_small.project(normed_ref)
    fused_small = ops.fused_mhc_norm_project(
        streams_small,
        norm_small.weight,
        mhc_small.phi_fused,
        mod_id,
        num_modality=num_modality,
        num_stream=s_small,
        eps=norm_small.eps,
    )
    assert fused_small is not None
    hp_f, hpo_f, hr_f = fused_small
    assert (hp_f - hp_ref).abs().max().item() < 1e-4
    assert (hpo_f - hpo_ref).abs().max().item() < 1e-4
    assert (hr_f - hr_ref).abs().max().item() < 1e-4

    # Single-token (ids.numel() == 1) calls must capture in a CUDA Graph without D2H sync.
    x1 = torch.randn(1, 256, device="cuda", dtype=torch.bfloat16)
    norm1 = Magi2ModalityRMSNorm(256, num_modality=num_modality).cuda().bfloat16()
    norm1.weight.normal_(1.0, 0.1)
    streams1 = torch.randn(1, s_small, c, device="cuda", dtype=torch.bfloat16)
    qkv1 = torch.randn(1, (8 + 2 * 4) * 128, device="cuda", dtype=torch.bfloat16)
    rope1 = torch.randn(1, 96, device="cuda", dtype=torch.float32)
    qn = Magi2ModalityRMSNorm(128, num_modality=num_modality).cuda().bfloat16()
    kn = Magi2ModalityRMSNorm(128, num_modality=num_modality).cuda().bfloat16()
    qn.weight.normal_(1.0, 0.1)
    kn.weight.normal_(1.0, 0.1)

    def _run():
        y_rms = ops.fused_modality_rmsnorm(
            x1, norm1.weight, mod_id, num_modality=num_modality, eps=norm1.eps
        )
        hp, hpo, hr = ops.fused_mhc_norm_project(
            streams1,
            norm_small.weight,
            mhc_small.phi_fused,
            mod_id,
            num_modality=num_modality,
            num_stream=s_small,
            eps=norm_small.eps,
        )
        q, k = ops.fused_qkv_qk_norm_partial_rope(
            qkv1,
            rope1,
            qn.weight,
            kn.weight,
            mod_id,
            num_heads=8,
            num_kv_heads=4,
            head_dim=128,
            num_modality=num_modality,
            q_eps=qn.eps,
            k_eps=kn.eps,
        )
        return y_rms, hp, hpo, hr, q, k

    eager = _run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = _run()
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(captured, eager):
        assert torch.equal(actual, expected)

    # Updating mod_id in-place on device must take effect on graph replay.
    mod_id.fill_(1)
    eager_mod1 = _run()
    graph.replay()
    torch.cuda.synchronize()
    for actual, expected in zip(captured, eager_mod1):
        assert torch.equal(actual, expected)

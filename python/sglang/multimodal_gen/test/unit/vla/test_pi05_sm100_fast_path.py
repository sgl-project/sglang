# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pi0.5 SM100/SM103 Blackwell fused kernels and multi-step graph."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.sample.pi05 import Pi05SamplingParams
from sglang.multimodal_gen.runtime.models.vlas.pi05_sm100_kernels import (
    _pi05_action_in_adarms_kernel,
    _pi05_action_out_euler_kernel,
    get_pi05_request_quality,
    is_sm100_or_sm103_device,
    pi05_adarms_norm,
    pi05_fused_rope_split_kv_mqa_attn,
    pi05_gated_residual_adarms_norm,
    pi05_prefix_kv_only_rope_store,
    pi05_prefix_qkv_rope_store,
    pi05_request_quality,
    pi05_residual_layernorm,
    pi05_residual_rmsnorm,
    pi05_rmsnorm,
    pi05_sm100_fast_path_allowed,
)

_REQUIRE_SM100 = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_sm100_or_sm103_device("cuda:0")),
    reason="Requires SM100/SM103 CUDA device",
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def test_pi05_sampling_params_quality_validation() -> None:
    assert Pi05SamplingParams().quality == "lossless"
    assert Pi05SamplingParams(quality="exact").quality == "exact"
    assert Pi05SamplingParams(quality="high").quality == "high"
    with pytest.raises(ValueError, match="quality"):
        Pi05SamplingParams(quality="invalid_tier")


def test_pi05_request_quality_context_restores_cleanly() -> None:
    assert get_pi05_request_quality() == "lossless"
    with pi05_request_quality("exact"):
        assert get_pi05_request_quality() == "exact"
        assert not pi05_sm100_fast_path_allowed("cuda:0")
        with pi05_request_quality("lossless"):
            assert get_pi05_request_quality() == "lossless"
        assert get_pi05_request_quality() == "exact"
    assert get_pi05_request_quality() == "lossless"


@_REQUIRE_SM100
def test_pi05_rmsnorm_and_residual_rmsnorm_fp64_oracle() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda:0")
    r = torch.randn(1, 137, 2048, device=dev, dtype=torch.bfloat16)
    y = torch.randn(1, 137, 2048, device=dev, dtype=torch.bfloat16)
    w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    eps = 1e-6

    # Standalone RMSNorm
    out = pi05_rmsnorm(r, w, eps)
    ref64 = (
        r.double()
        * torch.rsqrt(r.double().pow(2).mean(dim=-1, keepdim=True) + eps)
        * (1.0 + w.double())
    )
    eager = (
        r
        * torch.rsqrt(r.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        * (1.0 + w.float())
    ).to(torch.bfloat16)
    err_triton = (out.double() - ref64).pow(2).mean().sqrt().item()
    err_eager = (eager.double() - ref64).pow(2).mean().sqrt().item()
    assert err_triton <= err_eager * 1.05 + 1e-6
    assert torch.allclose(out, eager, atol=2e-2, rtol=2e-2)

    # Fused Residual + RMSNorm
    res_out, norm_out = pi05_residual_rmsnorm(r, y, w, eps)
    h64 = r.double() + y.double()
    n64 = (
        h64
        * torch.rsqrt(h64.pow(2).mean(dim=-1, keepdim=True) + eps)
        * (1.0 + w.double())
    )
    h_eg = r + y
    n_eg = (
        h_eg
        * torch.rsqrt(h_eg.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        * (1.0 + w.float())
    ).to(torch.bfloat16)
    assert torch.equal(res_out, h_eg)
    err_res_triton = (norm_out.double() - n64).pow(2).mean().sqrt().item()
    err_res_eager = (n_eg.double() - n64).pow(2).mean().sqrt().item()
    assert err_res_triton <= err_res_eager


@_REQUIRE_SM100
def test_pi05_residual_layernorm_fp64_oracle() -> None:
    torch.manual_seed(1)
    dev = torch.device("cuda:0")
    r = torch.randn(3, 256, 1152, device=dev, dtype=torch.bfloat16)
    y = torch.randn(3, 256, 1152, device=dev, dtype=torch.bfloat16)
    w = torch.randn(1152, device=dev, dtype=torch.bfloat16)
    b = torch.randn(1152, device=dev, dtype=torch.bfloat16)
    eps = 1e-6

    res_out, norm_out = pi05_residual_layernorm(r, y, w, b, eps, return_residual=True)
    none_res, norm_out2 = pi05_residual_layernorm(
        r, y, w, b, eps, return_residual=False
    )
    assert none_res is None
    assert torch.equal(norm_out, norm_out2)

    h64 = r.double() + y.double()
    n64 = F.layer_norm(h64, (1152,), w.double(), b.double(), eps)
    n_eg = F.layer_norm(r + y, (1152,), w, b, eps)
    assert torch.equal(res_out, r + y)
    err_triton = (norm_out.double() - n64).pow(2).mean().sqrt().item()
    err_eager = (n_eg.double() - n64).pow(2).mean().sqrt().item()
    assert err_triton <= err_eager


@_REQUIRE_SM100
def test_pi05_adarms_and_gated_residual_adarms_fp64_oracle() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda:0")
    r = torch.randn(1, 50, 1024, device=dev, dtype=torch.bfloat16)
    y = torch.randn(1, 50, 1024, device=dev, dtype=torch.bfloat16)
    g = torch.randn(1024, device=dev, dtype=torch.bfloat16)
    s1 = torch.randn(1024, device=dev, dtype=torch.float32) + 1.0
    sh = torch.randn(1024, device=dev, dtype=torch.float32)
    eps = 1e-6

    # Standalone AdaRMS
    out = pi05_adarms_norm(r, s1, sh, eps)
    ref64 = (
        r.double()
        * torch.rsqrt(r.double().pow(2).mean(dim=-1, keepdim=True) + eps)
        * s1.double()
        + sh.double()
    )
    eager = (
        r * torch.rsqrt(r.float().pow(2).mean(dim=-1, keepdim=True) + eps) * s1 + sh
    ).to(torch.bfloat16)
    assert (out.double() - ref64).pow(2).mean().sqrt().item() <= (
        eager.double() - ref64
    ).pow(2).mean().sqrt().item() * 1.05 + 1e-6

    # Fused GatedResidual + AdaRMS
    res_out, norm_out = pi05_gated_residual_adarms_norm(
        r, y, g, s1, sh, eps, return_residual=True
    )
    none_res, norm_out2 = pi05_gated_residual_adarms_norm(
        r, y, g, s1, sh, eps, return_residual=False
    )
    assert none_res is None
    assert torch.equal(norm_out, norm_out2)

    h64 = r.double() + y.double() * g.double()
    n64 = (
        h64 * torch.rsqrt(h64.pow(2).mean(dim=-1, keepdim=True) + eps) * s1.double()
        + sh.double()
    )
    h_eg = r + y * g
    n_eg = (
        h_eg * torch.rsqrt(h_eg.float().pow(2).mean(dim=-1, keepdim=True) + eps) * s1
        + sh
    ).to(torch.bfloat16)
    assert (res_out.double() - h64).pow(2).mean().sqrt().item() <= (
        h_eg.double() - h64
    ).pow(2).mean().sqrt().item()
    assert (norm_out.double() - n64).pow(2).mean().sqrt().item() <= (
        n_eg.double() - n64
    ).pow(2).mean().sqrt().item()


@_REQUIRE_SM100
def test_pi05_prefix_qkv_and_kv_only_rope_store() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda:0")
    bsz, seq_len, hq, hd = 2, 95, 8, 256
    qkv = torch.randn(bsz, seq_len, (hq + 2) * hd, device=dev, dtype=torch.bfloat16)
    angles = torch.randn(bsz, seq_len, hd // 2, device=dev, dtype=torch.float32)
    cos_h, sin_h = torch.cos(angles), torch.sin(angles)
    cos_f = torch.cat([cos_h, cos_h], dim=-1)
    sin_f = torch.cat([sin_h, sin_h], dim=-1)

    k_cache = torch.empty(bsz, 1, seq_len, hd, device=dev, dtype=torch.bfloat16)
    v_cache = torch.empty(bsz, 1, seq_len, hd, device=dev, dtype=torch.bfloat16)
    q_out = pi05_prefix_qkv_rope_store(qkv, cos_h, sin_h, k_cache, v_cache, hq, hd)

    q_ref = qkv[..., : hq * hd].view(bsz, seq_len, hq, hd).float()
    k_ref = qkv[..., hq * hd : (hq + 1) * hd].view(bsz, seq_len, 1, hd).float()
    v_ref = qkv[..., (hq + 1) * hd :].view(bsz, seq_len, 1, hd)
    q_rot = (q_ref * cos_f.unsqueeze(2) + _rotate_half(q_ref) * sin_f.unsqueeze(2)).to(
        torch.bfloat16
    )
    k_rot = (
        (k_ref * cos_f.unsqueeze(2) + _rotate_half(k_ref) * sin_f.unsqueeze(2))
        .transpose(1, 2)
        .to(torch.bfloat16)
    )
    assert torch.allclose(q_out, q_rot, atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_cache, k_rot, atol=2e-2, rtol=2e-2)
    assert torch.equal(v_cache, v_ref.transpose(1, 2))

    # KV-only last-layer kernel
    k_cache2 = torch.empty_like(k_cache)
    v_cache2 = torch.empty_like(v_cache)
    kv = qkv[..., hq * hd :].contiguous()
    pi05_prefix_kv_only_rope_store(kv, cos_h, sin_h, k_cache2, v_cache2, hd)
    assert torch.equal(k_cache2, k_cache)
    assert torch.equal(v_cache2, v_cache)


@_REQUIRE_SM100
@pytest.mark.parametrize("bsz", [1, 2])
@pytest.mark.parametrize("masked", [False, True])
def test_pi05_fused_rope_split_kv_mqa_attn_fp64_oracle(bsz: int, masked: bool) -> None:
    torch.manual_seed(4 + bsz * 10 + int(masked))
    dev = torch.device("cuda:0")
    t_q, l_p, hq, hd = 50, 317, 8, 256
    qkv = torch.randn(bsz, t_q, (hq + 2) * hd, device=dev, dtype=torch.bfloat16)
    pk = torch.randn(bsz, 1, l_p, hd, device=dev, dtype=torch.bfloat16)
    pv = torch.randn(bsz, 1, l_p, hd, device=dev, dtype=torch.bfloat16)
    angles = torch.randn(bsz, t_q, hd // 2, device=dev, dtype=torch.float32)
    cos_h, sin_h = torch.cos(angles), torch.sin(angles)

    pad_mask = None
    if masked:
        pad_mask = torch.ones((bsz, l_p), dtype=torch.bool, device=dev)
        pad_mask[:, -47:] = False
        if bsz > 1:
            pad_mask[1, :32] = False

    out = pi05_fused_rope_split_kv_mqa_attn(
        qkv,
        pk,
        pv,
        cos_h,
        sin_h,
        num_heads=hq,
        head_dim=hd,
        prefix_pad_masks=pad_mask,
    )

    # True FP64 oracle
    c64 = torch.cat([cos_h, cos_h], dim=-1).double().unsqueeze(2)
    s64 = torch.cat([sin_h, sin_h], dim=-1).double().unsqueeze(2)
    q64 = qkv[..., : hq * hd].view(bsz, t_q, hq, hd).double()
    ks64 = qkv[..., hq * hd : (hq + 1) * hd].view(bsz, t_q, 1, hd).double()
    vs64 = qkv[..., (hq + 1) * hd :].view(bsz, t_q, 1, hd).double()
    q64 = (q64 * c64 + _rotate_half(q64) * s64).transpose(1, 2)
    ks64 = (ks64 * c64 + _rotate_half(ks64) * s64).transpose(1, 2)
    k64 = torch.cat([pk.double(), ks64], dim=2)
    v64 = torch.cat([pv.double(), vs64.transpose(1, 2)], dim=2)
    scores = torch.matmul(q64, k64.transpose(-1, -2)) * (hd**-0.5)
    if pad_mask is not None:
        full_mask = torch.cat(
            [pad_mask, torch.ones((bsz, t_q), dtype=torch.bool, device=dev)], dim=1
        )
        scores = scores.masked_fill(~full_mask[:, None, None, :], float("-inf"))
    ref64 = (
        torch.matmul(torch.softmax(scores, dim=-1), v64)
        .transpose(1, 2)
        .reshape(bsz, t_q, hq * hd)
    )

    # Eager BF16 SDPA baseline
    c_bf = torch.cat([cos_h, cos_h], dim=-1).to(torch.bfloat16).unsqueeze(2)
    s_bf = torch.cat([sin_h, sin_h], dim=-1).to(torch.bfloat16).unsqueeze(2)
    qb = qkv[..., : hq * hd].view(bsz, t_q, hq, hd)
    ksb = qkv[..., hq * hd : (hq + 1) * hd].view(bsz, t_q, 1, hd)
    vsb = qkv[..., (hq + 1) * hd :].view(bsz, t_q, 1, hd)
    qb = (qb * c_bf + _rotate_half(qb) * s_bf).transpose(1, 2)
    ksb = (ksb * c_bf + _rotate_half(ksb) * s_bf).transpose(1, 2)
    kb = torch.cat([pk, ksb], dim=2)
    vb = torch.cat([pv, vsb.transpose(1, 2)], dim=2)
    sdpa_mask = None
    if pad_mask is not None:
        full_mask = torch.cat(
            [pad_mask, torch.ones((bsz, t_q), dtype=torch.bool, device=dev)], dim=1
        )
        sdpa_mask = full_mask[:, None, None, :].expand(bsz, 1, t_q, l_p + t_q)
    eager = (
        F.scaled_dot_product_attention(qb, kb, vb, attn_mask=sdpa_mask, enable_gqa=True)
        .transpose(1, 2)
        .reshape(bsz, t_q, hq * hd)
    )

    err_triton = (out.double() - ref64).pow(2).mean().sqrt().item()
    err_eager = (eager.double() - ref64).pow(2).mean().sqrt().item()
    assert err_triton <= err_eager * 1.05 + 1e-6
    assert torch.allclose(out, eager, atol=2e-2, rtol=2e-2)


@_REQUIRE_SM100
def test_pi05_fused_action_in_adarms_and_action_out_euler() -> None:
    torch.manual_seed(5)
    dev = torch.device("cuda:0")
    x_t = torch.randn(1, 50, 32, device=dev, dtype=torch.float32)
    w_in = torch.randn(1024, 32, device=dev, dtype=torch.float32)
    b_in = torch.randn(1024, device=dev, dtype=torch.float32)
    s1 = torch.randn(1024, device=dev, dtype=torch.float32) + 1.0
    sh = torch.randn(1024, device=dev, dtype=torch.float32)
    eps = 1e-6

    res_out = torch.empty(1, 50, 1024, device=dev, dtype=torch.bfloat16)
    norm_out = torch.empty(1, 50, 1024, device=dev, dtype=torch.bfloat16)
    _pi05_action_in_adarms_kernel[(50,)](
        x_t,
        w_in.t().contiguous(),
        b_in,
        s1,
        sh,
        res_out,
        norm_out,
        32,
        1024,
        N=1024,
        K=32,
        eps=eps,
        num_warps=8,
    )
    res_ref = F.linear(x_t, w_in, b_in).to(torch.bfloat16)
    norm_ref = (
        res_ref
        * torch.rsqrt(res_ref.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        * s1
        + sh
    ).to(torch.bfloat16)
    assert torch.allclose(res_out, res_ref, atol=2e-2, rtol=2e-2)
    assert torch.allclose(norm_out, norm_ref, atol=2e-2, rtol=2e-2)

    # action_out_proj + Euler update
    h = torch.randn(1, 50, 1024, device=dev, dtype=torch.bfloat16)
    w_out = torch.randn(32, 1024, device=dev, dtype=torch.float32)
    b_out = torch.randn(32, device=dev, dtype=torch.float32)
    dt = -0.1
    xt_triton = x_t.clone()
    _pi05_action_out_euler_kernel[(50, 32)](
        h, w_out, b_out, xt_triton, 1024, 1024, K=1024, N=32, dt=dt, num_warps=4
    )
    xt_ref = x_t + dt * F.linear(h.float(), w_out, b_out)
    assert torch.allclose(xt_triton, xt_ref, atol=1e-4, rtol=1e-4)

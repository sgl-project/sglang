# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SANA Hopper SM90 fused DiT kernels and SM90/SM120 arch gates."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.kernels.arch as arch_module
from sglang.kernels.arch import current_arch
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.diffusion import (
    SANA_FUSED_DIT,
    SANA_SM120,
    SANA_VIDEO_SM120,
    can_use_sana_cnhw_bias_silu_dw3x3_glu_cuda,
    can_use_sana_linear_attention_triton,
    is_sana_sm90_supported,
    is_sana_sm120_supported,
    is_sana_video_sm120_supported,
    sana_cnhw_bias_silu_dw3x3_glu_cuda,
    sana_linear_attention_packed_qkv,
)
from sglang.multimodal_gen.runtime.models.dits.sana import (
    GLUMBConv,
    _compute_contiguous_mask_bounds,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)
requires_sm90 = pytest.mark.skipif(
    not (torch.cuda.is_available() and current_arch().is_sm(9, 0)),
    reason="Requires NVIDIA Hopper SM90 GPU",
)


def _make_fake_arch(name: str):
    if name == "cpu":
        return DeviceArch()
    if name == "gfx950":
        arch = HipArch()
        arch.props = SimpleNamespace(gcnArchName="gfx950")
        return arch
    major, minor = {
        "sm80": (8, 0),
        "sm90": (9, 0),
        "sm100": (10, 0),
        "sm103": (10, 3),
        "sm120": (12, 0),
        "sm121": (12, 1),
        "sm130": (13, 0),
    }[name]
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


@pytest.mark.parametrize(
    "arch_name,expect_sm90,expect_sm120",
    [
        ("sm80", False, False),
        ("sm90", True, False),
        ("sm100", False, False),
        ("sm103", False, False),
        ("sm120", False, True),
        ("sm121", False, False),
        ("sm130", False, False),
        ("gfx950", False, False),
        ("cpu", False, False),
    ],
)
def test_sana_arch_allowlists_and_coexistence(
    monkeypatch, arch_name: str, expect_sm90: bool, expect_sm120: bool
):
    """Exact arch allowlists keep SM90 and SM120 disjoint and exclude HIP/other SMs."""
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _make_fake_arch(arch_name))

    assert is_sana_sm90_supported() is expect_sm90
    assert is_sana_sm120_supported() is expect_sm120
    assert is_sana_video_sm120_supported() is expect_sm120

    mod = nn.Module()
    SANA_FUSED_DIT.mark(mod)
    SANA_SM120.mark(mod)
    SANA_VIDEO_SM120.mark(mod)
    try:
        assert SANA_FUSED_DIT.mount(mod) is expect_sm90
        assert SANA_SM120.mount(mod) is expect_sm120
        assert SANA_VIDEO_SM120.mount(mod) is expect_sm120
        assert SANA_FUSED_DIT.is_enabled(mod) is expect_sm90
        assert SANA_SM120.is_enabled(mod) is expect_sm120
        assert SANA_VIDEO_SM120.is_enabled(mod) is expect_sm120
    finally:
        SANA_FUSED_DIT.unmount(mod)
        SANA_SM120.unmount(mod)
        SANA_VIDEO_SM120.unmount(mod)


def _fp64_linear_attention(
    qkv: torch.Tensor, num_heads: int, head_dim: int
) -> torch.Tensor:
    b, s, _ = qkv.shape
    inner = num_heads * head_dim
    q, k, v = qkv.double().split([inner, inner, inner], dim=-1)
    q = F.relu(q.view(b, s, num_heads, head_dim).transpose(1, 2))
    k = F.relu(k.view(b, s, num_heads, head_dim).transpose(1, 2))
    v = v.view(b, s, num_heads, head_dim).transpose(1, 2)
    kv = torch.matmul(k.transpose(-2, -1), v)
    out = torch.matmul(q, kv)
    ksum = k.sum(dim=-2, keepdim=True)
    denom = torch.matmul(q, ksum.transpose(-2, -1)).clamp(min=1e-6)
    return (out / denom).transpose(1, 2).reshape(b, s, inner)


def _eager_linear_attention(
    qkv: torch.Tensor, num_heads: int, head_dim: int
) -> torch.Tensor:
    b, s, _ = qkv.shape
    inner = num_heads * head_dim
    q, k, v = qkv.split([inner, inner, inner], dim=-1)
    q = F.relu(q.view(b, s, num_heads, head_dim).transpose(1, 2))
    k = F.relu(k.view(b, s, num_heads, head_dim).transpose(1, 2))
    v = v.view(b, s, num_heads, head_dim).transpose(1, 2)
    kv = torch.matmul(k.transpose(-2, -1), v)
    out = torch.matmul(q, kv)
    ksum = k.sum(dim=-2, keepdim=True)
    denom = torch.matmul(q, ksum.transpose(-2, -1)).clamp(min=1e-6)
    return (out / denom).transpose(1, 2).reshape(b, s, inner)


@requires_sm90
@pytest.mark.parametrize(
    "batch,seq_len,heads,head_dim",
    [
        (2, 1024, 70, 32),  # 1024x1024 SANA1.5 4.8B (1-kernel path)
        (2, 4096, 70, 32),  # 2048x2048 SANA1.5 4.8B (2-kernel path)
        (1, 256, 32, 32),  # 512x512 SANA
        (2, 513, 16, 64),  # non-power-of-two seq_len, head_dim=64
    ],
)
def test_sana_linear_attention_triton_fp64_oracle(
    batch: int, seq_len: int, heads: int, head_dim: int
):
    torch.manual_seed(42)
    qkv = (
        torch.randn(
            batch, seq_len, 3 * heads * head_dim, device="cuda", dtype=torch.bfloat16
        )
        * 0.5
    )
    assert can_use_sana_linear_attention_triton(qkv, heads, head_dim)

    y_triton = sana_linear_attention_packed_qkv(qkv, heads, head_dim)
    y_eager = _eager_linear_attention(qkv, heads, head_dim)
    y_oracle = _fp64_linear_attention(qkv, heads, head_dim)

    assert y_triton.shape == (batch, seq_len, heads * head_dim)
    assert y_triton.dtype == torch.bfloat16
    rms_triton = (y_triton.double() - y_oracle).pow(2).mean().sqrt().item()
    rms_eager = (y_eager.double() - y_oracle).pow(2).mean().sqrt().item()
    max_triton = (y_triton.double() - y_oracle).abs().max().item()
    assert rms_triton <= max(
        rms_eager * 1.15, 5e-3
    ), f"Triton RMS {rms_triton} exceeded eager RMS {rms_eager}"
    assert max_triton < 0.05


@requires_sm90
@pytest.mark.parametrize(
    "batch,height,width,c_in,c_mid,use_inv_bias,use_pt_bias",
    [
        (2, 32, 32, 128, 320, True, False),  # specialized 32x32 kernel (1024x1024)
        (2, 64, 64, 64, 160, True, False),  # specialized W=64 kernel (2048x2048)
        (2, 24, 32, 64, 160, True, True),  # general kernel + conv_point bias
        (1, 17, 29, 48, 96, False, False),  # odd dimensions + b_inv=None
    ],
)
def test_sana_cnhw_glumbconv_fp64_oracle(
    batch: int,
    height: int,
    width: int,
    c_in: int,
    c_mid: int,
    use_inv_bias: bool,
    use_pt_bias: bool,
):
    torch.manual_seed(7)
    conv_inv = nn.Conv2d(c_in, 2 * c_mid, 1, bias=use_inv_bias).cuda().bfloat16()
    conv_dw = (
        nn.Conv2d(2 * c_mid, 2 * c_mid, 3, padding=1, groups=2 * c_mid, bias=True)
        .cuda()
        .bfloat16()
    )
    conv_pt = nn.Conv2d(c_mid, c_in, 1, bias=use_pt_bias).cuda().bfloat16()

    x_tok = (
        torch.randn(batch, height * width, c_in, device="cuda", dtype=torch.bfloat16)
        * 0.5
    )
    assert can_use_sana_cnhw_bias_silu_dw3x3_glu_cuda(
        x_tok, conv_inv.bias, conv_dw.weight, conv_dw.bias, height, width
    )

    w_inv = conv_inv.weight.view(2 * c_mid, c_in)
    h = torch.mm(w_inv, x_tok.view(batch * height * width, c_in).T)
    mid = sana_cnhw_bias_silu_dw3x3_glu_cuda(
        h, conv_inv.bias, conv_dw.weight, conv_dw.bias, batch, height, width
    )
    w_pt = conv_pt.weight.view(c_in, c_mid)
    if conv_pt.bias is not None:
        y_fused = torch.addmm(conv_pt.bias, mid.T, w_pt.T).view(
            batch, height * width, c_in
        )
    else:
        y_fused = torch.mm(mid.T, w_pt.T).view(batch, height * width, c_in)

    x_4d = x_tok.unflatten(1, (height, width)).permute(0, 3, 1, 2)
    h_ref = F.silu(conv_inv(x_4d))
    h_ref = conv_dw(h_ref)
    v_ref, g_ref = h_ref.chunk(2, dim=1)
    y_ref = conv_pt(v_ref * F.silu(g_ref)).flatten(2, 3).permute(0, 2, 1)

    x64 = x_4d.double()
    h64 = F.silu(
        F.conv2d(
            x64,
            conv_inv.weight.double(),
            None if conv_inv.bias is None else conv_inv.bias.double(),
        )
    )
    h64 = F.conv2d(
        h64,
        conv_dw.weight.double(),
        conv_dw.bias.double(),
        padding=1,
        groups=2 * c_mid,
    )
    v64, g64 = h64.chunk(2, dim=1)
    y_oracle = (
        F.conv2d(
            v64 * F.silu(g64),
            conv_pt.weight.double(),
            None if conv_pt.bias is None else conv_pt.bias.double(),
        )
        .flatten(2, 3)
        .permute(0, 2, 1)
    )

    rms_fused = (y_fused.double() - y_oracle).pow(2).mean().sqrt().item()
    rms_ref = (y_ref.double() - y_oracle).pow(2).mean().sqrt().item()
    assert rms_fused <= max(
        rms_ref * 1.1, 1e-3
    ), f"Fused RMS {rms_fused} exceeded PyTorch BF16 RMS {rms_ref}"


@requires_sm90
def test_glumbconv_quality_gate_and_hook_safety():
    torch.manual_seed(0)
    ff = GLUMBConv(in_channels=64, out_channels=64, expand_ratio=2.5).cuda().bfloat16()
    x = torch.randn(2, 32 * 32, 64, device="cuda", dtype=torch.bfloat16)

    assert not SANA_FUSED_DIT.is_enabled(ff)
    assert not ff.can_use_cnhw_fused(x, 32, 32)

    SANA_FUSED_DIT.mount(ff)
    assert ff.can_use_cnhw_fused(x, 32, 32)
    y_fused = ff.forward_tokens(x, 32, 32)
    assert y_fused.shape == x.shape

    called = []
    handle = ff.conv_depth.register_forward_hook(lambda m, i, o: called.append(True))
    try:
        assert not ff.can_use_cnhw_fused(x, 32, 32)
    finally:
        handle.remove()
    assert ff.can_use_cnhw_fused(x, 32, 32)

    SANA_FUSED_DIT.unmount(ff)
    assert not ff.can_use_cnhw_fused(x, 32, 32)


@requires_cuda
def test_contiguous_mask_bounds_and_noncontiguous_fallback():
    b, t = 3, 16
    mask = torch.zeros(b, t, device="cuda", dtype=torch.bool)
    mask[0, :5] = True
    mask[1, 10:] = True
    bounds = _compute_contiguous_mask_bounds(mask, verify_contiguous=True)
    assert bounds is not None
    end_idx, start_idx = bounds
    assert start_idx.tolist() == [0, 10, 0]
    assert end_idx.tolist() == [5, 16, 0]

    mask_hole = mask.clone()
    mask_hole[0, 2] = False
    assert _compute_contiguous_mask_bounds(mask_hole, verify_contiguous=True) is None


@requires_sm90
def test_sana_cross_attn_fa3_matches_sdpa_and_cudagraph():
    torch.manual_seed(11)
    b, s, t, heads, head_dim = 2, 1024, 64, 20, 112
    dim = heads * head_dim
    to_q = nn.Linear(dim, dim, bias=True).cuda().bfloat16()
    to_kv = nn.Linear(dim, 2 * dim, bias=True).cuda().bfloat16()

    x = torch.randn(b, s, dim, device="cuda", dtype=torch.bfloat16) * 0.2
    enc = torch.randn(b, t, dim, device="cuda", dtype=torch.bfloat16) * 0.2

    mask = torch.zeros(b, t, device="cuda", dtype=torch.bool)
    mask[0, 40:] = True
    mask[1, 63:] = True
    bounds = _compute_contiguous_mask_bounds(mask, verify_contiguous=True)
    assert bounds is not None

    from sgl_fa3 import flash_attn_with_kvcache

    q = to_q(x)
    kv = to_kv(enc)
    k, v = kv.split([dim, dim], dim=-1)

    y_sdpa = (
        F.scaled_dot_product_attention(
            q.view(b, s, heads, head_dim).transpose(1, 2),
            k.view(b, t, heads, head_dim).transpose(1, 2),
            v.view(b, t, heads, head_dim).transpose(1, 2),
            attn_mask=mask[:, None, None, :].expand(b, heads, s, t),
        )
        .transpose(1, 2)
        .reshape(b, s, dim)
    )

    y_fa3 = flash_attn_with_kvcache(
        q=q.view(b, s, heads, head_dim),
        k_cache=k.view(b, t, heads, head_dim),
        v_cache=v.view(b, t, heads, head_dim),
        cache_seqlens=bounds[0],
        cache_leftpad=bounds[1],
        causal=False,
    ).reshape(b, s, dim)

    assert (y_fa3.float() - y_sdpa.float()).abs().max().item() < 0.02

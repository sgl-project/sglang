# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SANA-Video fused Triton DiT kernels and quality-gated integration."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    SANA_VIDEO_FUSED_OPS,
    can_use_sana_video_linear_attn_fused,
    can_use_sana_video_res_gate_ln_modulate,
    can_use_sana_video_silu_dw3x3_glu,
    sana_video_fused_linear_attention,
    sana_video_res_gate_ln_modulate,
    sana_video_silu_dw3x3_glu,
)
from sglang.multimodal_gen.runtime.models.dits.sana_video import (
    SanaVideoRotaryPosEmbed,
    SanaVideoTransformerBlock,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for SANA-Video Triton kernels"
)


@pytest.mark.parametrize("seq_len,num_heads,head_dim", [(192, 4, 32), (512, 20, 112)])
@torch.no_grad()
def test_sana_video_fused_linear_attention_vs_fp64_oracle(
    seq_len: int, num_heads: int, head_dim: int
):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(0)
    b = 1
    d = num_heads * head_dim
    qkv = torch.randn(b, seq_len, 3 * d, device=device, dtype=dtype)
    wq = torch.randn(d, device=device, dtype=dtype)
    wk = torch.randn(d, device=device, dtype=dtype)
    angles = torch.randn(seq_len, head_dim // 2, device=device, dtype=torch.float64)
    cos_64 = torch.cos(angles).repeat_interleave(2, dim=-1)
    sin_64 = torch.sin(angles).repeat_interleave(2, dim=-1)
    cos_32 = cos_64.to(torch.float32).contiguous()
    sin_32 = sin_64.to(torch.float32).contiguous()

    assert can_use_sana_video_linear_attn_fused(
        qkv, wq, wk, cos_32, sin_32, num_heads, head_dim
    )
    got = sana_video_fused_linear_attention(
        qkv, wq, wk, cos_32, sin_32, 1e-5, num_heads, head_dim
    )
    # Deterministic across repeated calls
    got2 = sana_video_fused_linear_attention(
        qkv, wq, wk, cos_32, sin_32, 1e-5, num_heads, head_dim
    )
    assert torch.equal(got, got2)

    # Eager BF16 reference
    q_raw, k_raw, v_raw = qkv.split(d, dim=-1)

    def _rmsnorm(x, w):
        xf = x.float()
        return (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()
        ).to(dtype)

    def _rope(x, c, s):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.empty_like(x)
        out[..., 0::2] = x1 * c[None, :, None, 0::2] - x2 * s[None, :, None, 1::2]
        out[..., 1::2] = x1 * s[None, :, None, 1::2] + x2 * c[None, :, None, 0::2]
        return out

    q_e = F.relu(_rmsnorm(q_raw, wq).view(b, seq_len, num_heads, head_dim))
    k_e = F.relu(_rmsnorm(k_raw, wk).view(b, seq_len, num_heads, head_dim))
    v_e = v_raw.view(b, seq_len, num_heads, head_dim)
    qr_e = _rope(q_e, cos_64, sin_64).to(dtype).permute(0, 2, 3, 1)
    kr_e = _rope(k_e, cos_64, sin_64).to(dtype).permute(0, 2, 3, 1)
    qp_e = q_e.permute(0, 2, 3, 1)
    kp_e = k_e.permute(0, 2, 3, 1)
    vp_e = v_e.permute(0, 2, 3, 1)
    nm_e = 1.0 / (kp_e.sum(dim=-1, keepdim=True).transpose(-2, -1) @ qp_e + 1e-15)
    sc_e = vp_e.float() @ kr_e.float().transpose(-1, -2)
    ref = ((sc_e @ qr_e.float()) * nm_e).flatten(1, 2).transpose(1, 2).to(dtype)

    # FP64 oracle
    q64, k64, v64 = qkv.double().split(d, dim=-1)
    q64 = F.relu(
        (
            q64 * torch.rsqrt(q64.pow(2).mean(-1, keepdim=True) + 1e-5) * wq.double()
        ).view(b, seq_len, num_heads, head_dim)
    )
    k64 = F.relu(
        (
            k64 * torch.rsqrt(k64.pow(2).mean(-1, keepdim=True) + 1e-5) * wk.double()
        ).view(b, seq_len, num_heads, head_dim)
    )
    v64 = v64.view(b, seq_len, num_heads, head_dim)
    qr64 = _rope(q64, cos_64, sin_64).permute(0, 2, 3, 1)
    kr64 = _rope(k64, cos_64, sin_64).permute(0, 2, 3, 1)
    qp64 = q64.permute(0, 2, 3, 1)
    kp64 = k64.permute(0, 2, 3, 1)
    vp64 = v64.permute(0, 2, 3, 1)
    nm64 = 1.0 / (kp64.sum(dim=-1, keepdim=True).transpose(-2, -1) @ qp64 + 1e-15)
    oracle = (
        ((vp64 @ kr64.transpose(-1, -2)) @ qr64 * nm64).flatten(1, 2).transpose(1, 2)
    )

    got_rms = (got.double() - oracle).pow(2).mean().sqrt().item()
    ref_rms = (ref.double() - oracle).pow(2).mean().sqrt().item()
    assert got_rms <= ref_rms * 1.05


@pytest.mark.parametrize("n,h,w,c_half", [(3, 7, 11, 128), (4, 15, 26, 384)])
@torch.no_grad()
def test_sana_video_silu_dw3x3_glu_vs_fp64_oracle(n: int, h: int, w: int, c_half: int):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(1)
    c_full = 2 * c_half
    x = torch.randn(n, h, w, c_full, device=device, dtype=dtype)
    b_inv = torch.randn(c_full, device=device, dtype=dtype) * 0.2
    w_dw = torch.randn(c_full, 1, 3, 3, device=device, dtype=dtype) * 0.2
    b_dw = torch.randn(c_full, device=device, dtype=dtype) * 0.2

    assert can_use_sana_video_silu_dw3x3_glu(x, b_inv, w_dw, b_dw)
    got = sana_video_silu_dw3x3_glu(x, b_inv, w_dw, b_dw)

    # Eager BF16 reference
    x_nchw = x.permute(0, 3, 1, 2).contiguous()
    y_e = F.silu(x_nchw + b_inv[None, :, None, None])
    y_e = F.conv2d(y_e, w_dw, b_dw, padding=1, groups=c_full)
    a_e, g_e = y_e.chunk(2, dim=1)
    ref = (a_e * F.silu(g_e)).permute(0, 2, 3, 1).contiguous()

    # FP64 oracle
    x64 = x.double().permute(0, 3, 1, 2)
    y64 = F.silu(x64 + b_inv.double()[None, :, None, None])
    y64 = F.conv2d(y64, w_dw.double(), b_dw.double(), padding=1, groups=c_full)
    a64, g64 = y64.chunk(2, dim=1)
    oracle = (a64 * F.silu(g64)).permute(0, 2, 3, 1)

    got_rms = (got.double() - oracle).pow(2).mean().sqrt().item()
    ref_rms = (ref.double() - oracle).pow(2).mean().sqrt().item()
    assert got_rms <= ref_rms * 1.05


@pytest.mark.parametrize("mode", ["norm_only", "ungated_res", "gated_res"])
@torch.no_grad()
def test_sana_video_res_gate_ln_modulate_vs_fp64_oracle(mode: str):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(2)
    b, s, d = 1, 256, 2240
    res = torch.randn(b, s, d, device=device, dtype=dtype)
    upd = (
        None
        if mode == "norm_only"
        else torch.randn(b, s, d, device=device, dtype=dtype)
    )
    gate = (
        torch.randn(b, 1, d, device=device, dtype=dtype) * 0.5
        if mode == "gated_res"
        else None
    )
    scale = torch.randn(b, 1, d, device=device, dtype=dtype) * 0.2
    shift = torch.randn(b, 1, d, device=device, dtype=dtype) * 0.2

    assert can_use_sana_video_res_gate_ln_modulate(res, scale, shift)
    got_n, got_r = sana_video_res_gate_ln_modulate(
        res, upd, gate, scale, shift, 1e-6, return_residual=(upd is not None)
    )

    if upd is None:
        res_64 = res.double()
        res_e = res
    elif gate is None:
        res_64 = res.double() + upd.double()
        res_e = res + upd
    else:
        res_64 = res.double() + gate.double() * upd.double()
        res_e = res + gate * upd

    ref_n = (
        F.layer_norm(res_e.float(), (d,), None, None, 1e-6) * (1.0 + scale.float())
        + shift.float()
    ).to(dtype)
    oracle_n = (
        F.layer_norm(res_64, (d,), None, None, 1e-6) * (1.0 + scale.double())
        + shift.double()
    )

    got_rms = (got_n.double() - oracle_n).pow(2).mean().sqrt().item()
    ref_rms = (ref_n.double() - oracle_n).pow(2).mean().sqrt().item()
    assert got_rms <= ref_rms * 1.05
    if upd is not None:
        assert got_r is not None
        got_r_rms = (got_r.double() - res_64).pow(2).mean().sqrt().item()
        ref_r_rms = (res_e.double() - res_64).pow(2).mean().sqrt().item()
        assert got_r_rms <= ref_r_rms * 1.05


@torch.no_grad()
def test_sana_video_block_quality_toggle_and_cfg_prefix(
    single_process_model_parallel,
):
    device = torch.device("cuda")
    dtype = torch.bfloat16
    torch.manual_seed(7)
    dim, heads, hd = 256, 4, 64
    block = (
        SanaVideoTransformerBlock(dim, heads, hd, heads, hd, dim, 2.0, 1e-6, False)
        .to(device=device, dtype=dtype)
        .eval()
    )
    for p_param in block.parameters():
        p_param.copy_(torch.randn(p_param.shape, device=device, dtype=dtype) * 0.05)
    rope = SanaVideoRotaryPosEmbed(hd, (1, 2, 2), max_seq_len=64).to(device=device)

    lat = torch.randn(1, 16, 3, 8, 8, device=device, dtype=dtype)
    f, h, w = 3, 4, 4
    seq = f * h * w
    x = torch.randn(1, seq, dim, device=device, dtype=dtype)
    enc = torch.randn(1, 32, dim, device=device, dtype=dtype)
    mask = torch.zeros(1, 32, device=device, dtype=torch.long)
    mask[:, :10] = 1
    ts = torch.randn(1, 1, 6 * dim, device=device, dtype=dtype) * 0.1
    rot64 = rope(lat)
    rot32 = rope.get_fp32_cos_sin(lat)

    # Exact mode must keep SANA_VIDEO_FUSED_OPS disabled and stay bit-exact
    toggle_quality_fusions([block], "exact")
    assert not SANA_VIDEO_FUSED_OPS.is_enabled(block)
    assert not SANA_VIDEO_FUSED_OPS.is_enabled(block.attn1)
    assert not SANA_VIDEO_FUSED_OPS.is_enabled(block.ff)
    y_ex1 = block(x, enc, mask, ts, f, h, w, rot64)
    y_ex2 = block(x, enc, mask, ts, f, h, w, rot64)
    assert torch.equal(y_ex1, y_ex2)

    # Lossless mode enables SANA_VIDEO_FUSED_OPS across all sites
    toggle_quality_fusions([block], "lossless")
    assert SANA_VIDEO_FUSED_OPS.is_enabled(block)
    assert SANA_VIDEO_FUSED_OPS.is_enabled(block.attn1)
    assert SANA_VIDEO_FUSED_OPS.is_enabled(block.ff)

    enc_val = enc[:, :10, :].contiguous()
    kv_val = block.attn2.project_kv(enc_val)
    y_fused, _ = block.forward_fused(
        x, enc_val, None, ts, f, h, w, rot64, fp32_rotary_emb=rot32, cached_kv=kv_val
    )
    cos = F.cosine_similarity(
        y_fused.float().flatten(), y_ex1.float().flatten(), dim=0
    ).item()
    assert cos > 0.999

    # CFG prefix handoff works identically through forward_fused
    handoff: list[torch.Tensor] = []
    y_cond, _ = block.forward_fused(
        x,
        enc_val,
        None,
        ts,
        f,
        h,
        w,
        rot64,
        cfg_prefix=handoff,
        fp32_rotary_emb=rot32,
        cached_kv=kv_val,
    )
    assert len(handoff) == 1
    y_uncond, _ = block.forward_fused(
        x,
        enc_val,
        None,
        ts,
        f,
        h,
        w,
        rot64,
        cfg_prefix=handoff,
        fp32_rotary_emb=rot32,
        cached_kv=kv_val,
    )
    assert len(handoff) == 0
    assert torch.equal(y_cond, y_uncond)

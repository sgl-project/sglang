# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LingBot-World fused Triton kernels and quality-gated DiT fusions."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    LINGBOT_WORLD_FUSED_OPS,
    can_use_lingbot_frame_norm,
    can_use_lingbot_qkv_rmsnorm_rope,
    lingbot_frame_residual_layernorm_scale_shift,
    lingbot_qkv_rmsnorm_interleaved_rope,
    lingbot_self_attn_cam_layernorm,
)
from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.layers.rotary_embedding import (
    apply_flashinfer_rope_qk_inplace,
)
from sglang.multimodal_gen.runtime.models.dits.lingbot_world import (
    CausalLingBotWorldTransformerBlock,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="LingBot-World Triton kernels require CUDA"
)


@requires_cuda
@pytest.mark.parametrize("dim,num_heads", [(256, 2), (1536, 12), (5120, 40)])
@torch.no_grad()
def test_lingbot_qkv_rmsnorm_interleaved_rope_vs_fp64_oracle(dim: int, num_heads: int):
    torch.manual_seed(0)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, s, head_dim = 2, 48, 128
    qkv = torch.randn(b, s, 3 * dim, device=device, dtype=dtype)
    nq = RMSNorm(dim, eps=1e-6).to(device=device, dtype=dtype)
    nk = RMSNorm(dim, eps=1e-6).to(device=device, dtype=dtype)
    nn.init.normal_(nq.weight, mean=1.0, std=0.1)
    nn.init.normal_(nk.weight, mean=1.0, std=0.1)
    angles = torch.randn(s, head_dim // 2, device=device, dtype=torch.float32)
    cs = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()

    assert can_use_lingbot_qkv_rmsnorm_rope(qkv, nq.weight, nk.weight, cs, head_dim)
    qf, kf, vf = lingbot_qkv_rmsnorm_interleaved_rope(
        qkv, nq.weight, nk.weight, cs, 1e-6, head_dim
    )

    # Eager reference
    qr, kr, vr = qkv.chunk(3, dim=-1)
    qr = nq(qr).view(b, s, num_heads, head_dim)
    kr = nk(kr).view(b, s, num_heads, head_dim)
    vr = vr.contiguous().view(b, s, num_heads, head_dim)
    qr, kr = apply_flashinfer_rope_qk_inplace(qr, kr, cs, is_neox=False)

    assert torch.equal(vf, vr)

    # FP64 oracle for Q and K
    c64 = cs[:, : head_dim // 2].double().view(1, s, 1, head_dim // 2)
    s64 = cs[:, head_dim // 2 :].double().view(1, s, 1, head_dim // 2)
    for raw, w, got, ref in [
        (qkv[..., :dim], nq.weight, qf, qr),
        (qkv[..., dim : 2 * dim], nk.weight, kf, kr),
    ]:
        x64 = raw.double()
        xn = (
            x64
            * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-6)
            * w.double()
        ).view(b, s, num_heads, head_dim // 2, 2)
        o64 = torch.stack(
            [
                xn[..., 0] * c64 - xn[..., 1] * s64,
                xn[..., 0] * s64 + xn[..., 1] * c64,
            ],
            dim=-1,
        ).view(b, s, num_heads, head_dim)
        got_rms = (got.double() - o64).pow(2).mean().sqrt().item()
        ref_rms = (ref.double() - o64).pow(2).mean().sqrt().item()
        assert got_rms <= ref_rms * 1.05 + 1e-6
        torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("dim", [256, 1536, 5120])
@pytest.mark.parametrize("has_cam", [True, False])
@torch.no_grad()
def test_lingbot_self_attn_cam_layernorm_vs_fp64_oracle(dim: int, has_cam: bool):
    torch.manual_seed(1)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, f_frames, tpf = 2, 3, 19
    s = f_frames * tpf
    h = torch.randn(b, s, dim, device=device, dtype=dtype)
    attn = torch.randn(b, s, dim, device=device, dtype=dtype)
    gate = torch.randn(b, f_frames, 1, dim, device=device, dtype=torch.float32)
    cam_s = torch.randn(b, s, dim, device=device, dtype=dtype) if has_cam else None
    cam_sh = torch.randn(b, s, dim, device=device, dtype=dtype) if has_cam else None
    ln_w = torch.randn(dim, device=device, dtype=dtype)
    ln_b = torch.randn(dim, device=device, dtype=dtype)

    assert can_use_lingbot_frame_norm(h, f_frames)
    norm_got, h_got = lingbot_self_attn_cam_layernorm(
        h, attn, gate, cam_s, cam_sh, ln_w, ln_b, 1e-6
    )

    h1_e = (
        h.float() + (gate * attn.view(b, f_frames, tpf, dim).float()).flatten(1, 2)
    ).to(dtype)
    h2_e = ((1.0 + cam_s) * h1_e + cam_sh) if has_cam else h1_e
    n_e = F.layer_norm(h2_e.float(), (dim,), ln_w.float(), ln_b.float(), 1e-6).to(dtype)

    h1_64 = h.double() + (
        gate.double() * attn.view(b, f_frames, tpf, dim).double()
    ).flatten(1, 2)
    h2_64 = ((1.0 + cam_s.double()) * h1_64 + cam_sh.double()) if has_cam else h1_64
    m64 = h2_64.mean(dim=-1, keepdim=True)
    n64 = (h2_64 - m64) * torch.rsqrt(
        ((h2_64 - m64) ** 2).mean(dim=-1, keepdim=True) + 1e-6
    ) * ln_w.double() + ln_b.double()

    assert (h_got.double() - h2_64).pow(2).mean().sqrt().item() <= (
        (h2_e.double() - h2_64).pow(2).mean().sqrt().item() * 1.05 + 1e-6
    )
    assert (norm_got.double() - n64).pow(2).mean().sqrt().item() <= (
        (n_e.double() - n64).pow(2).mean().sqrt().item() * 1.05 + 1e-6
    )


@requires_cuda
@pytest.mark.parametrize("dim", [256, 5120])
@pytest.mark.parametrize(
    "mode", ["norm_only", "unit_res", "gated_res", "gated_no_res_out"]
)
@torch.no_grad()
def test_lingbot_frame_residual_layernorm_scale_shift(dim: int, mode: str):
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    b, f_frames, tpf = 2, 3, 17
    s = f_frames * tpf
    r = torch.randn(b, s, dim, device=device, dtype=dtype)
    x = (
        None
        if mode == "norm_only"
        else torch.randn(b, s, dim, device=device, dtype=dtype)
    )
    gate = (
        torch.randn(b, f_frames, 1, dim, device=device, dtype=torch.float32)
        if mode in ("gated_res", "gated_no_res_out")
        else None
    )
    scale = torch.randn(b, f_frames, 1, dim, device=device, dtype=torch.float32)
    shift = torch.randn(b, f_frames, 1, dim, device=device, dtype=torch.float32)
    ret_res = mode != "gated_no_res_out"

    norm_got, res_got = lingbot_frame_residual_layernorm_scale_shift(
        r, x, gate, scale, shift, 1e-6, return_residual=ret_res
    )
    if mode in ("norm_only", "gated_no_res_out"):
        assert res_got is None
    else:
        assert res_got is not None

    if x is None:
        r64 = r.double()
    elif gate is None:
        r64 = r.double() + x.double()
    else:
        r64 = r.double() + (
            gate.double() * x.view(b, f_frames, tpf, dim).double()
        ).flatten(1, 2)
    m64 = r64.mean(dim=-1, keepdim=True)
    n64 = (
        (
            (r64 - m64)
            * torch.rsqrt(((r64 - m64) ** 2).mean(dim=-1, keepdim=True) + 1e-6)
        ).view(b, f_frames, tpf, dim)
        * (1.0 + scale.double())
        + shift.double()
    ).flatten(1, 2)

    assert (norm_got.double() - n64).pow(2).mean().sqrt().item() < 5e-3
    if res_got is not None:
        torch.testing.assert_close(res_got, r64.to(dtype), rtol=1e-2, atol=2e-2)


@requires_cuda
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.no_grad()
def test_lingbot_world_quality_gate_toggle_and_ffn():
    torch.manual_seed(3)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    blk = CausalLingBotWorldTransformerBlock(
        dim=256,
        ffn_dim=512,
        num_heads=2,
        local_attn_size=-1,
        sink_size=3,
        qk_norm="rms_norm_across_heads",
        cross_attn_norm=True,
        eps=1e-6,
        supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
    ).to(device=device, dtype=dtype)
    for p in blk.parameters():
        p.normal_(0.0, 0.02)

    x = torch.randn(1, 36, 256, device=device, dtype=dtype)
    toggle_quality_fusions([blk], "exact")
    assert not FUSED_LINEAR_GELU.is_enabled(blk.ffn)
    assert not LINGBOT_WORLD_FUSED_OPS.is_enabled(blk)
    out_exact = blk._run_ffn(x)

    toggle_quality_fusions([blk], "lossless")
    assert FUSED_LINEAR_GELU.is_enabled(blk.ffn)
    assert LINGBOT_WORLD_FUSED_OPS.is_enabled(blk)
    out_lossless = blk._run_ffn(x)
    torch.testing.assert_close(out_lossless, out_exact, rtol=2e-2, atol=2e-2)

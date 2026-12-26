# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kandinsky 6 SR NDHWC VAE decoder, DiT fusions, and CUDA tile stitching."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    KANDINSKY6_SR_FUSED_OPS,
    k6_ndhwc_pixel_shuffle_2x,
    k6_ndhwc_residual_bias_add_,
    k6_ndhwc_spatial_norm_silu_causal_pad,
    k6_ndhwc_temporal_repeat_causal_pad,
    k6sr_gated_residual_ln_modulate_to_dtype,
    k6sr_ln_modulate_to_dtype,
    k6sr_qk_rmsnorm_matrix_rope,
)
from sglang.multimodal_gen.configs.models.vaes.kandinsky6_sr import (
    Kandinsky6SRVAEArchConfig,
    Kandinsky6SRVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.kandinsky6_sr_vae import (
    Kandinsky6SRVAE,
    _PXSUpsample,
    _SegmentCache,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.kandinsky6_sr.tiled import (
    plan_tiles,
    stitch_tiles,
)

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA",
)


@requires_nvidia_cuda
@pytest.mark.parametrize("channels", [16, 48, 256])
@pytest.mark.parametrize("cache_first", [True, False])
@pytest.mark.parametrize("scale_t,scale_hw", [(1, 1), (2, 4), (4, 8)])
def test_k6_ndhwc_spatial_norm_silu_causal_pad_matches_fp32_ref(
    channels: int, cache_first: bool, scale_t: int, scale_hw: int
):
    torch.manual_seed(0)
    B, TZ, HZ, WZ = 1, 3, 4, 5
    T = 1 + (TZ - 1) * scale_t if cache_first else TZ * scale_t
    H, W = HZ * scale_hw, WZ * scale_hw
    time_pad = 2

    x = torch.randn(
        B, channels, T, H, W, device="cuda", dtype=torch.bfloat16
    ).contiguous(memory_format=torch.channels_last_3d)
    skip = torch.randn_like(x)
    in_bias = torch.randn(channels, device="cuda", dtype=torch.bfloat16) * 0.1
    gamma = torch.randn(channels, device="cuda", dtype=torch.bfloat16)
    y_lat = torch.randn(B, TZ, HZ, WZ, channels, device="cuda", dtype=torch.bfloat16)
    b_lat = torch.randn(B, TZ, HZ, WZ, channels, device="cuda", dtype=torch.bfloat16)
    prev_pad = (
        None
        if cache_first
        else torch.randn(
            B, channels, time_pad, H, W, device="cuda", dtype=torch.bfloat16
        ).contiguous(memory_format=torch.channels_last_3d)
    )
    scale = channels**0.5

    x_in = x.clone()
    out = k6_ndhwc_spatial_norm_silu_causal_pad(
        x_in,
        gamma,
        scale,
        y_lat,
        b_lat,
        cache_first=cache_first,
        time_pad=time_pad,
        prev_pad=prev_pad,
        in_bias=in_bias,
        skip=skip,
        write_back_x=True,
    )
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.shape == (B, channels, T + time_pad, H, W)

    # Reference in FP32
    x_upd_ref = (
        x.float() + skip.float() + in_bias.float().view(1, channels, 1, 1, 1)
    ).to(torch.bfloat16)
    assert torch.allclose(x_in.float(), x_upd_ref.float(), atol=1e-2, rtol=1e-2)

    y_n = y_lat.permute(0, 4, 1, 2, 3).float()
    b_n = b_lat.permute(0, 4, 1, 2, 3).float()
    if cache_first:
        y_up = torch.cat(
            [
                F.interpolate(y_n[:, :, :1], size=(1, H, W), mode="nearest"),
                F.interpolate(y_n[:, :, 1:], size=(T - 1, H, W), mode="nearest"),
            ],
            dim=2,
        )
        b_up = torch.cat(
            [
                F.interpolate(b_n[:, :, :1], size=(1, H, W), mode="nearest"),
                F.interpolate(b_n[:, :, 1:], size=(T - 1, H, W), mode="nearest"),
            ],
            dim=2,
        )
    else:
        y_up = F.interpolate(y_n, size=(T, H, W), mode="nearest")
        b_up = F.interpolate(b_n, size=(T, H, W), mode="nearest")

    ref_body = F.silu(
        F.normalize(x_upd_ref.float(), dim=1)
        * scale
        * gamma.float().view(1, channels, 1, 1, 1)
        * y_up
        + b_up
    )
    pad_ref = (
        ref_body[:, :, :1].expand(-1, -1, time_pad, -1, -1)
        if cache_first
        else prev_pad.float()
    )
    ref = torch.cat([pad_ref, ref_body], dim=2)
    rms = (out.float() - ref).pow(2).mean().sqrt().item()
    assert rms < 0.02, f"RMS error too high: {rms}"


@requires_nvidia_cuda
def test_k6_ndhwc_pixel_shuffle_2x_and_residual_bias():
    torch.manual_seed(1)
    B, C, T, H, W = 1, 32, 3, 6, 8
    y = torch.randn(B, 4 * C, T, H, W, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last_3d
    )
    bias = torch.randn(C, device="cuda", dtype=torch.bfloat16)
    out = k6_ndhwc_pixel_shuffle_2x(y, C, bias=bias)
    assert out.is_contiguous(memory_format=torch.channels_last_3d)

    ref = y.permute(0, 2, 3, 4, 1).view(B, T, H, W, 2, 2, C).permute(
        0, 1, 2, 4, 3, 5, 6
    ).reshape(B, T, H * 2, W * 2, C).permute(0, 4, 1, 2, 3).float() + bias.float().view(
        1, C, 1, 1, 1
    )
    assert torch.allclose(out.float(), ref, atol=2e-2, rtol=1e-2)

    a = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last_3d
    )
    b = torch.randn_like(a)
    expected = a.float() + b.float() + bias.float().view(1, C, 1, 1, 1)
    k6_ndhwc_residual_bias_add_(a, b, bias)
    assert torch.allclose(a.float(), expected, atol=2e-2, rtol=1e-2)


@requires_nvidia_cuda
@pytest.mark.parametrize("cache_first", [True, False])
def test_k6_ndhwc_temporal_repeat_causal_pad(cache_first: bool):
    torch.manual_seed(2)
    B, C, T, H, W = 1, 24, 3, 4, 5
    time_pad = 2
    x = torch.randn(B, C, T, H, W, device="cuda", dtype=torch.bfloat16).contiguous(
        memory_format=torch.channels_last_3d
    )
    prev_pad = (
        None
        if cache_first
        else torch.randn(
            B, C, time_pad, H, W, device="cuda", dtype=torch.bfloat16
        ).contiguous(memory_format=torch.channels_last_3d)
    )
    out = k6_ndhwc_temporal_repeat_causal_pad(
        x, cache_first=cache_first, time_pad=time_pad, prev_pad=prev_pad
    )
    rep = x.repeat_interleave(2, dim=2)
    if cache_first:
        rep = rep[:, :, 1:]
        pad = rep[:, :, :1].expand(-1, -1, time_pad, -1, -1)
    else:
        pad = prev_pad
    ref = torch.cat([pad, rep], dim=2)
    assert torch.equal(out.contiguous(), ref.contiguous())


@requires_nvidia_cuda
@pytest.mark.parametrize("compress_time", [False, True])
def test_folded_pxs_upsample_matches_fp32_reference(compress_time: bool):
    torch.manual_seed(3)
    C = 32
    mod = _PXSUpsample(C, compress_time=compress_time).cuda().to(torch.bfloat16).eval()
    x1 = torch.randn(1, C, 3, 8, 10, device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn(1, C, 2, 8, 10, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        # Reference FP32
        mod_fp32 = _PXSUpsample(C, compress_time=compress_time).cuda().float().eval()
        mod_fp32.load_state_dict({k: v.float() for k, v in mod.state_dict().items()})
        c_ref = _SegmentCache()
        r1 = mod_fp32(x1.float(), c_ref)
        c_ref.first = False
        r2 = mod_fp32(x2.float(), c_ref)

        # Fast NDHWC folded
        for sub in mod.modules():
            if isinstance(sub, torch.nn.Conv3d):
                sub.weight.data = sub.weight.data.contiguous(
                    memory_format=torch.channels_last_3d
                )
        c_fast = _SegmentCache()
        f1 = mod.forward_ndhwc(
            x1.contiguous(memory_format=torch.channels_last_3d), c_fast
        )
        c_fast.first = False
        f2 = mod.forward_ndhwc(
            x2.contiguous(memory_format=torch.channels_last_3d), c_fast
        )

    assert (f1.float() - r1).pow(2).mean().sqrt().item() < 0.03
    assert (f2.float() - r2).pow(2).mean().sqrt().item() < 0.03


@requires_nvidia_cuda
def test_tiny_kandinsky6_sr_vae_ndhwc_decode_and_exact_restore():
    torch.manual_seed(4)
    arch = Kandinsky6SRVAEArchConfig(
        scaling_factor=0.91,
        spatial_factor=4,
        temporal_factor=2,
        encoder_config={
            "ch": 16,
            "ch_mult": [1, 2],
            "num_res_blocks": 1,
            "in_channels": 3,
            "z_channels": 8,
            "temporal_compress_times": 2,
            "temporal_compress_start_level": 0,
            "norm_type": "rms_norm",
        },
        decoder_config={
            "ch": 16,
            "ch_mult": [1, 2, 4],
            "num_res_blocks": 1,
            "out_ch": 3,
            "z_channels": 8,
            "temporal_compress_times": 2,
            "temporal_compress_start_level": 1,
            "norm_type": "rms_norm",
        },
    )
    vae = (
        Kandinsky6SRVAE(Kandinsky6SRVAEConfig(arch_config=arch))
        .cuda()
        .to(torch.bfloat16)
        .eval()
    )
    # Multi-segment latent [5, 4, 1] covers first, middle, and T=1 short final segment!
    z = torch.randn(1, 8, 10, 6, 8, device="cuda", dtype=torch.bfloat16)

    with torch.inference_mode():
        with use_vae_fast_path(vae, False):
            out_exact_before = vae.decode(z).sample
        with use_vae_fast_path(vae, True):
            out_fast = vae.decode(z).sample
        with use_vae_fast_path(vae, False):
            out_exact_after = vae.decode(z).sample

    assert out_fast.is_contiguous()
    assert out_fast.shape == out_exact_before.shape
    assert torch.equal(
        out_exact_before.view(torch.int16), out_exact_after.view(torch.int16)
    )
    rms = (out_fast.float() - out_exact_before.float()).pow(2).mean().sqrt().item()
    assert rms < 0.05, f"Tiny VAE NDHWC RMS too high: {rms}"


@requires_nvidia_cuda
def test_k6sr_dit_fused_kernels_match_fp32_reference():
    torch.manual_seed(5)
    B, S, D = 2, 129, 192
    x = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(B, 1, D, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(B, 1, D, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(B, 1, D, device="cuda", dtype=torch.bfloat16)

    out1, x_fp32 = k6sr_ln_modulate_to_dtype(
        x, shift, scale, out_dtype=torch.bfloat16, eps=1e-5, return_fp32_copy=True
    )
    assert x_fp32 is not None and x_fp32.dtype == torch.float32
    ref1 = (
        F.layer_norm(x.float(), (D,), eps=1e-5) * (scale.float() + 1.0) + shift.float()
    )
    assert torch.allclose(out1.float(), ref1, atol=2e-2, rtol=1e-2)

    out2 = k6sr_gated_residual_ln_modulate_to_dtype(
        x_fp32, delta, gate, shift, scale, out_dtype=torch.bfloat16, eps=1e-5
    )
    ref_x = x.float() + gate.float() * delta.float()
    ref2 = F.layer_norm(ref_x, (D,), eps=1e-5) * (scale.float() + 1.0) + shift.float()
    assert torch.allclose(x_fp32, ref_x, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out2.float(), ref2, atol=2e-2, rtol=1e-2)

    # Fused QK RMSNorm + 2x2 Matrix RoPE
    H, HD = 6, 64
    q = torch.randn(B, S, H, HD, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, S, H, HD, device="cuda", dtype=torch.bfloat16)
    qw = torch.randn(HD, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(HD, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(B, S, 1, HD // 2, device="cuda", dtype=torch.float32)
    rope = torch.stack(
        [angles.cos(), -angles.sin(), angles.sin(), angles.cos()], dim=-1
    ).view(B, S, 1, HD // 2, 2, 2)
    eps = torch.finfo(torch.float32).eps

    q_out, k_out = k6sr_qk_rmsnorm_matrix_rope(q, k, qw, kw, rope, eps=eps)
    q_ref = F.rms_norm(q.float(), (HD,), qw.float(), eps)
    k_ref = F.rms_norm(k.float(), (HD,), kw.float(), eps)
    q_ref = (
        (rope * q_ref.reshape(B, S, H, HD // 2, 1, 2)).sum(dim=-1).reshape(B, S, H, HD)
    )
    k_ref = (
        (rope * k_ref.reshape(B, S, H, HD // 2, 1, 2)).sum(dim=-1).reshape(B, S, H, HD)
    )
    assert torch.allclose(q_out.float(), q_ref, atol=2e-2, rtol=1e-2)
    assert torch.allclose(k_out.float(), k_ref, atol=2e-2, rtol=1e-2)


@requires_nvidia_cuda
def test_stitch_tiles_cuda_matches_cpu():
    torch.manual_seed(6)
    plan = plan_tiles(
        frame_hw=(544, 960), visual_size=512, tiling_scale=2, tile_min_overlap=0.20
    )
    tiles = [
        torch.randint(0, 256, (3, 9, 512, 768), dtype=torch.uint8)
        for _ in range(plan.pixel_grid.total_tiles)
    ]
    out_cpu = stitch_tiles(tiles, plan, use_cuda=False)
    out_gpu = stitch_tiles(tiles, plan, use_cuda=True)
    assert out_gpu.device.type == "cpu" and out_gpu.dtype == torch.uint8
    assert out_gpu.shape == out_cpu.shape
    assert (out_gpu.int() - out_cpu.int()).abs().max().item() <= 1


def test_kandinsky6_sr_fused_site_rejects_missing_blocks():
    mod = torch.nn.Linear(4, 4)
    KANDINSKY6_SR_FUSED_OPS.mark(mod)
    assert not KANDINSKY6_SR_FUSED_OPS.mount(mod)

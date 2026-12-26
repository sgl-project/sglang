# SPDX-License-Identifier: Apache-2.0
"""Unit tests for LTX-2 3D Video VAE vectorized NDHWC Triton fast paths."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import (
    bias_unpatchify_ndhwc_to_ncdhw,
    can_use_pad3d_ndhwc,
    can_use_pixel_norm_silu_pad3d_ndhwc,
    can_use_upsample3d_residual_ndhwc,
    pad3d_ndhwc_replicate_reflect,
    pixel_norm_silu_pad3d_ndhwc,
    upsample3d_residual_ndhwc,
)
from sglang.multimodal_gen.configs.models.vaes.ltx_video import LTXVideoVAEConfig
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.ltx_2_vae import (
    AutoencoderKLLTX2Video,
)

skip_no_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA GPU",
)


@skip_no_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "left,right,pad_h,pad_w", [(1, 1, 1, 1), (2, 0, 1, 1), (0, 0, 1, 2)]
)
def test_pad3d_ndhwc_replicate_reflect_bitexact(dtype, left, right, pad_h, pad_w):
    torch.manual_seed(0)
    x = torch.randn(2, 64, 5, 7, 9, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )
    assert can_use_pad3d_ndhwc(x, left, right, pad_h, pad_w)
    out = pad3d_ndhwc_replicate_reflect(x, left, right, pad_h, pad_w)
    assert out.is_contiguous(memory_format=torch.channels_last_3d)

    parts = []
    if left:
        parts.append(x[:, :, :1].repeat(1, 1, left, 1, 1))
    parts.append(x)
    if right:
        parts.append(x[:, :, -1:].repeat(1, 1, right, 1, 1))
    ref_t = torch.cat(parts, dim=2)
    ref = F.pad(
        ref_t.permute(0, 2, 3, 4, 1),
        (0, 0, pad_w, pad_w, pad_h, pad_h),
        mode="reflect",
    ).permute(0, 4, 1, 2, 3)
    assert torch.equal(out, ref)


@skip_no_cuda
def test_pad3d_ndhwc_streaming_left_pad_and_tiny_guard():
    torch.manual_seed(1)
    x = torch.randn(1, 32, 4, 6, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    prev = torch.randn(1, 32, 2, 6, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    out = pad3d_ndhwc_replicate_reflect(x, 2, 0, 1, 1, left_pad=prev)
    ref_t = torch.cat([prev, x], dim=2)
    ref = F.pad(
        ref_t.permute(0, 2, 3, 4, 1), (0, 0, 1, 1, 1, 1), mode="reflect"
    ).permute(0, 4, 1, 2, 3)
    assert torch.equal(out, ref)

    tiny = torch.randn(1, 32, 2, 1, 4, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    assert not can_use_pad3d_ndhwc(tiny, 1, 1, 1, 1)


@skip_no_cuda
@pytest.mark.parametrize("channels", [128, 256, 512])
def test_pixel_norm_silu_pad3d_ndhwc_accuracy(channels):
    torch.manual_seed(2)
    x = torch.randn(1, channels, 4, 8, 10, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    assert can_use_pixel_norm_silu_pad3d_ndhwc(x, 1e-8, torch.bfloat16, 1, 1, 1, 1)
    out = pixel_norm_silu_pad3d_ndhwc(x, 1e-8, torch.bfloat16, 1, 1, 1, 1)
    assert out.is_contiguous(memory_format=torch.channels_last_3d)

    xf = x.float()
    y_ref = F.silu(xf / torch.sqrt(torch.mean(xf**2, dim=1, keepdim=True) + 1e-8)).to(
        torch.bfloat16
    )
    ref_t = torch.cat([y_ref[:, :, :1], y_ref, y_ref[:, :, -1:]], dim=2)
    ref = F.pad(
        ref_t.permute(0, 2, 3, 4, 1), (0, 0, 1, 1, 1, 1), mode="reflect"
    ).permute(0, 4, 1, 2, 3)
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 0.016
    assert diff.mean().item() < 1e-4


@skip_no_cuda
@pytest.mark.parametrize(
    "stride,upscale_factor,residual",
    [
        ((2, 2, 2), 2, True),
        ((2, 2, 2), 2, False),
        ((1, 2, 2), 1, True),
        ((2, 1, 1), 1, False),
    ],
)
def test_upsample3d_residual_ndhwc_bitexact(stride, upscale_factor, residual):
    torch.manual_seed(3)
    st, sh, sw = stride
    sprod = st * sh * sw
    c_in = 64
    c_conv = (c_in * sprod) // upscale_factor
    x = torch.randn(1, c_in, 4, 6, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    co = torch.randn(1, c_conv, 4, 6, 8, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    trim = st - 1
    res_in = x if residual else None
    assert can_use_upsample3d_residual_ndhwc(co, res_in, stride, upscale_factor, trim)
    out = upsample3d_residual_ndhwc(co, res_in, stride, upscale_factor, trim)
    assert out.is_contiguous(memory_format=torch.channels_last_3d)

    ref = (
        co.reshape(1, -1, st, sh, sw, 4, 6, 8)
        .permute(0, 1, 5, 2, 6, 3, 7, 4)
        .flatten(6, 7)
        .flatten(4, 5)
        .flatten(2, 3)[:, :, trim:]
    )
    if residual:
        res_ref = (
            x.reshape(1, -1, st, sh, sw, 4, 6, 8)
            .permute(0, 1, 5, 2, 6, 3, 7, 4)
            .flatten(6, 7)
            .flatten(4, 5)
            .flatten(2, 3)
            .repeat(1, sprod // upscale_factor, 1, 1, 1)[:, :, trim:]
        )
        ref = ref + res_ref
    assert torch.equal(out, ref)


@skip_no_cuda
def test_bias_unpatchify_ndhwc_to_ncdhw_bitexact():
    torch.manual_seed(4)
    x_pad = torch.randn(1, 64, 5, 8, 10, device="cuda", dtype=torch.bfloat16).to(
        memory_format=torch.channels_last_3d
    )
    bias = torch.randn(48, device="cuda", dtype=torch.bfloat16)
    out = bias_unpatchify_ndhwc_to_ncdhw(
        x_pad, bias, out_channels=3, patch_size_t=1, patch_size=4
    )
    ref_in = (x_pad[:, :48].float() + bias.float().view(1, 48, 1, 1, 1)).to(
        torch.bfloat16
    )
    ref = (
        ref_in.reshape(1, 3, 1, 4, 4, 5, 8, 10)
        .permute(0, 1, 5, 2, 6, 4, 7, 3)
        .flatten(6, 7)
        .flatten(4, 5)
        .flatten(2, 3)
    )
    assert torch.equal(out, ref)


@skip_no_cuda
def test_mini_ltx2_vae_quality_gate_exact_and_lossless():
    torch.manual_seed(5)
    cfg = LTXVideoVAEConfig()
    cfg.arch_config.in_channels = 3
    cfg.arch_config.out_channels = 3
    cfg.arch_config.latent_channels = 16
    cfg.arch_config.block_out_channels = [32, 64]
    cfg.arch_config.down_block_types = ["LTX2VideoDownBlock3D", "LTX2VideoDownBlock3D"]
    cfg.arch_config.spatio_temporal_scaling = [True, True]
    cfg.arch_config.layers_per_block = [1, 1, 1]
    cfg.arch_config.downsample_type = ["spatial", "spatiotemporal"]
    cfg.arch_config.decoder_block_out_channels = [32, 64]
    cfg.arch_config.decoder_spatio_temporal_scaling = [True, True]
    cfg.arch_config.decoder_layers_per_block = [1, 1, 1]
    cfg.arch_config.decoder_inject_noise = [False, False, False]
    cfg.arch_config.upsample_residual = [True, True]
    cfg.arch_config.upsample_factor = [2, 2]
    cfg.arch_config.decoder_spatial_padding_mode = "reflect"
    cfg.arch_config.decoder_causal = False
    cfg.arch_config.patch_size = 4
    cfg.arch_config.patch_size_t = 1
    cfg.arch_config.timestep_conditioning = False
    cfg.load_encoder = False

    vae = AutoencoderKLLTX2Video(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    for mod in vae.modules():
        if isinstance(mod, torch.nn.Conv3d):
            mod.weight.data = mod.weight.data.to(memory_format=torch.channels_last_3d)

    z = torch.randn(1, 16, 3, 4, 6, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out_default = vae.decode(z, return_dict=False)[0]
        with use_vae_decode_quality(vae, "lossless"):
            out_lossless = vae.decode(z, return_dict=False)[0]
        with use_vae_decode_quality(vae, "exact"):
            out_exact = vae.decode(z, return_dict=False)[0]

    assert torch.equal(out_exact, out_default)
    diff = (out_lossless.float() - out_exact.float()).abs()
    assert diff.max().item() <= 0.05
    assert diff.mean().item() < 1e-3

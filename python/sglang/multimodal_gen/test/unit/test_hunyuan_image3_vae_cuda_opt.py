"""Unit tests for HunyuanImage-3.0 AutoencoderKLConv3D CUDA/Triton NDHWC fast path."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_conv3d_hunyuan_image3 import (
    AutoencoderKLConv3D,
    UpsampleDCAE,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuan_image3_vae_cuda_opt import (
    triton_ndhwc_group_norm_silu,
    upsample_dcae_ndhwc,
    winograd_conv3d_sympad,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("apply_silu", [True, False])
@pytest.mark.parametrize("shape", [(1, 128, 4, 64, 64), (2, 256, 2, 33, 47)])
@torch.inference_mode()
def test_triton_ndhwc_group_norm_silu_parity(dtype, apply_silu, shape):
    """Coalesced NDHWC GroupNorm (+SiLU) matches FP32 reference and preserves channels_last_3d."""
    torch.manual_seed(7)
    b, c, t, h, w = shape
    x = torch.randn(shape, device="cuda", dtype=dtype).to(
        memory_format=torch.channels_last_3d
    )
    weight = torch.randn(c, device="cuda", dtype=dtype) * 0.2 + 1.0
    bias = torch.randn(c, device="cuda", dtype=dtype) * 0.1

    out = triton_ndhwc_group_norm_silu(
        x, weight, bias, num_groups=32, eps=1e-6, apply_silu=apply_silu
    )
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.dtype == dtype and out.shape == x.shape

    ref = F.group_norm(x.float(), 32, weight.float(), bias.float(), eps=1e-6)
    if apply_silu:
        ref = F.silu(ref)
    tol = {torch.float32: 1e-4, torch.float16: 5e-3, torch.bfloat16: 3e-2}[dtype]
    assert (out.float() - ref).abs().max().item() < tol


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "shape",
    [
        (1, 128, 4, 128, 128),  # F(4,3), reuse=True (D=4)
        (1, 128, 2, 90, 160),  # F(2,3), odd-div2 H, reuse=False (D=2)
        (1, 128, 4, 70, 131),  # F(2,3), non-div2 W, reuse=True (D=4)
    ],
)
@pytest.mark.parametrize("with_residual", [False, True])
@torch.inference_mode()
def test_winograd_conv3d_sympad_parity(shape, with_residual):
    """Zero-copy symmetric-pad BF16 Winograd F(4,3)/F(2,3) matches F.conv3d with bias and residual."""
    torch.manual_seed(19)
    b, c, d, h, w = shape
    x = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).to(
            memory_format=torch.channels_last_3d
        )
        * 0.25
    )
    conv = nn.Conv3d(c, c, kernel_size=3, stride=1, padding=1).cuda().float()
    nn.init.normal_(conv.weight, std=0.02)
    nn.init.normal_(conv.bias, std=0.05)

    res = (
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).to(
            memory_format=torch.channels_last_3d
        )
        * 0.25
        if with_residual
        else None
    )

    out = winograd_conv3d_sympad(x, conv, residual=res)
    assert out is not None
    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.shape == x.shape and out.dtype == torch.bfloat16

    ref = F.conv3d(x.float(), conv.weight, conv.bias, stride=1, padding=1)
    if res is not None:
        ref = ref + res.float()
    rms = (out.float() - ref).pow(2).mean().sqrt().item()
    assert rms < 1e-2
    assert (out.float() - ref).abs().max().item() < 0.15


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_winograd_conv3d_sympad_high_magnitude_no_overflow():
    """BF16 Winograd domain does not overflow on >10k activation spikes where FP16 overflows."""
    torch.manual_seed(23)
    x = (
        torch.randn(1, 128, 4, 128, 128, device="cuda", dtype=torch.bfloat16).to(
            memory_format=torch.channels_last_3d
        )
        * 5000.0
    )
    conv = nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1).cuda().float()
    nn.init.normal_(conv.weight, std=0.02)
    nn.init.zeros_(conv.bias)

    out = winograd_conv3d_sympad(x, conv)
    assert out is not None
    assert torch.isfinite(out).all()
    ref = F.conv3d(x.float(), conv.weight, conv.bias, stride=1, padding=1)
    rel_rms = (out.float() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()
    assert rel_rms.item() < 4e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "c_in,c_out,add_temp",
    [
        (256, 256, True),  # repeats=8
        (256, 128, True),  # repeats=4
        (256, 128, False),  # repeats=2
        (128, 128, False),  # repeats=4
    ],
)
@torch.inference_mode()
def test_upsample_dcae_ndhwc_parity(c_in, c_out, add_temp):
    """Fused Triton NDHWC UpsampleDCAE matches UpsampleDCAE.forward bit-closely."""
    torch.manual_seed(31)
    up = (
        UpsampleDCAE(c_in, c_out, add_temporal_upsample=add_temp)
        .cuda()
        .bfloat16()
        .eval()
    )
    x = torch.randn(1, c_in, 2, 16, 20, device="cuda", dtype=torch.bfloat16)
    ref = up(x)

    x_cl = x.to(memory_format=torch.channels_last_3d)
    w_cl = up.conv.weight.to(memory_format=torch.channels_last_3d)
    h_cl = F.conv3d(x_cl, w_cl, up.conv.bias, stride=1, padding=1)
    out = upsample_dcae_ndhwc(up, x_cl, h_cl)

    assert out.is_contiguous(memory_format=torch.channels_last_3d)
    assert out.shape == ref.shape
    assert (out.float() - ref.float()).abs().max().item() < 2e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_autoencoder_kl_conv3d_quality_gate_and_decode_parity():
    """quality='exact' is bitwise identical to reference; quality='lossless' matches with high PSNR."""
    torch.manual_seed(55)
    vae = (
        AutoencoderKLConv3D(
            in_channels=3,
            out_channels=3,
            latent_channels=16,
            block_out_channels=(128, 128, 256),
            layers_per_block=1,
            ffactor_spatial=4,
            ffactor_temporal=4,
            sample_size=128,
            sample_tsize=16,
            downsample_match_channel=True,
            upsample_match_channel=True,
            only_decoder=True,
        )
        .cuda()
        .eval()
    )
    z = torch.randn(1, 16, 1, 32, 32, device="cuda", dtype=torch.float32) * 0.5

    ref = vae.decode(z, return_dict=False)[0]
    with use_vae_decode_quality(vae, "exact"):
        out_exact = vae.decode(z, return_dict=False)[0]
    assert torch.equal(out_exact, ref)

    with use_vae_decode_quality(vae, "lossless"):
        out_fast = vae.decode(z, return_dict=False)[0]
    assert out_fast.shape == ref.shape and out_fast.dtype == ref.dtype
    assert torch.isfinite(out_fast).all()

    img_ref = (ref.clamp(-1, 1) + 1.0) * 127.5
    img_fast = (out_fast.clamp(-1, 1) + 1.0) * 127.5
    mse = (img_fast - img_ref).pow(2).mean().item()
    psnr = 10.0 * math.log10((255.0**2) / max(mse, 1e-12))
    assert psnr >= 50.0

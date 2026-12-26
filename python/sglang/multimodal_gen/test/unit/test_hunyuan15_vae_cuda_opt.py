# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the HunyuanVideo-1.5 VAE NDHWC fused CUDA decoder fast path."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.models.vaes.hunyuanvae import (
    HunyuanVideo15VAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuan15_vae_cuda_opt import (
    _launch_conv_out_factored,
    _launch_dcae_unpack_add,
    _launch_norm_silu_pad,
    maybe_optimize_hunyuan15_vae,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuanvae import (
    AutoencoderKLHunyuanVideo15,
    HunyuanVideo15Upsample,
    HunyuanVideoCausalConv3d,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import WanRMS_norm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for HunyuanVideo-1.5 VAE fast path",
)


def _make_tiny_hy15_vae(
    dtype: torch.dtype = torch.float16,
    block_out_channels: tuple[int, ...] = (16, 32, 64, 128, 128),
    latent_channels: int = 8,
    layers_per_block: int = 1,
) -> AutoencoderKLHunyuanVideo15:
    cfg = HunyuanVideo15VAEConfig()
    cfg.arch_config.in_channels = 3
    cfg.arch_config.out_channels = 3
    cfg.arch_config.latent_channels = latent_channels
    cfg.arch_config.block_out_channels = block_out_channels
    cfg.arch_config.layers_per_block = layers_per_block
    cfg.load_encoder = False
    torch.manual_seed(0)
    vae = AutoencoderKLHunyuanVideo15(cfg).to(device="cuda", dtype=dtype).eval()
    return vae


def _psnr(a: torch.Tensor, b: torch.Tensor, peak: float = 2.0) -> float:
    mse = (a.float() - b.float()).pow(2).mean().item()
    return 999.0 if mse == 0.0 else 10.0 * math.log10((peak * peak) / mse)


def test_maybe_optimize_ignores_non_hy15_vae():
    dummy = nn.Sequential(nn.Conv3d(3, 3, 3)).cuda()
    assert maybe_optimize_hunyuan15_vae(dummy) is dummy
    assert not hasattr(dummy, "_sgl_vae_fast_path_gate")


@pytest.mark.parametrize("temporal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B,T,H,W", [(1, 1, 3, 5), (1, 5, 4, 6), (2, 4, 3, 4)])
def test_dcae_unpack_add_kernel_exact(temporal, dtype, B, T, H, W):
    torch.manual_seed(11)
    c_in, c_out = (64, 32) if temporal else (32, 16)
    up = (
        HunyuanVideo15Upsample(c_in, c_out, temporal=temporal)
        .to("cuda", dtype=dtype)
        .eval()
    )
    x = torch.randn(B, c_in, T, H, W, device="cuda", dtype=dtype) * 0.3

    with torch.inference_mode():
        ref = up(x)
        x_cl = x.to(memory_format=torch.channels_last_3d)
        w_cl = up.conv.conv.weight.to(memory_format=torch.channels_last_3d)
        pad_in = _launch_norm_silu_pad(x_cl, None, None, None, None, [None])
        h_nobias = torch.nn.functional.conv3d(pad_in, w_cl, None)
        out = _launch_dcae_unpack_add(
            h_nobias,
            up.conv.conv.bias,
            x_cl,
            temporal=temporal,
            repeats=up.repeats,
        ).contiguous()

    assert out.shape == ref.shape
    tol = 2e-3 if dtype == torch.float16 else 2e-2
    assert (out.float() - ref.float()).abs().max().item() < tol


@pytest.mark.parametrize("has_res", [False, True])
@pytest.mark.parametrize("has_norm_bias", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_norm_silu_causal_pad_kernel_fp64_oracle(has_res, has_norm_bias, dtype):
    torch.manual_seed(7)
    B, C, T, H, W = 2, 64, 4, 5, 7
    norm = WanRMS_norm(C, channel_first=True, images=False, bias=has_norm_bias).to(
        "cuda", dtype=dtype
    )
    with torch.no_grad():
        norm.gamma.uniform_(0.5, 1.5)
        if has_norm_bias:
            norm.bias.uniform_(-0.2, 0.2)

    x = torch.randn(B, C, T, H, W, device="cuda", dtype=dtype) * 0.5
    h = (
        torch.randn(B, C, T, H, W, device="cuda", dtype=dtype) * 0.5
        if has_res
        else None
    )
    cb = torch.randn(C, device="cuda", dtype=dtype) * 0.2

    with torch.inference_mode():
        # FP64 oracle
        x64 = x.double()
        if has_res:
            h64 = h.double() + cb.double().view(1, C, 1, 1, 1)
            v64 = (x64 + h64).to(dtype).double()
        else:
            v64 = x64 + cb.double().view(1, C, 1, 1, 1)
        g64 = norm.gamma.double().view(1, C, 1, 1, 1)
        n64 = torch.nn.functional.normalize(v64, dim=1, eps=1e-12) * math.sqrt(C) * g64
        if has_norm_bias:
            n64 = n64 + norm.bias.double().view(1, C, 1, 1, 1)
        s64 = n64 * torch.sigmoid(n64)
        oracle = torch.nn.functional.pad(s64, (1, 1, 1, 1, 2, 0), mode="replicate")

        # Fast Triton kernel
        x_cl = x.to(memory_format=torch.channels_last_3d)
        h_cl = h.to(memory_format=torch.channels_last_3d) if has_res else None
        res_out = (
            torch.empty_like(x_cl, memory_format=torch.channels_last_3d)
            if has_res
            else None
        )
        pad_fast = _launch_norm_silu_pad(
            x_cl, h_cl, cb, res_out, norm, [None]
        ).contiguous()

    tol = 2e-3 if dtype == torch.float16 else 2e-2
    assert (pad_fast.double() - oracle).abs().max().item() < tol
    if has_res:
        ref_res = (x.float() + h.float() + cb.float().view(1, C, 1, 1, 1)).to(dtype)
        assert torch.equal(res_out.contiguous(), ref_res)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("B,T,H,W", [(1, 1, 5, 7), (2, 35, 8, 9)])
def test_conv_out_factored_matches_causal_conv3d(dtype, B, T, H, W):
    torch.manual_seed(19)
    conv_mod = (
        HunyuanVideoCausalConv3d(32, 3, kernel_size=3).to("cuda", dtype=dtype).eval()
    )
    x = torch.randn(B, 32, T, H, W, device="cuda", dtype=dtype) * 0.25

    with torch.inference_mode():
        ref = conv_mod(x)
        x_cl = x.to(memory_format=torch.channels_last_3d)
        fast = _launch_conv_out_factored(x_cl, conv_mod.conv, chunk_t=16)

    assert fast.is_contiguous()
    assert fast.shape == ref.shape
    tol = 3e-3 if dtype == torch.float16 else 3e-2
    assert (fast.float() - ref.float()).abs().max().item() < tol


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 8, 1, 3, 5), (1, 8, 5, 6, 4), (2, 8, 4, 4, 4)])
def test_full_decoder_exact_bit_identical_and_lossless_high_psnr(dtype, shape):
    vae = _make_tiny_hy15_vae(dtype=dtype)
    z = torch.randn(shape, device="cuda", dtype=dtype) * 0.3

    with torch.inference_mode():
        ref_orig = vae.decoder(z).clone()

    maybe_optimize_hunyuan15_vae(vae)

    with torch.inference_mode():
        with use_vae_decode_quality(vae, "exact"):
            out_exact_before = vae.decoder(z).clone()
        with use_vae_decode_quality(vae, "lossless"):
            out_lossless = vae.decoder(z).clone()
        with use_vae_decode_quality(vae, "exact"):
            out_exact_after = vae.decoder(z).clone()

    # quality="exact" must remain 100% bit-exact before and after lossless runs
    assert torch.equal(out_exact_before, ref_orig)
    assert torch.equal(out_exact_after, ref_orig)
    assert out_lossless.is_contiguous()
    assert out_lossless.shape == ref_orig.shape
    min_psnr = 65.0 if dtype == torch.float16 else 48.0
    assert _psnr(out_lossless, ref_orig) >= min_psnr


def test_full_decoder_handles_non_3_out_channels_and_grad_fallback():
    vae = _make_tiny_hy15_vae(dtype=torch.float16)
    # Replace conv_out with 4-channel causal conv to exercise fallback branch
    vae.decoder.conv_out = HunyuanVideoCausalConv3d(16, 4, kernel_size=3).to(
        "cuda", dtype=torch.float16
    )
    z = torch.randn(1, 8, 3, 4, 4, device="cuda", dtype=torch.float16) * 0.3
    with torch.inference_mode():
        ref = vae.decoder(z).clone()
    maybe_optimize_hunyuan15_vae(vae)

    with torch.inference_mode(), use_vae_decode_quality(vae, "lossless"):
        out = vae.decoder(z)
    assert out.shape == ref.shape
    assert _psnr(out, ref) >= 65.0

    # With grad enabled, must cleanly fall back to original path without error
    z_grad = z.clone().requires_grad_(True)
    with use_vae_decode_quality(vae, "lossless"):
        out_grad = vae.decoder(z_grad)
    assert out_grad.requires_grad


def test_full_decoder_with_conv_shortcut_and_tiled_decode():
    cfg = HunyuanVideo15VAEConfig()
    cfg.arch_config.in_channels = 3
    cfg.arch_config.out_channels = 3
    cfg.arch_config.latent_channels = 8
    cfg.arch_config.block_out_channels = (16, 32, 64, 128, 128)
    cfg.arch_config.layers_per_block = 1
    cfg.arch_config.upsample_match_channel = False
    cfg.load_encoder = False
    torch.manual_seed(3)
    vae = AutoencoderKLHunyuanVideo15(cfg).to(device="cuda", dtype=torch.float16).eval()
    z = torch.randn(1, 8, 3, 4, 4, device="cuda", dtype=torch.float16) * 0.2
    with torch.inference_mode():
        ref = vae.decoder(z).clone()
    maybe_optimize_hunyuan15_vae(vae)
    with torch.inference_mode():
        with use_vae_decode_quality(vae, "exact"):
            out_ex = vae.decoder(z).clone()
        with use_vae_decode_quality(vae, "lossless"):
            out_lo = vae.decoder(z).clone()
    assert torch.equal(out_ex, ref)
    assert _psnr(out_lo, ref) >= 65.0


@pytest.mark.parametrize("z_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_full_decoder_under_cuda_autocast_fp16(z_dtype):
    vae = _make_tiny_hy15_vae(dtype=torch.float16)
    z = torch.randn(1, 8, 3, 4, 4, device="cuda", dtype=z_dtype) * 0.25
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        ref = vae.decoder(z).clone()
    maybe_optimize_hunyuan15_vae(vae)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        with use_vae_decode_quality(vae, "exact"):
            out_ex = vae.decoder(z).clone()
        assert vae.decoder._sgl_hy15_is_cl3d is False
        with use_vae_decode_quality(vae, "lossless"):
            out_lo = vae.decoder(z).clone()
        assert vae.decoder._sgl_hy15_is_cl3d is True
        with use_vae_decode_quality(vae, "exact"):
            out_ex2 = vae.decoder(z).clone()
        assert vae.decoder._sgl_hy15_is_cl3d is False
    assert torch.equal(out_ex, ref)
    assert torch.equal(out_ex2, ref)
    assert out_lo.dtype == ref.dtype
    assert _psnr(out_lo, ref) >= 65.0


def test_maybe_optimize_is_idempotent():
    vae = _make_tiny_hy15_vae(dtype=torch.float16)
    z = torch.randn(1, 8, 2, 4, 4, device="cuda", dtype=torch.float16) * 0.25
    with torch.inference_mode():
        ref = vae.decoder(z).clone()
    maybe_optimize_hunyuan15_vae(vae)
    maybe_optimize_hunyuan15_vae(vae)
    with torch.inference_mode():
        with use_vae_decode_quality(vae, "exact"):
            out_ex = vae.decoder(z).clone()
        with use_vae_decode_quality(vae, "lossless"):
            out_lo = vae.decoder(z).clone()
    assert torch.equal(out_ex, ref)
    assert _psnr(out_lo, ref) >= 65.0

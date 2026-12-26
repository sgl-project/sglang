# SPDX-License-Identifier: Apache-2.0
"""Unit tests for HunyuanVideo VAE NDHWC Triton kernels and quality-gated decoder."""

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.configs.models.vaes.hunyuanvae import (
    HunyuanVAEArchConfig,
    HunyuanVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuan_vae_cuda_opt import (
    maybe_optimize_hunyuan_vae,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuanvae import (
    AutoencoderKLHunyuanVideo,
    HunyuanVideoUpsampleCausal3D,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for Triton NDHWC VAE kernels"
)


def _psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = (a.float() - b.float()).pow(2).mean().item()
    return float("inf") if mse == 0.0 else 10.0 * math.log10(4.0 / mse)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("channels", [16, 96, 128])
def test_causal_replicate_pad3d_ndhwc_bitexact(dtype, channels):
    from sglang.kernels.ops.diffusion.layout.hunyuan_vae_ndhwc_triton import (
        causal_replicate_pad3d_ndhwc,
    )

    torch.manual_seed(0)
    x = torch.randn(2, channels, 4, 7, 9, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    expected = F.pad(x, (1, 1, 1, 1, 2, 0), mode="replicate").contiguous(
        memory_format=torch.channels_last_3d
    )
    actual = causal_replicate_pad3d_ndhwc(x)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("factor", [(1, 2, 2), (2, 2, 2)])
@pytest.mark.parametrize("num_frames", [1, 2, 5])
def test_causal_nearest_upsample3d_pad_ndhwc_bitexact(dtype, factor, num_frames):
    from sglang.kernels.ops.diffusion.layout.hunyuan_vae_ndhwc_triton import (
        causal_nearest_upsample3d_pad_ndhwc,
    )

    torch.manual_seed(1)
    x = torch.randn(2, 96, num_frames, 5, 7, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    up = HunyuanVideoUpsampleCausal3D(96, upsample_factor=factor).cuda().to(dtype)
    # Reference: exact split + interpolate + cat + replicate pad (before conv)
    first, rest = x.split((1, num_frames - 1), dim=2)
    first = F.interpolate(
        first.squeeze(2), scale_factor=factor[1:], mode="nearest"
    ).unsqueeze(2)
    if num_frames > 1:
        rest = F.interpolate(rest.contiguous(), scale_factor=factor, mode="nearest")
        ref = torch.cat((first, rest), dim=2)
    else:
        ref = first
    ref = F.pad(ref, (1, 1, 1, 1, 2, 0), mode="replicate").contiguous(
        memory_format=torch.channels_last_3d
    )
    actual = causal_nearest_upsample3d_pad_ndhwc(x, up.upsample_factor)
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    assert torch.equal(actual, ref)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("channels", [64, 96, 128])
@pytest.mark.parametrize("with_conv_bias", [False, True])
@pytest.mark.parametrize("with_precomputed", [False, True])
def test_group_norm_silu_causal_replicate_pad3d_ndhwc(
    dtype, channels, with_conv_bias, with_precomputed
):
    from sglang.kernels.ops.diffusion.layout.hunyuan_vae_ndhwc_triton import (
        conv_bias_epilogue_gn_stats_5d,
        group_norm_silu_causal_replicate_pad3d_ndhwc,
    )

    if with_conv_bias and with_precomputed:
        pytest.skip("precomputed stats already include boundary conv_bias")

    torch.manual_seed(2)
    gn = nn.GroupNorm(32, channels, eps=1e-6, affine=True).cuda().to(dtype)
    nn.init.normal_(gn.weight, mean=1.0, std=0.2)
    nn.init.normal_(gn.bias, mean=0.0, std=0.2)

    x = torch.randn(2, channels, 3, 8, 10, device="cuda", dtype=dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    cb = torch.randn(channels, device="cuda", dtype=dtype) * 0.2
    res = torch.randn_like(x)
    rb = torch.randn(channels, device="cuda", dtype=dtype) * 0.2

    with torch.inference_mode():
        if with_precomputed:
            x_in, stats = conv_bias_epilogue_gn_stats_5d(
                x.clone(), cb, res, res_bias=rb, inplace=True
            )
            ref_in = (x + cb.view(1, -1, 1, 1, 1)) + (res + rb.view(1, -1, 1, 1, 1))
            assert torch.equal(x_in, ref_in)
            actual = group_norm_silu_causal_replicate_pad3d_ndhwc(
                x_in, gn.weight, gn.bias, gn.num_groups, gn.eps, precomputed_stats=stats
            )
        elif with_conv_bias:
            ref_in = x + cb.view(1, -1, 1, 1, 1)
            actual = group_norm_silu_causal_replicate_pad3d_ndhwc(
                x, gn.weight, gn.bias, gn.num_groups, gn.eps, conv_bias=cb
            )
        else:
            ref_in = x
            actual = group_norm_silu_causal_replicate_pad3d_ndhwc(
                x, gn.weight, gn.bias, gn.num_groups, gn.eps
            )

        ref = F.pad(
            F.silu(
                F.group_norm(
                    ref_in.float(),
                    gn.num_groups,
                    gn.weight.float(),
                    gn.bias.float(),
                    gn.eps,
                )
            ).to(dtype),
            (1, 1, 1, 1, 2, 0),
            mode="replicate",
        )
    assert actual.is_contiguous(memory_format=torch.channels_last_3d)
    tol = {torch.float32: 1e-5, torch.float16: 3e-3, torch.bfloat16: 2e-2}[dtype]
    torch.testing.assert_close(actual, ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_autocast", [False, True])
def test_hunyuan_vae_cuda_opt_quality_gating_and_accuracy(dtype, use_autocast):
    torch.manual_seed(7)
    config = HunyuanVAEConfig(
        arch_config=HunyuanVAEArchConfig(
            latent_channels=4,
            block_out_channels=(32, 64, 64, 64),
            down_block_types=("HunyuanVideoDownBlock3D",) * 4,
            up_block_types=("HunyuanVideoUpBlock3D",) * 4,
            layers_per_block=1,
            norm_num_groups=32,
            temporal_compression_ratio=4,
            mid_block_add_attention=True,
        ),
        load_encoder=False,
    )
    vae_ref = AutoencoderKLHunyuanVideo(config).cuda().to(dtype).eval()
    vae_opt = AutoencoderKLHunyuanVideo(config).cuda().to(dtype).eval()
    vae_opt.load_state_dict(vae_ref.state_dict(), strict=True)
    vae_opt = maybe_optimize_hunyuan_vae(vae_opt)

    z = torch.randn(
        1, 4, 3, 6, 8, device="cuda", dtype=torch.float32 if use_autocast else dtype
    )

    with (
        torch.inference_mode(),
        torch.amp.autocast("cuda", dtype=dtype, enabled=use_autocast),
    ):
        with use_vae_decode_quality(vae_ref, "exact"):
            ref_exact = vae_ref._decode(z)

        # Run lossless fast path first to ensure subsequent exact call restores layout bit-identically.
        with use_vae_decode_quality(vae_opt, "lossless"):
            opt_lossless = vae_opt._decode(z)
            assert vae_opt.decoder._sgl_channels_last_3d is True

        with use_vae_decode_quality(vae_opt, "exact"):
            opt_exact = vae_opt._decode(z)
            assert vae_opt.decoder._sgl_channels_last_3d is False

    assert torch.equal(opt_exact, ref_exact)
    min_psnr = 60.0 if dtype == torch.float16 else 44.0
    assert _psnr(opt_lossless, ref_exact) >= min_psnr


def test_hunyuan_vae_cuda_opt_wide_head_bmm_attention():
    """Exercise the SM90+ single-head wide-dim (dim_head > 256) BMM attention path."""
    torch.manual_seed(11)
    config = HunyuanVAEConfig(
        arch_config=HunyuanVAEArchConfig(
            latent_channels=4,
            block_out_channels=(32, 64, 128, 320),
            down_block_types=("HunyuanVideoDownBlock3D",) * 4,
            up_block_types=("HunyuanVideoUpBlock3D",) * 4,
            layers_per_block=1,
            norm_num_groups=32,
            temporal_compression_ratio=4,
            mid_block_add_attention=True,
        ),
        load_encoder=False,
    )
    vae_ref = AutoencoderKLHunyuanVideo(config).cuda().half().eval()
    vae_opt = AutoencoderKLHunyuanVideo(config).cuda().half().eval()
    vae_opt.load_state_dict(vae_ref.state_dict(), strict=True)
    vae_opt = maybe_optimize_hunyuan_vae(vae_opt)

    z = torch.randn(1, 4, 3, 4, 4, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        with use_vae_decode_quality(vae_ref, "exact"):
            ref_exact = vae_ref._decode(z)
        with use_vae_decode_quality(vae_opt, "lossless"):
            opt_lossless = vae_opt._decode(z)
        with use_vae_decode_quality(vae_opt, "exact"):
            opt_exact = vae_opt._decode(z)

    assert torch.equal(opt_exact, ref_exact)
    assert _psnr(opt_lossless, ref_exact) >= 60.0


def test_hunyuan_vae_cuda_opt_preserves_autograd_fallback():
    torch.manual_seed(9)
    config = HunyuanVAEConfig(
        arch_config=HunyuanVAEArchConfig(
            latent_channels=4,
            block_out_channels=(32, 32, 32, 32),
            down_block_types=("HunyuanVideoDownBlock3D",) * 4,
            up_block_types=("HunyuanVideoUpBlock3D",) * 4,
            layers_per_block=1,
            norm_num_groups=32,
            temporal_compression_ratio=4,
            mid_block_add_attention=False,
        ),
        load_encoder=False,
    )
    vae = AutoencoderKLHunyuanVideo(config).cuda().eval()
    vae = maybe_optimize_hunyuan_vae(vae)
    z = torch.randn(1, 4, 2, 4, 4, device="cuda", requires_grad=True)
    with use_vae_fast_path(vae, True):
        out = vae._decode(z)
    out.sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_hunyuan_vae_cuda_opt_falls_back_on_layerwise_offload_hooks():
    torch.manual_seed(11)
    config = HunyuanVAEConfig(
        arch_config=HunyuanVAEArchConfig(
            latent_channels=4,
            block_out_channels=(32, 32, 32, 32),
            down_block_types=("HunyuanVideoDownBlock3D",) * 4,
            up_block_types=("HunyuanVideoUpBlock3D",) * 4,
            layers_per_block=1,
            norm_num_groups=32,
            temporal_compression_ratio=4,
            mid_block_add_attention=False,
        ),
        load_encoder=False,
    )
    vae = AutoencoderKLHunyuanVideo(config).cuda().to(torch.float16).eval()
    vae = maybe_optimize_hunyuan_vae(vae)
    z = torch.randn(1, 4, 2, 4, 4, device="cuda", dtype=torch.float16)

    up0 = vae.decoder.up_blocks[0]
    target_conv = up0.resnets[0].conv1.conv
    saved_weight = target_conv.weight.data.clone()
    hook_called = False

    def _pre_hook(_mod, _inp):
        nonlocal hook_called
        hook_called = True
        target_conv.weight.data = saved_weight

    def _post_hook(_mod, _inp, _out):
        target_conv.weight.data = torch.empty(
            0, device=saved_weight.device, dtype=saved_weight.dtype
        )

    h1 = up0.register_forward_pre_hook(_pre_hook)
    h2 = up0.register_forward_hook(_post_hook)
    try:
        # Simulate layerwise offload replacing up_block conv weight with a 1D empty placeholder.
        target_conv.weight.data = torch.empty(
            0, device=saved_weight.device, dtype=saved_weight.dtype
        )
        with torch.inference_mode(), use_vae_fast_path(vae, True):
            out = vae._decode(z)
        assert hook_called
        assert out.shape == (1, 3, 5, 32, 32)
        assert torch.isfinite(out).all()
    finally:
        h1.remove()
        h2.remove()
        target_conv.weight.data = saved_weight

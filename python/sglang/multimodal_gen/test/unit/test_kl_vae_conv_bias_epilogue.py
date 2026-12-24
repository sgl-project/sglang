# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
from contextlib import contextmanager

import pytest
import torch
import torch.nn as nn

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.runtime.models.vaes import flux2_vae_cuda_opt as vae_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    use_vae_decode_quality,
)

requires_sm100_cuda = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_arch().is_sm_at_least(10),
    reason="Requires NVIDIA SM100+ CUDA GPU",
)


@contextmanager
def _count_conv_bias_epilogue():
    calls = {"total": 0, "inplace": 0, "with_residual": 0}
    orig = vae_opt.conv_bias_epilogue

    def wrapped(x, bias, residual=None, *, inplace=False):
        calls["total"] += 1
        if inplace:
            calls["inplace"] += 1
        if residual is not None:
            calls["with_residual"] += 1
        return orig(x, bias, residual, inplace=inplace)

    vae_opt.conv_bias_epilogue = wrapped
    try:
        yield calls
    finally:
        vae_opt.conv_bias_epilogue = orig


def _build_mini_kl_vae(device: torch.device) -> nn.Module:
    from diffusers.models.autoencoders.vae import Decoder

    class _MiniKL(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.decoder = Decoder(
                in_channels=16,
                out_channels=3,
                up_block_types=("UpDecoderBlock2D", "UpDecoderBlock2D"),
                block_out_channels=(64, 128),
                layers_per_block=2,
                norm_num_groups=32,
                act_fn="silu",
            )

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

    torch.manual_seed(123)
    with torch.device(device):
        torch.set_default_dtype(torch.bfloat16)
        vae = _MiniKL().eval()
        torch.set_default_dtype(torch.float32)
    for p in vae.parameters():
        p.data.normal_(0.0, 0.05)
    return vae


@requires_sm100_cuda
@torch.no_grad()
def test_kl_vae_vectorize_conv_bias_bit_exact_and_activates() -> None:
    device = torch.device("cuda")
    vae_base = _build_mini_kl_vae(device)
    vae_opt_m = copy.deepcopy(vae_base)
    vae_orig = copy.deepcopy(vae_base)

    vae_opt._install_decoder_fast_paths(
        vae_base, "MiniKL-base", vectorize_conv_bias=False
    )
    vae_opt._install_decoder_fast_paths(
        vae_opt_m, "MiniKL-opt", vectorize_conv_bias=True
    )

    z = torch.randn(1, 16, 16, 16, device=device, dtype=torch.bfloat16)

    with use_vae_decode_quality(vae_base, "lossless"):
        y_base = vae_base.decode(z)

    with (
        _count_conv_bias_epilogue() as calls,
        use_vae_decode_quality(vae_opt_m, "lossless"),
    ):
        y_opt = vae_opt_m.decode(z)

    # Every ResnetBlock2D conv1/conv2/shortcut + FusedUpsample2xConv2d activates
    # with in-place epilogue, and output is bit-for-bit identical.
    assert calls["total"] > 0
    assert calls["inplace"] == calls["total"]
    assert calls["with_residual"] > 0
    assert torch.equal(y_opt.view(torch.int16), y_base.view(torch.int16))

    # quality="exact" must bypass all fast paths and match unmodified Decoder bit-for-bit.
    with (
        _count_conv_bias_epilogue() as exact_calls,
        use_vae_decode_quality(vae_opt_m, "exact"),
    ):
        y_exact = vae_opt_m.decode(z)
    y_orig = vae_orig.decode(z)
    assert exact_calls["total"] == 0
    assert torch.equal(y_exact.view(torch.int16), y_orig.view(torch.int16))


@requires_sm100_cuda
@torch.no_grad()
def test_kl_vae_vectorize_conv_bias_fallbacks() -> None:
    device = torch.device("cuda")
    vae_fp16 = _build_mini_kl_vae(device).to(torch.float16)
    vae_opt._install_decoder_fast_paths(
        vae_fp16, "MiniKL-fp16", vectorize_conv_bias=True
    )
    z_fp16 = torch.randn(1, 16, 16, 16, device=device, dtype=torch.float16)
    with (
        _count_conv_bias_epilogue() as calls,
        use_vae_decode_quality(vae_fp16, "lossless"),
    ):
        y = vae_fp16.decode(z_fp16)
    assert calls["total"] == 0
    assert y.dtype == torch.float16 and torch.isfinite(y).all()

    # Non-unit output_scale_factor on a ResnetBlock2D falls back safely.
    vae_scaled = _build_mini_kl_vae(device)
    vae_ref = copy.deepcopy(vae_scaled)
    for m in (vae_scaled, vae_ref):
        m.decoder.mid_block.resnets[0].output_scale_factor = 2.0
    vae_opt._install_decoder_fast_paths(
        vae_scaled, "MiniKL-scaled", vectorize_conv_bias=True
    )
    vae_opt._install_decoder_fast_paths(
        vae_ref, "MiniKL-scaled-ref", vectorize_conv_bias=False
    )
    z_bf16 = torch.randn(1, 16, 16, 16, device=device, dtype=torch.bfloat16)
    with (
        use_vae_decode_quality(vae_scaled, "lossless"),
        use_vae_decode_quality(vae_ref, "lossless"),
    ):
        assert torch.equal(
            vae_scaled.decode(z_bf16).view(torch.int16),
            vae_ref.decode(z_bf16).view(torch.int16),
        )


@requires_sm100_cuda
def test_maybe_optimize_autoencoder_kl_and_flux2_enable_on_sm100_plus() -> None:
    from sglang.multimodal_gen.configs.models.vaes.flux import FluxVAEConfig
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder import AutoencoderKL
    from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_flux2 import (
        AutoencoderKLFlux2,
    )

    device = torch.device("cuda")
    # Minimal 1-block configs to verify entry-point wiring on real VAE classes.
    kl_cfg = FluxVAEConfig()
    kl_cfg.update_model_arch(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": [64, 128],
            "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D"],
            "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D"],
            "layers_per_block": 1,
            "norm_num_groups": 32,
            "act_fn": "silu",
            "sample_size": 128,
            "mid_block_add_attention": True,
            "use_quant_conv": True,
            "use_post_quant_conv": True,
            "patch_size": [2, 2],
            "batch_norm_eps": 1e-4,
            "batch_norm_momentum": 0.1,
        }
    )
    with torch.device(device):
        torch.set_default_dtype(torch.bfloat16)
        vae_kl = AutoencoderKL(config=kl_cfg).eval()
        vae_f2 = AutoencoderKLFlux2(config=kl_cfg).eval()
        torch.set_default_dtype(torch.float32)

    vae_opt.maybe_optimize_autoencoder_kl(vae_kl)
    vae_opt.maybe_optimize_flux2_vae(vae_f2)

    for vae in (vae_kl, vae_f2):
        ups = [
            m
            for m in vae.decoder.modules()
            if isinstance(m, vae_opt.FusedUpsample2xConv2d)
        ]
        assert ups and all(u._vectorize_conv_bias for u in ups)
        resnets = [
            m
            for m in vae.decoder.modules()
            if "forward" in vars(m) and getattr(m, "_sgl_gate", None) is not None
        ]
        assert len(resnets) > 0

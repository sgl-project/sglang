# SPDX-License-Identifier: Apache-2.0
"""AutoencoderKLWan.decode hands out every frame once, in order, once it is final."""

import pytest
import torch

from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    WanVAEArchConfig,
    WanVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan

Z_DIM = 4


def _vae(*, wan22: bool) -> AutoencoderKLWan:
    """A tiny Wan 2.1 VAE, or with ``wan22`` the 2.2 residual blocks and 2x2 patches."""
    channels = 12 if wan22 else 3
    config = WanVAEConfig(
        arch_config=WanVAEArchConfig(
            base_dim=8,
            z_dim=Z_DIM,
            dim_mult=(1, 2, 2, 2),
            num_res_blocks=1,
            latents_mean=(0.0,) * Z_DIM,
            latents_std=(1.0,) * Z_DIM,
            is_residual=wan22,
            in_channels=channels,
            out_channels=channels,
            patch_size=2 if wan22 else None,
        ),
        load_encoder=False,
    )
    torch.manual_seed(0)
    return AutoencoderKLWan(config).eval()


@pytest.mark.parametrize("wan22", [False, True])
def test_causal_decode_hands_out_each_latent_frames_pixels(wan22):
    vae = _vae(wan22=wan22)
    latents = torch.randn(1, Z_DIM, 4, 2, 3)
    parts = []
    with torch.no_grad():
        video = vae.decode(latents, on_frames=parts.append)
        reference = vae.decode(latents)

    assert torch.equal(video, reference)
    assert [part.shape[2] for part in parts] == [1, 4, 4, 4]
    assert torch.equal(torch.cat(parts, dim=2), video)


def test_whole_clip_decode_hands_over_everything_at_the_end():
    vae = _vae(wan22=False)
    vae.use_feature_cache = False
    parts = []
    with torch.no_grad():
        video = vae.decode(torch.randn(1, Z_DIM, 3, 2, 3), on_frames=parts.append)

    assert len(parts) == 1
    assert parts[0] is video


@pytest.mark.parametrize("wan22", [False, True])
def test_causal_spatial_tiled_decode_honors_use_tiling_and_streams_on_frames(wan22):
    vae = _vae(wan22=wan22)
    scale = vae.spatial_compression_ratio
    # Enable spatial tiling smaller than the 4x4 latent grid so tiling executes.
    vae.enable_tiling(
        tile_sample_min_height=2 * scale,
        tile_sample_min_width=2 * scale,
        tile_sample_stride_height=1 * scale,
        tile_sample_stride_width=1 * scale,
    )
    latents = torch.randn(1, Z_DIM, 3, 4, 4)
    parts = []
    with torch.no_grad():
        video = vae.decode(latents, on_frames=parts.append)
        reference = vae.decode(latents)

    assert video.shape == (1, 3, 9, 4 * scale, 4 * scale)
    assert torch.equal(video, reference)
    assert [part.shape[2] for part in parts] == [1, 4, 4]
    assert torch.equal(torch.cat(parts, dim=2), video)


def test_temporal_tiled_decode_emits_each_chunk_to_on_frames():
    vae = _vae(wan22=False)
    vae.use_feature_cache = False
    vae.enable_tiling(
        tile_sample_min_height=64,
        tile_sample_min_width=64,
        tile_sample_stride_height=64,
        tile_sample_stride_width=64,
        tile_sample_min_num_frames=8,
        tile_sample_stride_num_frames=4,
        blend_num_frames=4,
        use_temporal_tiling=True,
    )
    latents = torch.randn(1, Z_DIM, 5, 2, 2)
    parts = []
    with torch.no_grad():
        video = vae.decode(latents, on_frames=parts.append)
        reference = vae.decode(latents)

    assert len(parts) > 1
    assert torch.equal(video, reference)
    assert torch.equal(torch.cat(parts, dim=2), video)


@pytest.mark.parametrize("wan22,frames", [(False, 1), (False, 5), (True, 5)])
def test_causal_decode_streaming_without_return_matches_reference(wan22, frames):
    vae = _vae(wan22=wan22)
    latents = torch.randn(1, Z_DIM, frames, 2, 3)
    streamed = []
    with torch.no_grad():
        reference = vae.decode(latents)
        empty = vae.decode(latents, on_frames=streamed.append, return_frames=False)

    assert empty.shape[2] == 0
    assert reference.shape[2] == 1 + 4 * (frames - 1)
    assert torch.equal(torch.cat(streamed, dim=2), reference)

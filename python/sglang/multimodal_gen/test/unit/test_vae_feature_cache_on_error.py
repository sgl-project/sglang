# SPDX-License-Identifier: Apache-2.0
"""A failed causal VAE encode or decode must not keep its frame caches.

The caches hold the last frames of every causal conv (8 GiB for a 720p Wan
decode); a request that ran out of memory mid-decode left them on the device
until the next successful decode, which then could not start.
"""

from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.configs.models.vaes.qwenimage import (
    QwenImageVAEArchConfig,
    QwenImageVAEConfig,
)
from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    WanVAEArchConfig,
    WanVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan

Z_DIM = 4


def _wan() -> AutoencoderKLWan:
    config = WanVAEConfig(
        arch_config=WanVAEArchConfig(
            base_dim=8,
            z_dim=Z_DIM,
            dim_mult=(1, 2, 2, 2),
            num_res_blocks=1,
            latents_mean=(0.0,) * Z_DIM,
            latents_std=(1.0,) * Z_DIM,
        ),
    )
    torch.manual_seed(0)
    return AutoencoderKLWan(config).eval()


def _qwen() -> AutoencoderKLQwenImage:
    arch_config = QwenImageVAEArchConfig(
        base_dim=8, z_dim=Z_DIM, dim_mult=(1, 2, 2, 2), num_res_blocks=1
    )
    # loaded from the checkpoint's config.json, not declared fields
    arch_config.latents_mean = (0.0,) * Z_DIM
    arch_config.latents_std = (1.0,) * Z_DIM
    config = QwenImageVAEConfig(arch_config=arch_config)
    torch.manual_seed(0)
    with mock.patch(
        f"{AutoencoderKLQwenImage.__module__}.get_local_torch_device",
        return_value=torch.device("cpu"),
    ):
        return AutoencoderKLQwenImage(config).eval()


def _fail_on_second_call(module: torch.nn.Module) -> None:
    """The first call runs and fills the caches; the second raises."""
    forward = module.forward
    calls = []

    def failing_forward(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise torch.OutOfMemoryError("simulated")
        return forward(*args, **kwargs)

    module.forward = failing_forward


def _assert_empty(cache) -> None:
    assert cache and all(entry is None for entry in cache)


def test_wan_decode_drops_its_cache_when_it_fails():
    vae = _wan()
    _fail_on_second_call(vae.decoder)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        vae.decode(torch.randn(1, Z_DIM, 3, 2, 3))
    _assert_empty(vae._feat_map)


def test_wan_causal_decode_ends_the_session_when_it_fails():
    vae = _wan()
    latents = torch.randn(1, Z_DIM, 3, 2, 3)
    with torch.no_grad():
        vae.causal_decode(latents[:, :, :1])
    _fail_on_second_call(vae.decoder)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        vae.causal_decode(latents[:, :, 1:])
    _assert_empty(vae._feat_map)
    assert not vae._causal_decode_initialized


@pytest.mark.parametrize("method", ["encode_video", "encode_causal_groups"])
def test_wan_encode_drops_its_cache_when_it_fails(method):
    vae = _wan()
    _fail_on_second_call(vae.encoder)
    video = torch.randn(1, 3, 5, 16, 16)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        if method == "encode_video":
            vae.encode_video(video)
        else:
            vae.encode_causal_groups([video[:, :, :1], video[:, :, 1:5]])
    _assert_empty(vae._enc_feat_map)


def test_qwen_image_decode_drops_its_cache_when_it_fails():
    vae = _qwen()
    _fail_on_second_call(vae.decoder)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        vae._decode(torch.randn(1, Z_DIM, 2, 2, 3))
    _assert_empty(vae._feat_map)


@torch.no_grad()
def test_qwen_tiled_image_matches_first_frame_of_cached_decode():
    vae = _qwen()
    vae.vae_config.post_init()
    vae.enable_tiling(
        tile_sample_min_height=24,
        tile_sample_min_width=24,
        tile_sample_stride_height=16,
        tile_sample_stride_width=16,
    )
    z = torch.randn(1, Z_DIM, 2, 4, 5)
    image = vae.tiled_decode(z[:, :, :1]).sample
    video = vae.tiled_decode(z).sample
    torch.testing.assert_close(image, video[:, :, :1], rtol=0, atol=0)


def test_qwen_image_encode_drops_its_cache_when_it_fails():
    vae = _qwen()
    _fail_on_second_call(vae.encoder)
    with torch.no_grad(), pytest.raises(torch.OutOfMemoryError):
        vae._encode(torch.randn(1, 3, 5, 16, 16))
    _assert_empty(vae._enc_feat_map)

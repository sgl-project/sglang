# SPDX-License-Identifier: Apache-2.0
"""The Qwen-Image VAE accepts checkpoints in the original Wan key layout.

Single-file VAEs (ComfyUI's, and fine-tunes such as Comfy Tatami's) name the
Qwen-Image VAE tensors the way the original Wan VAE does. The loader is not
strict, so an unmapped key leaves a module on its random init instead of failing.
"""

from unittest import mock

import torch

from sglang.multimodal_gen.configs.models.vaes.qwenimage import (
    QwenImageVAEArchConfig,
    QwenImageVAEConfig,
)
from sglang.multimodal_gen.runtime.models.vaes.autoencoder_kl_qwenimage import (
    AutoencoderKLQwenImage,
)

_RESNET = (
    "residual.0.gamma",
    "residual.2.weight",
    "residual.2.bias",
    "residual.3.gamma",
    "residual.6.weight",
    "residual.6.bias",
)
_SHORTCUT = ("shortcut.weight", "shortcut.bias")
_RESAMPLE = ("resample.1.weight", "resample.1.bias")
_TIME_CONV = ("time_conv.weight", "time_conv.bias")
_ATTENTION = (
    "norm.gamma",
    "to_qkv.weight",
    "to_qkv.bias",
    "proj.weight",
    "proj.bias",
)
_MIDDLE = {0: _RESNET, 1: _ATTENTION, 2: _RESNET}
# Flat nn.Sequential indices of the original Wan VAE at dim_mult (1, 2, 4, 4),
# two residual blocks per stage (three in the decoder).
_ENCODER_DOWNSAMPLES = {
    0: _RESNET,
    1: _RESNET,
    2: _RESAMPLE,
    3: _RESNET + _SHORTCUT,
    4: _RESNET,
    5: _RESAMPLE + _TIME_CONV,
    6: _RESNET + _SHORTCUT,
    7: _RESNET,
    8: _RESAMPLE + _TIME_CONV,
    9: _RESNET,
    10: _RESNET,
}
_DECODER_UPSAMPLES = {
    0: _RESNET,
    1: _RESNET,
    2: _RESNET,
    3: _RESAMPLE + _TIME_CONV,
    4: _RESNET + _SHORTCUT,
    5: _RESNET,
    6: _RESNET,
    7: _RESAMPLE + _TIME_CONV,
    8: _RESNET,
    9: _RESNET,
    10: _RESNET,
    11: _RESAMPLE,
    12: _RESNET,
    13: _RESNET,
    14: _RESNET,
}


def _wan_layout_keys() -> list[str]:
    keys = [
        f"{conv}.{name}" for conv in ("conv1", "conv2") for name in ("weight", "bias")
    ]
    for coder, stage, blocks in (
        ("encoder", "downsamples", _ENCODER_DOWNSAMPLES),
        ("decoder", "upsamples", _DECODER_UPSAMPLES),
    ):
        keys += [f"{coder}.conv1.weight", f"{coder}.conv1.bias"]
        keys += [f"{coder}.head.0.gamma", f"{coder}.head.2.weight"]
        keys += [f"{coder}.head.2.bias"]
        for group, layout in ((stage, blocks), ("middle", _MIDDLE)):
            keys += [
                f"{coder}.{group}.{index}.{name}"
                for index, names in layout.items()
                for name in names
            ]
    return keys


def _qwen_image_vae_keys() -> set[str]:
    arch_config = QwenImageVAEArchConfig()
    # loaded from the checkpoint's config.json, not declared fields
    arch_config.latents_mean = (0.0,) * arch_config.z_dim
    arch_config.latents_std = (1.0,) * arch_config.z_dim
    with mock.patch(
        f"{AutoencoderKLQwenImage.__module__}.get_local_torch_device",
        return_value=torch.device("cpu"),
    ):
        vae = AutoencoderKLQwenImage(QwenImageVAEConfig(arch_config=arch_config))
    return set(vae.state_dict())


def test_wan_layout_keys_map_onto_the_whole_state_dict():
    wan_keys = _wan_layout_keys()
    mapped = [AutoencoderKLQwenImage.checkpoint_key_mapper(key) for key in wan_keys]

    assert len(set(mapped)) == len(wan_keys)
    assert set(mapped) == _qwen_image_vae_keys()


def test_diffusers_layout_keys_pass_through():
    for key in _qwen_image_vae_keys():
        assert AutoencoderKLQwenImage.checkpoint_key_mapper(key) == key

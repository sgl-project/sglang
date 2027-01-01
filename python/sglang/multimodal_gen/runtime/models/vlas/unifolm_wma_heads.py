# SPDX-License-Identifier: Apache-2.0
"""UnifoLM-WMA-0 action and state heads: a 1D UNet over each frame's vector."""

from collections import OrderedDict

import torch
import torchvision
from diffusers.models.embeddings import Timesteps
from torch import Tensor, nn

from sglang.multimodal_gen.configs.pipeline_configs.unifolm_wma import UnifoLMWMAArch

_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)
_RESNET_CHANNELS = 512
_CHANNELS_PER_NORM_GROUP = 16
_IMAGE_KEYPOINTS = 128
_TIME_DIM = 128
_TIME_HIDDEN_DIM = 512
# Length of the axis each of the frame's values is embedded into.
_EMBED_DIM = 32
_NORM_GROUPS = 8
# Position of the resampler in a level, fixed by the checkpoint's parameter names.
_RESAMPLER = 3
# Keypoint layer of each of the nine hidden states, ordered down, middle, up.
STATE_LAYERS = (0, 1, 2, 3, 3, 3, 2, 1, 0)


class KeypointLayer(nn.Module):
    """[N, C, h, w] to the expected (x, y) of K soft keypoints, [N, 2K]."""

    def __init__(self, *, in_channels: int, num_keypoints: int):
        super().__init__()
        self.nets = nn.Conv2d(in_channels, num_keypoints, kernel_size=1)
        # Fixed at 1, but part of the checkpoint.
        self.temperature = nn.Parameter(torch.ones(1), requires_grad=False)

    def forward(self, features: Tensor) -> Tensor:
        logits = self.nets(features)
        probs = (logits.flatten(2) / self.temperature).softmax(dim=-1)
        probs = probs.unflatten(-1, logits.shape[-2:])
        height, width = logits.shape[-2:]
        xs = torch.linspace(-1, 1, width, device=probs.device, dtype=probs.dtype)
        ys = torch.linspace(-1, 1, height, device=probs.device, dtype=probs.dtype)
        x = probs.sum(dim=2) @ xs
        y = probs.sum(dim=3) @ ys
        return torch.stack([x, y], dim=-1).flatten(1)


def _image_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(channels // _CHANNELS_PER_NORM_GROUP, channels)


class _ObservationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet18(norm_layer=_image_norm)
        backbone = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.key_model_map = nn.ModuleDict({"image": backbone})
        self.spatial_softmax = KeypointLayer(
            in_channels=_RESNET_CHANNELS, num_keypoints=_IMAGE_KEYPOINTS
        )

    def forward(self, *, frames: Tensor, state: Tensor) -> Tensor:
        images = frames.flatten(0, 1)
        mean = images.new_tensor(_IMAGE_MEAN).reshape(1, 3, 1, 1)
        std = images.new_tensor(_IMAGE_STD).reshape(1, 3, 1, 1)
        backbone = self.key_model_map["image"]
        # The inputs are fp32; the weights may be bf16.
        dtype = backbone[0].weight.dtype
        keypoints = self.spatial_softmax(backbone(((images - mean) / std).to(dtype)))
        # Per moment: its keypoints then its state; moments oldest first.
        per_moment = torch.cat([keypoints, state.flatten(0, 1).to(dtype)], dim=-1)
        return per_moment.reshape(len(frames), -1)


class _ConvBlock(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=5, padding=2),
            nn.GroupNorm(_NORM_GROUPS, out_channels),
            nn.Mish(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class _ResidualBlock(nn.Module):
    def __init__(self, *, in_channels: int, out_channels: int, cond_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                _ConvBlock(in_channels=in_channels, out_channels=out_channels),
                _ConvBlock(in_channels=out_channels, out_channels=out_channels),
            ]
        )
        self.cond_encoder = nn.Sequential(
            nn.Mish(), nn.Linear(cond_dim, 2 * out_channels)
        )
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: Tensor, *, cond: Tensor) -> Tensor:
        first, second = self.blocks
        scale, bias = self.cond_encoder(cond).unsqueeze(-1).chunk(2, dim=1)
        out = second(first(x) * scale + bias)
        return out + self.residual_conv(x)


def _resample(conv: nn.Module) -> nn.Sequential:
    # The checkpoint names the convolution "conv".
    return nn.Sequential(OrderedDict(conv=conv))


def _level(
    *, in_channels: int, out_channels: int, cond_dim: int, resample: nn.Module
) -> nn.ModuleList:
    # Slot 2 holds no weights; it keeps the resampler at _RESAMPLER.
    return nn.ModuleList(
        [
            _ResidualBlock(
                in_channels=in_channels, out_channels=out_channels, cond_dim=cond_dim
            ),
            _ResidualBlock(
                in_channels=out_channels, out_channels=out_channels, cond_dim=cond_dim
            ),
            nn.Identity(),
            resample,
        ]
    )


def _run_level(level: nn.ModuleList, x: Tensor, *, cond: Tensor) -> Tensor:
    first, second = level[0], level[1]
    return second(first(x, cond=cond), cond=cond)


class ActionHead(nn.Module):
    """Predicts the noise in [B, T, 16] actions or states."""

    def __init__(self, arch: UnifoLMWMAArch):
        super().__init__()
        dims = arch.head_down_dims
        # Channels of the hidden states at each resolution of the video UNet.
        state_channels = [arch.model_channels * mult for mult in arch.channel_mult]
        observation_dim = arch.obs_steps * (2 * _IMAGE_KEYPOINTS + arch.vector_dim)
        cond_dims = [
            _TIME_DIM + observation_dim + 2 * state_channels[layer]
            for layer in STATE_LAYERS
        ]

        self.obs_encoder = _ObservationEncoder()
        self.spatial_softmax_blocks = nn.ModuleList(
            KeypointLayer(in_channels=channels, num_keypoints=channels)
            for channels in state_channels
        )
        self.diffusion_step_encoder = nn.Sequential(
            Timesteps(_TIME_DIM, flip_sin_to_cos=False, downscale_freq_shift=1),
            nn.Linear(_TIME_DIM, _TIME_HIDDEN_DIM),
            nn.Mish(),
            nn.Linear(_TIME_HIDDEN_DIM, _TIME_DIM),
        )
        self.proj_in_action = nn.Sequential(
            nn.Linear(1, _EMBED_DIM), nn.LayerNorm(_EMBED_DIM)
        )

        in_dims = (arch.vector_dim, *dims[:-1])
        self.down_modules = nn.ModuleList(
            _level(
                in_channels=in_channels,
                out_channels=out_channels,
                cond_dim=cond_dims[index],
                resample=(
                    _resample(
                        nn.Conv1d(out_channels, out_channels, 3, stride=2, padding=1)
                    )
                    if index < len(dims) - 1
                    else nn.Identity()
                ),
            )
            for index, (in_channels, out_channels) in enumerate(zip(in_dims, dims))
        )
        self.mid_modules = nn.ModuleList(
            _ResidualBlock(
                in_channels=dims[-1],
                out_channels=dims[-1],
                cond_dim=cond_dims[len(dims)],
            )
            for _ in range(2)
        )
        # Each up level takes [current, skip] and returns the width of its skip.
        up_dims = tuple(reversed(dims))
        current_dims = (dims[-1], *up_dims[:-1])
        self.up_modules = nn.ModuleList(
            _level(
                in_channels=current_channels + out_channels,
                out_channels=out_channels,
                cond_dim=cond_dims[len(dims) + 1 + index],
                resample=(
                    _resample(
                        nn.ConvTranspose1d(
                            out_channels, out_channels, 4, stride=2, padding=1
                        )
                    )
                    if index < len(dims) - 1
                    else nn.Identity()
                ),
            )
            for index, (current_channels, out_channels) in enumerate(
                zip(current_dims, up_dims)
            )
        )

        self.final_conv = nn.Sequential(
            _ConvBlock(in_channels=dims[0], out_channels=dims[0]),
            nn.Conv1d(dims[0], arch.vector_dim, kernel_size=1),
        )
        self.proj_out_action = nn.Sequential(
            nn.LayerNorm(_EMBED_DIM), nn.Linear(_EMBED_DIM, 1)
        )

    def encode_observation(self, *, frames: Tensor, state: Tensor) -> Tensor:
        """Features of the observed frames and states, constant over sampling steps."""
        return self.obs_encoder(frames=frames, state=state)

    def _conditions(
        self,
        *,
        timestep: Tensor,
        hidden_states: tuple[Tensor, ...],
        observation: Tensor,
    ) -> list[Tensor]:
        """One [B * T, width] condition per hidden state."""
        num_frames = hidden_states[0].shape[1]
        # Computed in fp32, whatever type the weights have.
        sinusoid = self.diffusion_step_encoder[0](timestep).to(observation.dtype)
        time = self.diffusion_step_encoder[1:](sinusoid)
        shared = torch.cat([time, observation], dim=-1)
        shared = shared.repeat_interleave(num_frames, dim=0)
        return [
            torch.cat(
                [shared, self.spatial_softmax_blocks[layer](hidden.flatten(0, 1))],
                dim=-1,
            )
            for layer, hidden in zip(STATE_LAYERS, hidden_states, strict=True)
        ]

    def forward(
        self,
        sample: Tensor,
        *,
        timestep: Tensor,
        hidden_states: tuple[Tensor, ...],
        observation: Tensor,
    ) -> Tensor:
        """All inputs but ``timestep`` must have the type of the weights."""
        conditions = self._conditions(
            timestep=timestep, hidden_states=hidden_states, observation=observation
        )
        num_levels = len(self.down_modules)
        # The frame's values are the channels, their embedding is the length axis.
        x = self.proj_in_action(sample.unsqueeze(-1)).flatten(0, 1)
        skips = []
        for level, cond in zip(self.down_modules, conditions[:num_levels]):
            x = _run_level(level, x, cond=cond)
            skips.append(x)
            x = level[_RESAMPLER](x)
        for block in self.mid_modules:
            x = block(x, cond=conditions[num_levels])
        for level, cond in zip(self.up_modules, conditions[num_levels + 1 :]):
            x = _run_level(level, torch.cat([x, skips.pop()], dim=1), cond=cond)
            x = level[_RESAMPLER](x)
        out = self.proj_out_action(self.final_conv(x)).squeeze(-1)
        return out.unflatten(0, sample.shape[:2])

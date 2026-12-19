# This file contains code adapted from Descript Audio Codec (DAC),
# https://github.com/descriptinc/descript-audio-codec. The Vidu S3 Audio VAE
# weights were trained from scratch by the Shengshu Vidu S team.
#
# MIT License
#
# Copyright (c) 2023-present, Descript
# Copyright (c) 2026 Shengshu Vidu S team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadableModuleMixin,
)

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.diffusion import (
        can_use_fused_snake_bitexact,
        fused_snake_bitexact,
    )

    if can_use_fused_snake_bitexact(x, alpha):
        return fused_snake_bitexact(x, alpha)
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _snake(x, self.alpha)


def _conv(*args, **kwargs) -> nn.Conv1d:
    # Checkpoint stores weight_g / weight_v, so these layers need legacy weight_norm.
    return nn.utils.weight_norm(nn.Conv1d(*args, **kwargs))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        pad = ((7 - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            _conv(dim, dim, kernel_size=7, dilation=dilation, padding=pad),
            Snake1d(dim),
            _conv(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        if pad > 0:
            x = x[..., pad:-pad]
        return x + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            ResidualUnit(dim // 2, dilation=1),
            ResidualUnit(dim // 2, dilation=3),
            ResidualUnit(dim // 2, dilation=9),
            Snake1d(dim // 2),
            _conv(
                dim // 2,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, d_model: int, strides: list[int], d_latent: int):
        super().__init__()
        block = [_conv(1, d_model, kernel_size=7, padding=3)]
        for stride in strides:
            d_model *= 2
            block.append(EncoderBlock(d_model, stride))
        block += [Snake1d(d_model), _conv(d_model, d_latent, kernel_size=3, padding=1)]
        self.block = nn.Sequential(*block)
        self.enc_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DACEncoderWrapper(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        latent_dim: int = 128,
        d_model: int = 128,
        strides: list[int] = (4, 5, 6, 8),
    ):
        super().__init__()
        encoder_out_dim = d_model * 2 ** len(strides)
        self.encoder = Encoder(
            d_model=d_model, strides=list(strides), d_latent=encoder_out_dim
        )
        if in_channels != 1:
            # The first conv was exported with parametrized weight_norm.
            self.encoder.block[0] = nn.utils.parametrizations.weight_norm(
                nn.Conv1d(in_channels, d_model, kernel_size=7, padding=3)
            )
        self.proj_out = nn.Conv1d(self.encoder.enc_dim, latent_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(self.encoder(x))


class DacAudioVAE(nn.Module, LayerwiseOffloadableModuleMixin):
    """48 kHz DAC audio VAE for avatar audio conditioning.

    ``encode``: waveform ``[C, L]`` / ``[B, C, L]`` -> normalized latents
    ``[B, 64, L / 960]``. The caller owns padding and chunking; like the
    reference implementation, this class does not pad its input.
    """

    layer_names = ["encoder.encoder.block"]
    layerwise_offload_dit_group_enabled = False

    def __init__(
        self,
        path: str,
        device: str | int | list[int] = "cuda",
        dtype: str | torch.dtype = "fp32",
    ) -> None:
        super().__init__()
        if isinstance(device, (list, tuple)):
            device = device[0]
        self.device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        self.dtype = _DTYPES[dtype.lower()] if isinstance(dtype, str) else dtype

        config_path, weights_path = (
            Path(path) / "config.json",
            Path(path) / "model.safetensors",
        )
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.sample_rate = int(config.get("sample_rate", 48000))
        self.downsampling_ratio = int(config.get("downsampling_ratio", 960))
        self.io_channels = int(config.get("io_channels", 2))
        self.latent_dim = int(config.get("latent_dim", 64))
        self.norm_latents = bool(config.get("norm_latents", False))

        self.encoder = DACEncoderWrapper(**config["encoder"])
        with safe_open(str(weights_path), framework="pt", device="cpu") as weights:
            encoder_weights = {
                k.removeprefix("encoder."): weights.get_tensor(k)
                for k in weights.keys()  # noqa: SIM118 - safetensors handle
                if k.startswith("encoder.")
            }
        self.encoder.load_state_dict(encoder_weights, strict=True)

        if self.norm_latents:
            mean, var = config.get("latents_mean"), config.get("latents_var")
            if not mean or not var:
                raise ValueError("norm_latents requires latents_mean and latents_var")
            self.register_buffer(
                "latents_mean",
                torch.tensor(mean, dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "latents_std",
                torch.tensor(var, dtype=torch.float32).sqrt(),
                persistent=False,
            )

        self.to(self.device, self.dtype)
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.ndim == 2:
            audio = audio.unsqueeze(0)
        if audio.ndim != 3:
            raise ValueError(
                f"audio must be [C, L] or [B, C, L], got {tuple(audio.shape)}"
            )
        if audio.shape[1] != self.io_channels:
            raise ValueError(
                f"audio must have {self.io_channels} channels, got {audio.shape[1]}"
            )
        latents = self.encoder(audio.to(self.encoder.proj_out.weight)).chunk(2, dim=1)[
            0
        ]
        if self.norm_latents:
            latents = (
                latents - self.latents_mean.view(1, -1, 1)
            ) / self.latents_std.view(1, -1, 1)
        return latents

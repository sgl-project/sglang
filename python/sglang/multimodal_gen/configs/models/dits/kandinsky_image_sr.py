"""Checkpoint architecture for the baked Kandinsky ImageSR2.0 transformer."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig, DiTConfig


@dataclass
class KandinskyImageSRArchConfig(DiTArchConfig):
    in_visual_dim: int = 16
    out_visual_dim: int = 16
    time_dim: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    model_dim: int = 2560
    ff_dim: int = 10240
    num_visual_blocks: int = 50
    flash_layout: list[list[int]] | None = None
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    visual_cond: bool = False
    attention_type: str = "regular"
    baked_latent_size: int = 128
    baked_visual_modulation: bool = True
    baked_timesteps: tuple[float, ...] = (
        0.005,
        0.01,
        0.015,
        0.02,
        0.025,
        0.035,
        0.05,
        0.07,
        0.086,
        0.1,
        0.118,
        0.134,
        0.15,
        0.17,
        0.18,
        0.1885,
        0.207,
        0.21,
        0.2255,
        0.244,
        0.27,
        0.278,
        0.3,
        0.312,
        0.346,
        0.38,
    )
    in_channels: int = 16
    out_channels: int = 16

    def __post_init__(self) -> None:
        unknown = set(self.extra_attrs) - {"_class_name", "_diffusers_version"}
        if unknown:
            raise ValueError(
                f"Unsupported Kandinsky ImageSR config keys: {sorted(unknown)}"
            )
        if (
            self.visual_cond
            or self.attention_type != "regular"
            or not self.baked_visual_modulation
        ):
            raise ValueError(
                "Kandinsky ImageSR requires dense attention and baked visual modulation without visual conditioning"
            )

        self.patch_size = tuple(self.patch_size)
        self.axes_dims = tuple(self.axes_dims)
        self.baked_timesteps = tuple(self.baked_timesteps)
        if (
            len(self.patch_size) != 3
            or self.patch_size[0] != 1
            or min(self.patch_size) <= 0
        ):
            raise ValueError(f"Invalid Kandinsky ImageSR patch size: {self.patch_size}")
        if self.baked_latent_size <= 0 or any(
            self.baked_latent_size % patch for patch in self.patch_size[1:]
        ):
            raise ValueError(
                "Kandinsky ImageSR baked latent size must be divisible by its spatial patch sizes"
            )
        if len(self.axes_dims) != 3 or any(
            dim <= 0 or dim % 2 for dim in self.axes_dims
        ):
            raise ValueError(
                f"Kandinsky ImageSR RoPE requires three positive, even axis dimensions: {self.axes_dims}"
            )
        head_dim = sum(self.axes_dims)
        if self.model_dim <= 0 or self.model_dim % head_dim:
            raise ValueError(
                f"Kandinsky ImageSR model_dim must be a positive multiple of head_dim={head_dim}"
            )
        if (
            min(
                self.in_visual_dim,
                self.out_visual_dim,
                self.time_dim,
                self.ff_dim,
                self.num_visual_blocks,
            )
            <= 0
        ):
            raise ValueError(
                "Kandinsky ImageSR channel, time, FFN, and block dimensions must be positive"
            )
        if (
            not self.baked_timesteps
            or any(
                not math.isfinite(t) or not 0 <= t <= 1 for t in self.baked_timesteps
            )
            or len(set(self.baked_timesteps)) != len(self.baked_timesteps)
        ):
            raise ValueError(
                "Kandinsky ImageSR requires unique baked timesteps in [0, 1]"
            )

        if self.flash_layout is not None and (
            self.num_visual_blocks != 47
            or len(self.flash_layout) != self.num_visual_blocks
            or self.patch_size != (1, 2, 2)
            or any(
                not isinstance(block, (list, tuple))
                or len(block) != 2
                or any(type(dim) is not int or dim <= 0 for dim in block)
                for block in self.flash_layout
            )
        ):
            raise ValueError(
                "ImageSR Flash requires 47 (heads, FFN width) pairs and 2x2 spatial patches"
            )

        self.hidden_size = self.model_dim
        self.num_attention_heads = self.model_dim // head_dim
        self.in_channels = self.num_channels_latents = self.in_visual_dim
        self.out_channels = self.out_visual_dim


@dataclass
class KandinskyImageSRDiTConfig(DiTConfig):
    arch_config: KandinskyImageSRArchConfig = field(
        default_factory=KandinskyImageSRArchConfig
    )
    prefix: str = "KandinskyImageSR"

# SPDX-License-Identifier: Apache-2.0
"""Kandinsky S2V 1.0 speech-to-video transformer architecture.

Fields mirror the Diffusers ``KandinskyS2VTransformer3DModel`` config.json 1:1.
The distilled checkpoints widen the output head ``n_grid`` times
(``out_visual_dim = 16 * n_grid``); the PiFlow scheduler splits the grid."""

from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig, DiTConfig


@dataclass
class KandinskyS2VArchConfig(DiTArchConfig):
    # Module names match the checkpoint, so no renames are needed.
    param_names_mapping: dict = field(default_factory=dict)

    in_visual_dim: int = 16
    out_visual_dim: int = 16
    in_text_dim: int = 3584  # Qwen2.5-Omni Thinker hidden size
    in_text_dim2: int = 768  # CLIP-L pooled
    in_audio_dim: int = 3584  # Qwen2.5-Omni audio tower width
    time_dim: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    frame_buckets: tuple[int, int, int] = (2, 4, 24)
    enable_framepack: bool = True
    index_rope_ref_image: int = 40
    patch_proj1x_coef: tuple[int, int, int] = (1, 1, 1)
    patch_proj2x_coef: tuple[int, int, int] = (2, 2, 2)
    patch_proj4x_coef: tuple[int, int, int] = (4, 4, 4)
    model_dim: int = 1792
    ff_dim: int = 7168
    num_text_blocks: int = 2
    num_audio_blocks: int = 2
    num_visual_blocks: int = 32
    axes_dims: tuple[int, int, int] = (16, 24, 24)
    audio_inject_layers: tuple[int, ...] = ()
    text_rope_max_pos: int = 4096

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in (
            "patch_size",
            "frame_buckets",
            "patch_proj1x_coef",
            "patch_proj2x_coef",
            "patch_proj4x_coef",
            "axes_dims",
            "audio_inject_layers",
        ):
            setattr(self, name, tuple(getattr(self, name)))
        if self.patch_size[0] != 1:
            raise ValueError(f"temporal patch size must be 1, got {self.patch_size[0]}")
        head_dim = sum(self.axes_dims)
        if self.model_dim % head_dim != 0:
            raise ValueError(
                f"model_dim ({self.model_dim}) must be divisible by head_dim ({head_dim})"
            )
        self.hidden_size = self.model_dim
        self.num_attention_heads = self.model_dim // head_dim
        self.num_channels_latents = self.in_visual_dim


@dataclass
class KandinskyS2VConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=KandinskyS2VArchConfig)
    prefix: str = "KandinskyS2V"


__all__ = ["KandinskyS2VArchConfig", "KandinskyS2VConfig"]

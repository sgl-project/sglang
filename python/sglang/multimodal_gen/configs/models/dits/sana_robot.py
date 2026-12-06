# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.models.dits.base import DiTArchConfig, DiTConfig

SPATIAL_LAYOUTS = ("2x2", "t_shape")


@dataclass
class SanaRobotArchConfig(DiTArchConfig):
    """SANA-Robot-AR: the SANA-Video 2.0 backbone with Gated DeltaNet layers, robot rows and a chunk memory."""

    hidden_size: int = 2560
    depth: int = 32
    cross_attention_heads: int = 20
    in_channels: int = 128
    caption_channels: int = 2304
    linear_head_dim: int = 128
    softmax_head_dim: int = 256
    softmax_ratio: float = 0.25
    attn_res_block_size: int = 8
    mlp_ratio: float = 4.0
    patch_size: tuple[int, int, int] = (1, 1, 1)
    vae_temporal_stride: int = 8
    spatial_layout: str = "2x2"
    # Control steps of one action chunk and the past chunks the softmax layers keep besides the sink.
    actions_per_chunk: int = 32
    sliding_window_chunks: int = 1
    robot_dim: int = 80

    def __post_init__(self) -> None:
        super().__post_init__()
        self.patch_size = tuple(self.patch_size)
        if self.spatial_layout not in SPATIAL_LAYOUTS:
            raise ValueError(f"spatial_layout must be one of {SPATIAL_LAYOUTS}")
        self.num_attention_heads = self.cross_attention_heads
        self.num_channels_latents = self.in_channels


@dataclass
class SanaRobotConfig(DiTConfig):
    arch_config: DiTArchConfig = field(default_factory=SanaRobotArchConfig)
    prefix: str = "SanaRobot"

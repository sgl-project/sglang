# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field, replace
from typing import Any

import torch

from sglang.multimodal_gen.configs.models.dits.wanvideo import (
    WanVideoArchConfig,
    WanVideoConfig,
)
from sglang.multimodal_gen.configs.models.vaes.wanvae import (
    Wan22VAEArchConfig,
    WanVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.model_deployment_config import (
    ModelDeploymentConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_TI2V_5B_Config,
    _make_wan_umt5_config,
    _wan_whitespace_clean,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType


@dataclass
class IrisPipelineConfig(Wan2_2_TI2V_5B_Config):
    task_type: ModelTaskType = ModelTaskType.I2V
    dit_config: WanVideoConfig = field(
        default_factory=lambda: WanVideoConfig(
            arch_config=WanVideoArchConfig(
                num_attention_heads=24,
                num_layers=30,
                ffn_dim=14336,
                in_channels=48,
                out_channels=48,
                local_attn_size=21,
            )
        )
    )
    vae_config: WanVAEConfig = field(
        default_factory=lambda: WanVAEConfig(
            arch_config=Wan22VAEArchConfig(clip_output=False)
        )
    )
    text_encoder_configs: tuple = field(
        default_factory=lambda: (_make_wan_umt5_config(),)
    )
    preprocess_text_funcs: tuple = (_wan_whitespace_clean,)
    vae_precision: str = "bf16"
    vae_decode_precision: str = "bf16"

    def get_model_deployment_config(self) -> ModelDeploymentConfig:
        return replace(
            super().get_model_deployment_config(), supports_cfg_parallel=False
        )

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        if server_args.tp_size != 1 or server_args.sp_degree != 1:
            raise ValueError("Offline Iris requires --tp-size 1 and --sp-degree 1")

    def get_decode_scale_and_shift(self, device, dtype, vae):
        arch = self.vae_config.arch_config
        mean = torch.tensor(arch.latents_mean, device=device, dtype=dtype).view(
            1, -1, 1, 1, 1
        )
        std = torch.tensor(arch.latents_std, device=device, dtype=dtype).view_as(mean)
        return std.reciprocal(), mean


def register():
    from sglang.multimodal_gen.configs.sample.abot_world_iris import IrisSamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=IrisSamplingParams,
        pipeline_config_cls=IrisPipelineConfig,
        hf_model_paths=["acvlab/ABot-World-0-5-5B-Iris"],
        model_detectors=[lambda path: "abot-world-0-5-5b-iris" in path.lower()],
    )

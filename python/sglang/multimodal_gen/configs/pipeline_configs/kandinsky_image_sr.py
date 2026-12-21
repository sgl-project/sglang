"""Native inference configuration for Kandinsky ImageSR 2.0."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from sglang.multimodal_gen.configs.models.dits.kandinsky_image_sr import (
    KandinskyImageSRDiTConfig,
)
from sglang.multimodal_gen.configs.models.vaes.flux import FluxVAEConfig
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.kandinsky_image_sr import (
    KandinskyImageSRSamplingParams,
)
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.utils.precision import resolve_decode_precision

IMAGE_SR_LATENT_SCALE = 0.3611
IMAGE_SR_MODEL_ID = "kandinskylab/Kandinsky-ImageSR-2.0"
IMAGE_SR_FLASH_MODEL_ID = f"{IMAGE_SR_MODEL_ID}-Flash"
IMAGE_SR_PIPELINE_NAME = "KandinskyImageSRPipeline"


@dataclass
class KandinskyImageSRPipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.I2I
    skip_input_image_preprocess: bool = True
    native_only_components: tuple[str, ...] = ("transformer", "vae")
    dit_config: KandinskyImageSRDiTConfig = field(
        default_factory=KandinskyImageSRDiTConfig
    )
    dit_precision: str = "bf16"
    vae_config: FluxVAEConfig = field(default_factory=FluxVAEConfig)
    vae_precision: str = "bf16"
    vae_tiling: bool = False
    vae_sp: bool = False
    text_encoder_configs: tuple[Any, ...] = ()
    text_encoder_precisions: tuple[str, ...] = ()
    preprocess_text_funcs: tuple[Callable[..., Any], ...] = ()
    postprocess_text_funcs: tuple[Callable[..., Any], ...] = ()
    should_use_guidance: bool = False

    def supports_disaggregation(self) -> bool:
        """The tile loop uses both components on each participating rank."""
        return False

    def supports_dynamic_batching(self) -> bool:
        """The baked transformer processes one tile at a time."""
        return False

    def get_decode_scale_and_shift(
        self, device: torch.device, dtype: torch.dtype, vae: torch.nn.Module
    ) -> tuple[float, None]:
        """Restore ImageSR's unshifted Flux latent space before decoding."""
        del device, dtype, vae
        return IMAGE_SR_LATENT_SCALE, None

    def preprocess_decoding(
        self,
        latents: torch.Tensor,
        server_args: Any = None,
        vae: torch.nn.Module | None = None,
    ) -> torch.Tensor:
        """Round the de-scaled latents to the VAE dtype before autocast."""
        del vae
        if server_args is None:
            return latents
        return latents.to(resolve_decode_precision(server_args))


def register() -> None:
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=KandinskyImageSRSamplingParams,
        pipeline_config_cls=KandinskyImageSRPipelineConfig,
        hf_model_paths=[IMAGE_SR_MODEL_ID, IMAGE_SR_FLASH_MODEL_ID],
    )

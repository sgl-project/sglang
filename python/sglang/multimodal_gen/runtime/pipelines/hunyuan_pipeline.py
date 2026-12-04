# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
"""
Hunyuan video diffusion pipeline implementation.

This module contains an implementation of the Hunyuan video diffusion pipeline
using the modular pipeline architecture.
"""

import torch

from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import (
    hunyuanvideo15_bucket_size,
)
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import (
    DenoisingStage,
    InputValidationStage,
    TextEncodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class HunyuanVideoPipeline(ComposedPipelineBase):
    pipeline_name = "HunyuanVideoPipeline"

    _required_config_modules = [
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "vae",
        "transformer",
        "scheduler",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_stage(
            TextEncodingStage(
                text_encoders=[
                    self.get_module("text_encoder"),
                    self.get_module("text_encoder_2"),
                ],
                tokenizers=[
                    self.get_module("tokenizer"),
                    self.get_module("tokenizer_2"),
                ],
            ),
            "prompt_encoding_stage_primary",
        )
        self.add_standard_timestep_preparation_stage()
        self.add_standard_latent_preparation_stage()
        self.add_standard_denoising_stage()
        self.add_standard_decoding_stage()


_HUNYUANVIDEO15_TEXT_MODULES = {
    "text_encoder_key": ["text_encoder", "text_encoder_2"],
    "tokenizer_key": ["tokenizer", "tokenizer_2"],
}


class HunyuanVideo15Pipeline(ComposedPipelineBase):
    pipeline_name = "HunyuanVideo15Pipeline"

    _required_config_modules = [
        "text_encoder",
        "text_encoder_2",
        "tokenizer",
        "tokenizer_2",
        "vae",
        "transformer",
        "scheduler",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_standard_t2i_stages(**_HUNYUANVIDEO15_TEXT_MODULES)


class HunyuanVideo15ConditionImageStage(PipelineStage):
    """Crops the condition image to the checkpoint's aspect-ratio bucket, which
    also sets the output size; SigLIP and the VAE both see the cropped image."""

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        config = server_args.pipeline_config
        image = batch.condition_image
        if isinstance(image, list):
            image = image[0] if image else None
        if image is None:
            raise ValueError("HunyuanVideo-1.5 image-to-video needs an input image")
        height, width = hunyuanvideo15_bucket_size(
            image.height, image.width, config.dit_config.arch_config.target_size
        )
        batch.condition_image = config.resize_condition_image(image, height, width)
        batch.height, batch.width = height, width
        return batch


class HunyuanVideo15MeanFlowDenoisingStage(DenoisingStage):
    """Step-distilled (MeanFlow) checkpoints also take the end of each step's
    interval: the next timestep, or 0 at the last step."""

    def _predict_noise(
        self,
        current_model,
        latent_model_input,
        timestep,
        target_dtype,
        guidance,
        **kwargs,
    ):
        context = get_forward_context()
        timesteps = context.forward_batch.timesteps
        next_index = context.current_timestep + 1
        timestep_r = (
            timesteps[next_index]
            if next_index < len(timesteps)
            else torch.zeros((), device=timestep.device, dtype=timesteps.dtype)
        )
        return super()._predict_noise(
            current_model,
            latent_model_input,
            timestep,
            target_dtype,
            guidance,
            timestep_r=timestep_r.to(timestep.device).expand_as(timestep),
            **kwargs,
        )


class HunyuanVideo15ImageToVideoPipeline(ComposedPipelineBase):
    pipeline_name = "HunyuanVideo15ImageToVideoPipeline"

    _required_config_modules = [
        *HunyuanVideo15Pipeline._required_config_modules,
        "image_encoder",
        "feature_extractor",
    ]

    def create_pipeline_stages(self, server_args: ServerArgs):
        self.add_stage(InputValidationStage())
        self.add_stage(HunyuanVideo15ConditionImageStage())
        meanflow = server_args.pipeline_config.dit_config.arch_config.use_meanflow
        self.add_standard_ti2v_stages(
            include_input_validation=False,
            image_processor_key="feature_extractor",
            denoising_stage_factory=(
                (
                    lambda: HunyuanVideo15MeanFlowDenoisingStage(
                        transformer=self.get_module("transformer"),
                        scheduler=self.get_module("scheduler"),
                        vae=self.get_module("vae"),
                        pipeline=self,
                    )
                )
                if meanflow
                else None
            ),
            **_HUNYUANVIDEO15_TEXT_MODULES,
        )


EntryClass = [
    HunyuanVideoPipeline,
    HunyuanVideo15Pipeline,
    HunyuanVideo15ImageToVideoPipeline,
]

# SPDX-License-Identifier: Apache-2.0
"""Meta DINOv3 ViT feature extraction pipeline (``facebook/dinov3-vit*``)."""

from pathlib import Path
from typing import ClassVar

import torch

from sglang.multimodal_gen.configs.pipeline_configs.dinov3 import DINOv3PipelineConfig
from sglang.multimodal_gen.configs.sample.dinov3 import DINOv3SamplingParams
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.loader.weights.hub import maybe_download_model
from sglang.multimodal_gen.runtime.models.encoders.dinov3 import DINOv3ViT
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.dinov3 import (
    DINOv3EncodeStage,
    DINOv3PostprocessStage,
    DINOv3PreprocessStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs


class DINOv3Pipeline(ComposedPipelineBase):
    pipeline_name = "DINOv3Pipeline"
    pipeline_config_cls = DINOv3PipelineConfig
    sampling_params_cls = DINOv3SamplingParams
    _required_config_modules: ClassVar[list[str]] = []

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: dict[str, torch.nn.Module] | None = None,
    ) -> dict[str, torch.nn.Module]:
        if loaded_modules is not None:
            return loaded_modules
        checkpoint_dir = maybe_download_model(
            self.model_path,
            allow_patterns=["model*.safetensors", "*.safetensors.index.json"],
            revision=server_args.revision,
        )
        vision_model = DINOv3ViT.from_pretrained(
            Path(checkpoint_dir),
            config=server_args.pipeline_config,
            device=get_local_torch_device(),
        )
        return {"vision_model": vision_model}

    def initialize_pipeline(self, server_args: ServerArgs) -> None:
        # The server's synthetic warmup request covers visual generation only.
        if server_args.warmup_mode != "off":
            self._warmup(server_args.pipeline_config)

    def _warmup(self, config: DINOv3PipelineConfig) -> None:
        vision_model = self.get_module("vision_model")
        vision_model(
            torch.zeros(
                (1, config.num_channels, *config.image_size),
                device=vision_model.device,
                dtype=vision_model.dtype,
            )
        )
        current_platform.synchronize()

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        config = server_args.pipeline_config
        vision_model = self.get_module("vision_model")
        self.add_stage(
            DINOv3PreprocessStage(model=vision_model, config=config),
            "dinov3_preprocess",
        )
        self.add_stage(DINOv3EncodeStage(model=vision_model), "dinov3_encode")
        self.add_stage(DINOv3PostprocessStage(config=config), "dinov3_postprocess")


EntryClass = DINOv3Pipeline

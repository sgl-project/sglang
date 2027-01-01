# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.sample.sampling_params import (
    MissingSidePolicy,
    SamplingParams,
)
from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType

# VAE downsampling (8) times the DiT patch size (2)
_ZIMAGE_SIZE_MULTIPLE = 16


@dataclass
class ZImageSamplingParams(SamplingParams):
    _request_size_model_name = "Z-Image"
    # InputValidationStage derives a missing side, so derive and align it here too.
    _request_size_missing_side = MissingSidePolicy.FILL_16_9

    num_inference_steps: int = 50
    num_frames: int = 1
    negative_prompt: str = ""
    guidance_scale: float = 5.0
    cfg_normalization: float | bool = True
    strength: float = 0.6

    @classmethod
    def image_request_extra_fields(cls) -> frozenset[str]:
        return super().image_request_extra_fields() | {"strength"}

    def _validate(self):
        super()._validate()
        if (
            isinstance(self.strength, bool)
            or not isinstance(self.strength, (int, float))
            or not 0.0 < self.strength <= 1.0
        ):
            raise ValueError("strength must be in (0, 1]")

    def _validate_with_pipeline_config(self, pipeline_config):
        super()._validate_with_pipeline_config(pipeline_config)
        if self.resolve_task_type(pipeline_config) == ModelTaskType.I2I:
            if isinstance(self.image_path, list) and len(self.image_path) != 1:
                raise ValueError("Z-Image img2img requires exactly one input image")
            if self.progressive_mode != "fullres":
                raise ValueError("Z-Image img2img requires progressive_mode='fullres'")

    def _request_size_multiple(self, pipeline_config) -> int | None:
        from sglang.multimodal_gen.configs.pipeline_configs.zimage import (
            ZImagePipelineConfig,
        )

        # The native DiT cannot split an odd latent side into 2x2 patches. The
        # diffusers backend keeps its own size handling.
        if not isinstance(pipeline_config, ZImagePipelineConfig):
            return None
        return _ZIMAGE_SIZE_MULTIPLE

    def should_use_classifier_free_guidance(self) -> bool:
        if self.negative_prompt is None:
            self.negative_prompt = ""
        return self.guidance_scale > 0.0


@dataclass
class ZImageTurboSamplingParams(ZImageSamplingParams):
    num_inference_steps: int = 9

    num_frames: int = 1
    # Z-Image officially recommends starting at 1024x1024
    height: int = 1024
    width: int = 1024
    # fps: int = 24

    guidance_scale: float = 0.0
    cfg_normalization: float | bool = False

    teacache_params: TeaCacheParams = field(
        default_factory=lambda: TeaCacheParams(
            teacache_thresh=0.15,
            coefficients=[
                7.33226126e02,
                -4.01131952e02,
                6.75869174e01,
                -3.14987800e00,
                9.61237896e-02,
            ],
        )
    )

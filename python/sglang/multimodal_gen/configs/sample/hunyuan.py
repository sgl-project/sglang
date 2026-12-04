# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.teacache import TeaCacheParams
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


@dataclass
class HunyuanSamplingParams(SamplingParams):
    num_inference_steps: int = 50

    num_frames: int = 125
    height: int = 720
    width: int = 1280
    fps: int = 24

    guidance_scale: float = 1.0

    # HunyuanVideo supported resolutions
    supported_resolutions: list[tuple[int, int]] | None = field(
        default_factory=lambda: [
            # 540p resolutions
            (960, 544),  # 9:16
            (544, 960),  # 16:9
            (832, 624),  # 4:3
            (624, 832),  # 3:4
            (720, 720),  # 1:1
            # 720p resolutions (recommended)
            (1280, 720),  # 9:16
            (720, 1280),  # 16:9
            (832, 1104),  # 4:3
            (1104, 832),  # 3:4
            (960, 960),  # 1:1
        ]
    )

    teacache_params: TeaCacheParams = field(
        default_factory=lambda: TeaCacheParams(
            teacache_thresh=0.15,
            # from https://github.com/ali-vilab/TeaCache/blob/7c10efc4702c6b619f47805f7abe4a7a08085aa0/TeaCache4HunyuanVideo/teacache_sample_video.py#L222
            coefficients=[
                7.33226126e02,
                -4.01131952e02,
                6.75869174e01,
                -3.14987800e00,
                9.61237896e-02,
            ],
        )
    )

    def _adjust_visual_fields(self, server_args, pipeline_config) -> None:
        super()._adjust_visual_fields(server_args, pipeline_config)
        self._align_resolution(pipeline_config)

    def prepare_synthetic_warmup_request_for_queue(self, req, server_args) -> None:
        super().prepare_synthetic_warmup_request_for_queue(req, server_args)
        # Warmup requests are built directly and skip _adjust_visual_fields.
        self._align_resolution(server_args.pipeline_config)

    def _align_resolution(self, pipeline_config) -> None:
        from sglang.multimodal_gen.configs.pipeline_configs.hunyuan import (
            HunyuanConfig,
        )

        # The DiT splits the latent into 2x2 patches, so the VAE-floored latent needs an
        # even side; align the request to the VAE factor times the patch size instead.
        # The diffusers backend keeps its own size handling.
        if not isinstance(pipeline_config, HunyuanConfig):
            return
        if self.width is None and self.height is None:
            return
        # InputValidationStage fills a missing side from 16:9 after this runs.
        if self.height is None and self.width > 0:
            self.height = max(1, self.width * 720 // 1280)
        elif self.width is None and self.height > 0:
            self.width = max(1, self.height * 1280 // 720)
        if self.width is None or self.height is None:
            return
        if self.width <= 0 or self.height <= 0:
            return
        multiple = (
            pipeline_config.vae_config.arch_config.spatial_compression_ratio
            * pipeline_config.dit_config.arch_config.patch_size
        )
        requested_size = (self.width, self.height)
        self.width = max(multiple, self.width // multiple * multiple)
        self.height = max(multiple, self.height // multiple * multiple)
        if (self.width, self.height) != requested_size:
            logger.warning(
                "HunyuanVideo requires dimensions divisible by %s; adjusted requested "
                "resolution from %sx%s to %sx%s",
                multiple,
                *requested_size,
                self.width,
                self.height,
            )


@dataclass
class FastHunyuanSamplingParam(HunyuanSamplingParams):
    num_inference_steps: int = 6


@dataclass
class HunyuanVideo15SamplingParams(SamplingParams):
    """HunyuanVideo-1.5 480p with classifier-free guidance."""

    num_inference_steps: int = 50
    num_frames: int = 121
    height: int = 480
    width: int = 848
    fps: int = 24
    guidance_scale: float = 6.0
    negative_prompt: str = ""


@dataclass
class HunyuanVideo15DistilledSamplingParams(HunyuanVideo15SamplingParams):
    """CFG-distilled 480p checkpoints run a single branch."""

    guidance_scale: float = 1.0


@dataclass
class HunyuanVideo15StepDistilledSamplingParams(HunyuanVideo15DistilledSamplingParams):
    num_inference_steps: int = 12


@dataclass
class HunyuanVideo15720pSamplingParams(HunyuanVideo15SamplingParams):
    height: int = 720
    width: int = 1280


@dataclass
class HunyuanVideo15720pDistilledSamplingParams(HunyuanVideo15720pSamplingParams):
    guidance_scale: float = 1.0

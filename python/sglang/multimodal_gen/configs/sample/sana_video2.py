# SPDX-License-Identifier: Apache-2.0
"""Sampling defaults for the SANA-Video 2.0 5B checkpoint."""

from dataclasses import dataclass

from sglang.multimodal_gen.configs.sample.sana_video import SanaVideoSamplingParams

# VAE downsampling (32) times the DiT patch size (1)
_SANA_VIDEO2_SIZE_MULTIPLE = 32


@dataclass
class SanaVideo2SamplingParams(SanaVideoSamplingParams):
    _request_size_model_name = "SANA-Video 2.0"

    height: int = 736
    width: int = 1280
    num_frames: int = 193
    fps: int = 24
    # Video tokens are sharded inside the model, so the frame count needs no
    # alignment to the GPU count.
    adjust_frames: bool = False
    guidance_scale: float = 8.0
    motion_score: int = 10
    high_motion: bool = False

    def _request_size_multiple(self, pipeline_config) -> int | None:
        from sglang.multimodal_gen.configs.pipeline_configs.sana_video2 import (
            SanaVideo2PipelineConfig,
        )

        # SanaVideo2LatentPreparationStage rejects other sizes.
        if not isinstance(pipeline_config, SanaVideo2PipelineConfig):
            return None
        return _SANA_VIDEO2_SIZE_MULTIPLE

    def build_request_extra(self):
        return {
            **super().build_request_extra(),
            "motion_score": self.motion_score,
            "high_motion": self.high_motion,
        }

    @classmethod
    def video_request_extra_fields(cls):
        return super().video_request_extra_fields() | {"motion_score", "high_motion"}

# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import os
from dataclasses import dataclass

from sglang.multimodal_gen.configs.sample.lora import LoRAAdapterRequest
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams


@dataclass
class QwenImageSamplingParams(SamplingParams):
    negative_prompt: str = " "
    num_frames: int = 1
    # Denoising stage
    guidance_scale: float = 4.0
    num_inference_steps: int = 50


@dataclass
class QwenImage2512SamplingParams(QwenImageSamplingParams):
    negative_prompt: str = "低分辨率，低画质，肢体畸形，手指畸形，画面过饱和，蜡像感，人脸无细节，过度光滑，画面具有AI感。构图混乱。文字模糊，扭曲。"


@dataclass
class QwenImageEditPlusSamplingParams(QwenImageSamplingParams):
    # Denoising stage
    guidance_scale: float = 4.0
    # true_cfg_scale: float = 4.0
    num_inference_steps: int = 40


@dataclass
class QwenImageTatamiSamplingParams(QwenImageSamplingParams):
    prompt: str = " "
    negative_prompt: str | None = None
    # One conditional forward: the conditioning is fixed and there is no CFG.
    guidance_scale: float = 1.0
    num_inference_steps: int = 1

    @classmethod
    def default_image_output_format(cls) -> str:
        # material maps feed renderers; JPEG artifacts are not acceptable
        return "png"

    def _adjust(self, server_args):
        super()._adjust(server_args)
        # Checked before the request is queued so it fails with HTTP 400, not
        # with a 500 after the map is computed and cannot be encoded.
        preset = server_args.pipeline_config.preset_for(self.lora)
        ext = os.path.splitext(self.output_file_name or "")[1].lstrip(".").lower()
        if preset.output_bit_depth == 16 and ext and ext != "png":
            raise ValueError(f'16-bit images need output_format="png", got "{ext}"')

    def prepare_synthetic_warmup_request_for_queue(self, req, server_args) -> None:
        super().prepare_synthetic_warmup_request_for_queue(req, server_args)
        presets = server_args.pipeline_config.presets
        if presets:
            # Warm up on the path a map request takes, through the unmerged LoRA.
            self.lora = (LoRAAdapterRequest(name=next(iter(presets))),)


@dataclass
class QwenImageLayeredSamplingParams(QwenImageSamplingParams):
    # num_frames: int = 4
    height: int = 640
    width: int = 640
    prompt: str = " "
    negative_prompt: str = " "

    guidance_scale: float = 4.0
    num_inference_steps: int = 50
    cfg_normalize: bool = True
    use_en_prompt: bool = True

    @classmethod
    def image_request_extra_fields(cls) -> frozenset[str]:
        return super().image_request_extra_fields() | frozenset(
            {"cfg_normalize", "use_en_prompt"}
        )

    @property
    def num_samples_per_request(self) -> int:
        return self.num_frames

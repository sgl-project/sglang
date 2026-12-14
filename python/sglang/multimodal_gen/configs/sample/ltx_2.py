import dataclasses
import math
from dataclasses import field
from typing import Any

from sglang.multimodal_gen.configs.sample.sampling_params import (
    MediaFieldSpec,
    SamplingParams,
)


@dataclasses.dataclass
class LTX2SamplingParams(SamplingParams):
    """Sampling parameters for LTX-2."""

    # Match the reference defaults used by ltx-pipelines (one-stage).
    # See: LTX-2/packages/ltx-pipelines/src/ltx_pipelines/utils/constants.py
    seed: int = 10
    generator_device: str = "cpu"

    # Video parameters
    height: int = 512
    width: int = 768
    num_frames: int = 121
    fps: int = 24

    # Audio specific
    generate_audio: bool = True
    use_diffusion_decoder: bool = False

    # IC-LoRA reference conditioning (one-stage pipeline). Each path is a video,
    # or an image used as a one-frame reference. The references are VAE-encoded
    # at (height, width) / reference_downscale_factor and appended as clean
    # tokens (timestep 0) after the target tokens; they are dropped before
    # decoding. reference_downscale_factor is one int for every reference or a
    # list with one per reference; None reads the active LoRA's safetensors
    # metadata (`reference_downscale_factor`), else uses 1.
    reference_video_path: str | list[str] | None = None
    reference_downscale_factor: int | list[int] | None = None
    # Turn off audio<->video cross-attention, e.g. for IC-LoRAs trained video-only.
    isolate_modalities: bool = False

    # Denoising parameters
    guidance_scale: float = 4.0
    num_inference_steps: int = 40

    # Match ltx-pipelines default negative prompt (covers video + audio artifacts).
    negative_prompt: str = (
        "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
        "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
        "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
        "wrong hand count, artifacts around text, inconsistent perspective, camera shake, incorrect depth of "
        "field, background too sharp, background clutter, distracting reflections, harsh shadows, inconsistent "
        "lighting direction, color banding, cartoonish rendering, 3D CGI look, unrealistic materials, uncanny "
        "valley effect, incorrect ethnicity, wrong gender, exaggerated expressions, wrong gaze direction, "
        "mismatched lip sync, silent or muted audio, distorted voice, robotic voice, echo, background noise, "
        "off-sync audio, incorrect dialogue, added dialogue, repetitive speech, jittery movement, awkward "
        "pauses, incorrect timing, unnatural transitions, inconsistent framing, tilted camera, flat lighting, "
        "inconsistent tone, cinematic oversaturation, stylized filters, or AI artifacts."
    )

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset(
            {
                "use_diffusion_decoder",
                "reference_video_path",
                "reference_downscale_factor",
                "isolate_modalities",
            }
        )

    @classmethod
    def request_media_fields(cls) -> dict[str, MediaFieldSpec]:
        return {
            **super().request_media_fields(),
            "reference_video_path": MediaFieldSpec(localize=True),
        }

    def _validate(self) -> None:
        super()._validate()
        if not isinstance(self.generate_audio, bool):
            raise ValueError("generate_audio must be a boolean")
        if not self.generate_audio:
            raise ValueError("LTX-2 always generates synchronized audio")
        if not isinstance(self.isolate_modalities, bool):
            raise ValueError("isolate_modalities must be a boolean")
        if self.reference_video_path is not None:
            if isinstance(self.reference_video_path, tuple):
                self.reference_video_path = list(self.reference_video_path)
            paths = (
                self.reference_video_path
                if isinstance(self.reference_video_path, list)
                else [self.reference_video_path]
            )
            if not paths or any(not isinstance(p, str) or not p for p in paths):
                raise ValueError(
                    "reference_video_path must be a non-empty string or list of non-empty strings, "
                    f"got {self.reference_video_path!r}"
                )
        if self.reference_downscale_factor is not None:
            if isinstance(self.reference_downscale_factor, tuple):
                self.reference_downscale_factor = list(self.reference_downscale_factor)
            factors = (
                self.reference_downscale_factor
                if isinstance(self.reference_downscale_factor, list)
                else [self.reference_downscale_factor]
            )
            if not factors or any(
                isinstance(f, bool) or not isinstance(f, int) or f < 1
                for f in factors
            ):
                raise ValueError(
                    "reference_downscale_factor must be a positive int or list of positive ints, "
                    f"got {self.reference_downscale_factor!r}"
                )

    def prepare_synthetic_warmup_request_for_queue(
        self, req: Any, server_args: Any
    ) -> None:
        # BCG must capture the same CFG/STG/modality branches and LoRA phase
        # strengths as real requests, including LTX-2.3 and HQ overrides.
        self.apply_request_extra(req)


@dataclasses.dataclass
class LTX23SamplingParams(LTX2SamplingParams):
    """Sampling parameters matching official LTX-2.3 one-stage defaults."""

    seed: int = 42
    generator_device: str = "cuda"
    guidance_scale: float = 3.0
    num_inference_steps: int = 30

    video_cfg_scale: float = 3.0
    video_stg_scale: float = 1.0
    video_rescale_scale: float = 0.7
    video_modality_scale: float = 3.0
    video_skip_step: int = 0
    video_stg_blocks: list[int] = field(default_factory=lambda: [28])

    audio_cfg_scale: float = 7.0
    audio_stg_scale: float = 1.0
    audio_rescale_scale: float = 0.7
    audio_modality_scale: float = 3.0
    audio_skip_step: int = 0
    audio_stg_blocks: list[int] = field(default_factory=lambda: [28])
    skip_v2a_cross_attn_for_video_gt: bool = False

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return super().video_request_extra_fields() | frozenset(
            {
                "audio_cfg_scale",
                "audio_modality_scale",
                "audio_rescale_scale",
                "audio_skip_step",
                "audio_stg_blocks",
                "audio_stg_scale",
                "video_cfg_scale",
                "video_modality_scale",
                "video_rescale_scale",
                "video_skip_step",
                "video_stg_blocks",
                "video_stg_scale",
            }
        )

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        # RL rollout uses the official CFG path (guidance_scale=1, no guider).
        if self.rollout:
            return extra
        extra["ltx2_stage1_guider_params"] = {
            "video_cfg_scale": self.video_cfg_scale,
            "video_stg_scale": self.video_stg_scale,
            "video_rescale_scale": self.video_rescale_scale,
            "video_modality_scale": self.video_modality_scale,
            "video_skip_step": self.video_skip_step,
            "video_stg_blocks": self.video_stg_blocks,
            "audio_cfg_scale": self.audio_cfg_scale,
            "audio_stg_scale": self.audio_stg_scale,
            "audio_rescale_scale": self.audio_rescale_scale,
            "audio_modality_scale": self.audio_modality_scale,
            "audio_skip_step": self.audio_skip_step,
            "audio_stg_blocks": self.audio_stg_blocks,
        }
        if self.skip_v2a_cross_attn_for_video_gt:
            extra["ltx2_skip_v2a_cross_attn_for_video_gt"] = True
        return extra

    def _validate(self) -> None:
        super()._validate()
        for field_name, value in (
            ("video_skip_step", self.video_skip_step),
            ("audio_skip_step", self.audio_skip_step),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative int, got {value!r}"
                )
        for field_name, blocks in (
            ("video_stg_blocks", self.video_stg_blocks),
            ("audio_stg_blocks", self.audio_stg_blocks),
        ):
            if not isinstance(blocks, (list, tuple)) or any(
                isinstance(idx, bool) or not isinstance(idx, int) or idx < 0
                for idx in blocks
            ):
                raise ValueError(
                    f"{field_name} must be a list of non-negative ints, got {blocks!r}"
                )


@dataclasses.dataclass
class LTX23HQSamplingParams(LTX23SamplingParams):
    """Sampling parameters matching official LTX-2.3 HQ two-stage defaults."""

    height: int = 1088
    width: int = 1920
    num_inference_steps: int = 15
    distilled_lora_strength_stage_1: float = 0.25
    distilled_lora_strength_stage_2: float = 0.5

    video_cfg_scale: float = 3.0
    video_stg_scale: float = 0.0
    video_rescale_scale: float = 0.45
    video_modality_scale: float = 3.0
    video_skip_step: int = 0
    video_stg_blocks: list[int] = field(default_factory=list)

    audio_cfg_scale: float = 7.0
    audio_stg_scale: float = 0.0
    audio_rescale_scale: float = 1.0
    audio_modality_scale: float = 3.0
    audio_skip_step: int = 0
    audio_stg_blocks: list[int] = field(default_factory=list)

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return super().video_request_extra_fields() | frozenset(
            {
                "distilled_lora_strength_stage_1",
                "distilled_lora_strength_stage_2",
            }
        )

    def _validate(self) -> None:
        super()._validate()
        for field_name, value in (
            ("distilled_lora_strength_stage_1", self.distilled_lora_strength_stage_1),
            ("distilled_lora_strength_stage_2", self.distilled_lora_strength_stage_2),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"{field_name} must be a finite number, got {value!r}")

    def build_request_extra(self) -> dict[str, Any]:
        extra = super().build_request_extra()
        extra["ltx2_distilled_lora_strength_stage_1"] = float(
            self.distilled_lora_strength_stage_1
        )
        extra["ltx2_distilled_lora_strength_stage_2"] = float(
            self.distilled_lora_strength_stage_2
        )
        return extra

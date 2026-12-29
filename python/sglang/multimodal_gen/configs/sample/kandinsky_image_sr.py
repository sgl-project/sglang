"""Request options for prompt-free Kandinsky ImageSR 2.0."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from PIL import ExifTags, Image

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import DataType

CREATIVITY_TIMESTEPS = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
DEFAULT_CREATIVITY = 4
TIMESTEP_TOLERANCE = 1e-6
BAKED_TIMESTEPS = tuple(sorted({0.01, 0.02}.union(*CREATIVITY_TIMESTEPS.values())))


@dataclass
class KandinskyImageSRSamplingParams(SamplingParams):
    data_type: DataType = DataType.IMAGE
    negative_prompt: str = ""
    num_inference_steps: int = 1
    upscale_factor: int = 4
    creativity: int | None = None
    one_step_t: float | None = None

    prompt_optional: ClassVar[bool] = True
    supports_warmup_lightening: ClassVar[bool] = False

    @classmethod
    def image_request_extra_fields(cls) -> frozenset[str]:
        return frozenset({"upscale_factor", "creativity", "one_step_t"})

    @classmethod
    def default_image_output_format(cls) -> str:
        return "png"

    def should_use_classifier_free_guidance(self) -> bool:
        return False

    def prepare_synthetic_warmup_request_for_queue(
        self, req: Any, server_args: Any
    ) -> None:
        """Derive synthetic warmup geometry from the warmup image itself."""
        del server_args
        req.height = req.width = None
        req.num_inference_steps = 1

    def _validate(self) -> None:
        super()._validate()
        self.validate_sr_options()

    def validate_sr_options(self) -> None:
        """Enforce the single-image, single-step checkpoint contract."""
        if (
            type(self.upscale_factor) is not int
            or self.upscale_factor not in CREATIVITY_TIMESTEPS
        ):
            raise ValueError("upscale_factor must be one of 1, 2 or 4")
        if self.creativity is not None:
            if self.one_step_t is not None:
                raise ValueError("one_step_t and creativity are mutually exclusive")
            if type(self.creativity) is not int or not 0 <= self.creativity <= 8:
                raise ValueError("creativity must be an integer from 0 to 8")
        if self.one_step_t is not None and (
            type(self.one_step_t) not in (int, float)
            or not any(
                abs(self.one_step_t - t) <= TIMESTEP_TOLERANCE for t in BAKED_TIMESTEPS
            )
        ):
            raise ValueError(
                "one_step_t must match a baked ImageSR timestep within 1e-6"
            )
        if type(self.num_inference_steps) is not int or self.num_inference_steps != 1:
            raise ValueError("Kandinsky ImageSR requires num_inference_steps=1")
        if (
            type(self.num_outputs_per_prompt) is not int
            or self.num_outputs_per_prompt != 1
        ):
            raise ValueError("Kandinsky ImageSR requires exactly one output (n=1)")
        if self.num_frames != 1:
            raise ValueError("Kandinsky ImageSR requires exactly one image frame")
        if self.enable_upscaling:
            raise ValueError(
                "Kandinsky ImageSR uses upscale_factor; disable enable_upscaling"
            )

    def source_image_path(self) -> str:
        """Resolve the one input without downloading or opening it."""
        source = self.image_path
        if isinstance(source, (list, tuple)) and len(source) == 1:
            source = source[0]
        if not isinstance(source, str) or not source:
            raise ValueError("Kandinsky ImageSR requires exactly one image_path")
        return source

    def validate_output_size(self, source_height: int, source_width: int) -> None:
        """Check explicit dimensions against the orientation-corrected image."""
        height = source_height * self.upscale_factor
        width = source_width * self.upscale_factor
        if self.height not in (None, height) or self.width not in (None, width):
            raise ValueError(
                f"Kandinsky ImageSR output is {width}x{height} for this image "
                f"and upscale_factor={self.upscale_factor}; requested dimensions must match"
            )

    def _validate_with_pipeline_config(self, pipeline_config: PipelineConfig) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        self.validate_sr_options()
        source = self.source_image_path()
        if self.height is not None or self.width is not None:
            self._validate_local_size(source)

    def _validate_local_size(self, source: str) -> None:
        try:
            is_file = Path(source).is_file()
        except OSError:
            return
        if not is_file:
            return
        try:
            with Image.open(source) as image:
                width, height = image.size
                if image.getexif().get(ExifTags.Base.Orientation) in (5, 6, 7, 8):
                    width, height = height, width
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Kandinsky ImageSR received an invalid image") from exc
        self.validate_output_size(height, width)

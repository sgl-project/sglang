# SPDX-License-Identifier: Apache-2.0
import math
from dataclasses import dataclass
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.sample.sampling_params import (
    MediaFieldSpec,
    SamplingParams,
)
from sglang.multimodal_gen.configs.utils import optional_positive_finite_float

# 1088 rather than 1080: the VAE stride forces multiples of 16.
MAGI2_RESOLUTIONS = [(1920, 1088), (896, 512)]

MAGI2_CLIP_SECONDS = 10.0

# (63 - 1) * 4 + 1, from a causal decoder over 63 refiner latent frames.
MAGI2_NUM_FRAMES = 249

MAGI2_PREVIEW_FPS = 12.5
MAGI2_REFINER_FPS = 25

AUDIO_LATENT_FPS = 25.0
AUDIO_TIME_COMPRESSION = 8

MAGI2_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, "
    "works, paintings, images, static, overall gray, worst quality, low "
    "quality, JPEG compression residue, ugly, incomplete, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen "
    "limbs, fused fingers, still picture, messy background, three legs, many "
    "people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, "
    "hiss, hum, buzz, crackle, static, compression artifacts, MP3 artifacts, "
    "digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, "
    "shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, "
    "over-compressed, abrupt cut, jarring transition, sudden silence, looping "
    "artifact, music, instrumental, sirens, alarms, crowd noise, unrelated "
    "sound effects, chaotic, disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, "
    "mechanical, monotone, flat intonation, undynamic, boring, reading from a "
    "script, AI voice, synthetic, text-to-speech, TTS, insincere, fake "
    "emotion, exaggerated, overly dramatic, melodramatic, cheesy, cringey, "
    "hesitant, unconfident, tired, weak voice, stuttering, stammering, "
    "mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal "
    "fry, creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy "
    "breathing, audible inhales, plosives, p-pops, coughing, clearing throat, "
    "sneezing, speaking too fast, rushed, speaking too slow, dragged out, "
    "unnatural pauses, awkward silence, choppy, disconnected, multiple "
    "speakers, two voices, background talking, out of tune, off-key, autotune "
    "artifacts"
)


@dataclass
class Magi2SamplingParams(SamplingParams):
    """Request parameters for MAGI-2-preview; defaults are the shipped two-stage
    1080p tier (896x512 preview, 1920x1088 refiner)."""

    _default_width: ClassVar[int | None] = 1920
    _default_height: ClassVar[int | None] = 1088
    # Fixed-length clips at two fixed sizes: a halved probe fails _validate.
    supports_warmup_lightening: ClassVar[bool] = False

    negative_prompt: str = MAGI2_NEGATIVE_PROMPT

    num_inference_steps: int = 100
    refiner_num_inference_steps: int = 5

    preview_width: int = 896
    preview_height: int = 512

    num_frames: int = MAGI2_NUM_FRAMES
    fps: int = MAGI2_REFINER_FPS

    guidance_scale: float = 5.0
    audio_guidance_scale: float = 7.0
    refiner_guidance_scale: float = 2.0
    refiner_audio_guidance_scale: float = 5.0

    use_skimmed_guidance: bool = False
    skimmed_guidance_scale: float = 3.0

    generate_audio: bool = True

    def __post_init__(self) -> None:
        self.adjust_frames = False  # clip length is fixed by the model
        if self.supported_resolutions is None:
            self.supported_resolutions = list(MAGI2_RESOLUTIONS)
        super().__post_init__()

    def _adjust(self, server_args: Any) -> None:
        explicit = getattr(self, "_explicit_fields", None) or set()
        if not getattr(
            server_args.pipeline_config, "enable_refiner", True
        ) and not explicit & {"width", "height"}:
            self.width = self.preview_width
            self.height = self.preview_height
        super()._adjust(server_args)

    def _validate(self) -> None:
        super()._validate()

        if (self.width, self.height) not in MAGI2_RESOLUTIONS:
            raise ValueError(
                f"MAGI-2 supports {MAGI2_RESOLUTIONS}, got {self.width}x{self.height}"
            )

        if (self.preview_width, self.preview_height) not in MAGI2_RESOLUTIONS:
            raise ValueError(
                f"preview_width/preview_height must be one of {MAGI2_RESOLUTIONS}; "
                f"got {self.preview_width}x{self.preview_height}"
            )

        if (self.num_frames, self.fps) != (MAGI2_NUM_FRAMES, MAGI2_REFINER_FPS):
            raise ValueError(
                f"MAGI-2 only supports {MAGI2_NUM_FRAMES} frames at {MAGI2_REFINER_FPS} fps; "
                f"got num_frames={self.num_frames}, fps={self.fps}"
            )

        if self.num_inference_steps is not None and self.num_inference_steps < 1:
            raise ValueError("num_inference_steps must be >= 1")
        if self.refiner_num_inference_steps < 1:
            raise ValueError("refiner_num_inference_steps must be >= 1")
        if not isinstance(self.generate_audio, bool):
            raise ValueError("generate_audio must be a boolean")

        for name in ("attention_backend_override", "skip_softmax_params"):
            if getattr(self, name, None) is not None:
                raise ValueError(
                    f"MAGI-2 does not support per-request {name}; set it to None"
                )

    def _validate_with_pipeline_config(self, pipeline_config) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        if not getattr(pipeline_config, "enable_refiner", True) and (
            self.width,
            self.height,
        ) != (self.preview_width, self.preview_height):
            raise ValueError(
                f"This server runs MAGI-2 in preview-only mode and can only deliver "
                f"{self.preview_width}x{self.preview_height}; "
                f"got {self.width}x{self.height}"
            )

    def prepare_synthetic_warmup_request_for_queue(
        self, req: Any, server_args: Any
    ) -> None:
        if server_args.warmup_resolutions is not None:
            return
        req.width, req.height = self._default_width, self._default_height
        if server_args.warmup_num_frames is not None:
            return
        req.num_frames = MAGI2_NUM_FRAMES

    def expand_video_request_outputs_for_queue(self, req: Any) -> list[Any]:
        from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
            expand_request_outputs,
        )

        return expand_request_outputs(req)

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset(
            {
                "audio_guidance_scale",
                "generate_audio",
                "preview_height",
                "preview_width",
                "refiner_audio_guidance_scale",
                "refiner_guidance_scale",
                "refiner_num_inference_steps",
                "skimmed_guidance_scale",
                "use_skimmed_guidance",
            }
        )

    @classmethod
    def lower_video_request_kwargs(
        cls,
        request: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        # The video API synthesizes num_frames as fps * seconds from its own 24fps
        # 4s defaults, which a fixed-length 10s model rejects. Drop both unless the
        # caller set them, so this type's 249 @ 25 applies.
        kwargs = dict(kwargs)
        if request.fps is None:
            kwargs.pop("fps", None)
        if request.num_frames is None:
            kwargs.pop("num_frames", None)
        return kwargs


# The refiner uses a padded 1088-row canvas internally.
MAGI2_REFINED_SIZE = (1920, 1080)

# Native MAGI-2 presets are VAE-aligned buckets, not literal short-edge sizes.
MAGI2_BASE_SIZES = {
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "1080p": {"16:9": MAGI2_REFINED_SIZE},
}


def base_tail_frames(fps: float) -> int:
    """The causal VAE decodes 4n+1 frames. Only 25 fps repeats the last one."""
    if fps not in (25, 12.5):
        raise ValueError("MAGI-2 Base supports 25 or 12.5 fps")
    return int(fps == 25)


def base_decoded_frames(num_frames: int, fps: float) -> int:
    tail = base_tail_frames(fps)
    if num_frames <= tail or (num_frames - tail - 1) % 4:
        raise ValueError(f"MAGI-2 expects 4n+{1 + tail} frames at {fps:g} fps")
    return num_frames - tail


def _base_target(target: dict[str, Any] | None) -> dict[str, Any]:
    if target is None:
        return {}
    if not isinstance(target, dict):
        raise ValueError("MAGI-2 target must be a JSON object")
    for key, value in target.items():
        if key not in ("resolution", "aspect_ratio", "fps", "duration_seconds"):
            raise ValueError(f"Unknown MAGI-2 target field: {key}")
        if value is None:
            raise ValueError(f"target.{key} cannot be null")
    return target


@dataclass
class Magi2BaseSamplingParams(SamplingParams):
    """MAGI-2 Base defaults to a two-second clip at either output rate.

    target accepts resolution, aspect_ratio, fps and duration_seconds.
    num_frames counts delivered frames: 4n+2 at 25 fps, 4n+1 at
    12.5 fps. A ten-second clip therefore takes 250 or 125 frames.
    """

    _default_width: ClassVar[int] = 1280
    _default_height: ClassVar[int] = 720
    supports_warmup_lightening: ClassVar[bool] = False
    resolutions: ClassVar[tuple] = tuple(
        size for sizes in MAGI2_BASE_SIZES.values() for size in sizes.values()
    )
    target: dict[str, Any] | None = None
    num_frames: int | None = None
    fps: int = 25
    num_inference_steps: int = 16
    generate_audio: bool = True
    negative_prompt: str = ""
    magi2_chunk_count: int = 1
    reference_groups: list[dict[str, str]] | str | None = None
    refiner_num_inference_steps: ClassVar[int] = (
        Magi2SamplingParams.refiner_num_inference_steps
    )
    refiner_guidance_scale: ClassVar[float] = Magi2SamplingParams.refiner_guidance_scale
    refiner_audio_guidance_scale: ClassVar[float] = (
        Magi2SamplingParams.refiner_audio_guidance_scale
    )

    def __post_init__(self):
        self.adjust_frames = False
        target = _base_target(self.target)
        # During the framework's second initialization only explicit values
        # constrain the target. Other fields still hold model defaults.
        explicit = getattr(self, "_explicit_fields", None)

        def supplied(name):
            return explicit is None or name in explicit

        if "resolution" in target or "aspect_ratio" in target:
            tier = target.get("resolution", "720p")
            if isinstance(tier, int):
                tier = f"{tier}p"
            ratio = target.get("aspect_ratio", "16:9")
            try:
                size = MAGI2_BASE_SIZES[tier][ratio]
            except (KeyError, TypeError):
                raise ValueError(f"Unsupported MAGI-2 size: {tier} {ratio}") from None
            for field, value in zip(("width", "height"), size):
                if supplied(field) and getattr(self, field) not in (None, value):
                    raise ValueError(f"{field} conflicts with {tier} {ratio}")
                setattr(self, field, value)

        fps = self._target_fps
        base_tail_frames(fps)
        if "fps" in target and "fps" in (explicit or ()) and self.fps != fps:
            raise ValueError("fps conflicts with target.fps")
        seconds = optional_positive_finite_float(
            target.get("duration_seconds"), "target.duration_seconds"
        )
        if seconds is not None:
            frames = self._aligned_frames(seconds * fps, fps)
            if supplied("num_frames") and self.num_frames not in (None, frames):
                raise ValueError("num_frames conflicts with target.duration_seconds")
            self.num_frames = frames
        elif self.num_frames is None or not supplied("num_frames"):
            self.num_frames = int(2 * fps)
        super().__post_init__()

    def _validate(self):
        super()._validate()
        if self.fps != 25:
            raise ValueError("Use target.fps to select the MAGI-2 Base frame rate")
        if (self.width, self.height) == MAGI2_REFINED_SIZE and self._target_fps != 25:
            raise ValueError("MAGI-2 1080p output requires 25 fps")
        base_decoded_frames(self.num_frames, self._target_fps)
        if (self.width, self.height) not in self.resolutions:
            raise ValueError(f"MAGI-2 expects one of {self.resolutions}")
        if self.num_inference_steps < 1:
            raise ValueError("MAGI-2 needs at least one Euler step")
        if self.guidance_scale != 1 or self.negative_prompt:
            raise ValueError("MAGI-2 does not use classifier-free guidance")
        frames = (base_decoded_frames(self.num_frames, self._target_fps) - 1) // 4 + 1
        count = self.magi2_chunk_count
        if type(count) is not int or not 1 <= count <= max(1, (frames + 1) // 2):
            raise ValueError(
                f"Invalid magi2_chunk_count={count!r} for {frames} latent frames"
            )
        if count > 1:
            from sglang.multimodal_gen.runtime.platforms import current_platform

            if not current_platform.is_npu():
                raise ValueError("magi2_chunk_count > 1 is only supported on Ascend")
        if count > 1 and self.quality != "high":
            raise ValueError(
                "MAGI-2 chunking changes temporal context and requires quality=high"
            )
        if self.video_path or self.audio_path:
            raise ValueError(
                "Use reference_groups to specify MAGI-2 video and audio references"
            )
        if isinstance(self.image_path, list) and len(self.image_path) != 1:
            raise ValueError(
                "MAGI-2 accepts one first frame. Use reference_groups for multiple images"
            )
        if self.num_outputs_per_prompt < 1:
            raise ValueError("MAGI-2 requires at least one video output")
        if not self.generate_audio:
            raise ValueError("MAGI-2 always generates synchronized audio")

    @staticmethod
    def _npu_dit_quantization(server_args) -> str | None:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if not current_platform.is_npu():
            return None
        return (
            server_args.component_quantizations.get("transformer")
            or server_args.quantization
        )

    def _adjust(self, server_args: Any) -> None:
        quantization = self._npu_dit_quantization(server_args)
        if quantization is not None and self.quality != "high":
            raise ValueError(
                f"MAGI-2 on Ascend with {quantization} DiT weights requires "
                f"quality='high', got {self.quality!r}. Use BF16 for stricter quality."
            )
        super()._adjust(server_args)
        refine = (self.width, self.height) == MAGI2_REFINED_SIZE
        if refine and not server_args.component_paths.get("transformer_2"):
            raise ValueError(
                "MAGI-2 1080p requires --component-paths.transformer_2 "
                "pointing to the MAGI-2-preview refiner directory"
            )

    @staticmethod
    def _quantized_tier() -> str | None:
        from sglang.multimodal_gen import envs
        from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
            resolve_magi2_base_tier,
        )

        tier = resolve_magi2_base_tier(envs.SGLANG_MAGI2_BASE_TIER)
        return tier.name if tier is not None and tier.quantizes_weights else None

    def _validate_with_pipeline_config(self, pipeline_config) -> None:
        super()._validate_with_pipeline_config(pipeline_config)
        # A quantized tier releases the BF16 weights, so no stricter level can run.
        tier = self._quantized_tier()
        if tier is not None and self.quality != "high":
            raise ValueError(
                f"SGLANG_MAGI2_BASE_TIER={tier} serves quantized weights and needs "
                f"quality='high', got {self.quality!r}. Unset the tier to serve BF16."
            )

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset({"target", "reference_groups", "magi2_chunk_count"})

    @classmethod
    def request_media_fields(cls) -> dict[str, MediaFieldSpec]:
        return {
            **super().request_media_fields(),
            "image_path": MediaFieldSpec(localize=True),
            "reference_groups": MediaFieldSpec(
                keys=frozenset({"image_path", "video_path", "audio_path"}),
                localize=True,
            ),
        }

    @property
    def _target_fps(self):
        return (self.target or {}).get("fps", 25)

    def prepare_video_request_for_queue(self, req):
        super().prepare_video_request_for_queue(req)
        if req.reference_groups:
            from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
                base_media,
            )

            base_media.parse_groups(req.reference_groups)
        # The shared sampling schema accepts only integer fps. Resolve the
        # model rate before both temporal conditioning and output encoding.
        req.fps = self._target_fps

    def expand_video_request_outputs_for_queue(self, req: Any) -> list[Any]:
        from sglang.multimodal_gen.runtime.pipelines_core.request_utils import (
            expand_request_outputs,
        )

        return expand_request_outputs(req)

    def prepare_synthetic_warmup_request_for_queue(self, req, server_args):
        self.prepare_video_request_for_queue(req)
        if (
            self._quantized_tier() is not None
            or self._npu_dit_quantization(server_args) is not None
        ):
            self.quality = "high"
        # The server caps video probes at an arbitrary frame count. Restore
        # the causal decoder's frame grid even when the request skips _adjust.
        if server_args.warmup_num_frames is None:
            req.num_frames = self._aligned_frames(req.num_frames, req.fps)

    @staticmethod
    def _aligned_frames(frames: float, fps: float) -> int:
        first = 1 + base_tail_frames(fps)
        if not math.isfinite(frames):
            raise ValueError("MAGI-2 duration produces a non-finite frame count")
        if math.isclose(frames, round(frames), rel_tol=0, abs_tol=1e-6):
            frames = round(frames)
        return first + 4 * max(0, math.ceil((frames - first) / 4))

    @classmethod
    def lower_video_request_kwargs(cls, request, kwargs):
        kwargs = dict(kwargs)
        # Ignore synthetic HTTP defaults. An explicit frame count still
        # takes precedence over the legacy seconds field.
        if request.fps is None:
            kwargs.pop("fps", None)
        if request.num_frames is None:
            kwargs.pop("num_frames", None)
            if "seconds" in request.model_fields_set and request.seconds is not None:
                if request.seconds <= 0:
                    raise ValueError("MAGI-2 requires a positive duration")
                target = _base_target(kwargs.get("target"))
                if target.get("duration_seconds", request.seconds) != request.seconds:
                    raise ValueError("seconds conflicts with target.duration_seconds")
                kwargs["target"] = {**target, "duration_seconds": request.seconds}
        return kwargs

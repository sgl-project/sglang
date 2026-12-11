# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
import argparse
import dataclasses
import json
import math
import os
import os.path
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

import msgspec

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.post_training import RLRolloutArgs
from sglang.multimodal_gen.configs.sample.lora import (
    LoRAAdapterRequest,
    normalize_request_lora,
)
from sglang.multimodal_gen.configs.task_type import DataType, ModelTaskType
from sglang.multimodal_gen.configs.utils import expand_path_fields
from sglang.multimodal_gen.runtime.utils.argparse import StoreBoolean
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


def generate_request_id() -> str:
    return str(uuid.uuid4())


class MediaFieldSpec(msgspec.Struct, frozen=True):
    """Admission and localization contract for a client-supplied media field."""

    keys: frozenset[str] | None = None
    localize: bool = False


_DEFAULT_REQUEST_MEDIA_FIELDS: dict[str, MediaFieldSpec] = {
    "image_path": MediaFieldSpec(),
    "video_path": MediaFieldSpec(),
    "audio_path": MediaFieldSpec(),
    "pose_video_path": MediaFieldSpec(),
    "reference_images": MediaFieldSpec(),
    "control_path": MediaFieldSpec(),
    "condition_inputs": MediaFieldSpec(
        keys=frozenset({"camera_path", "intrinsics_path"})
    ),
}


# Request-level quality levels, ordered from the strictest numerical contract to
# the broadest optimization set; each level includes the fast paths of the ones
# before it:
# - "exact": bit-identical to the reference path in the same environment
# - "lossless": the same math; fast paths may change rounding order or position
# - "high": may also change what is computed (precision, sparsity, reuse)
QUALITY_LEVELS: tuple[str, ...] = ("exact", "lossless", "high")
# "extra-high" is the pre-rename name of "lossless"
QUALITY_ALIASES: dict[str, str] = {"extra-high": "lossless"}
# libx264 presets, fastest first: each spends more encode time for a smaller
# file at the same CRF.
X264_PRESETS: tuple[str, ...] = (
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
    "placebo",
)
# RIFE multiplies the frame count by 2**exp and recurses forever for exp < 1.
# The upper bound (16x) is arbitrary; each step doubles RIFE calls and frames.
MIN_FRAME_INTERPOLATION_EXP = 1
MAX_FRAME_INTERPOLATION_EXP = 4


def validate_frame_interpolation_exp(exp: int) -> None:
    if (
        isinstance(exp, bool)
        or not isinstance(exp, int)
        or not MIN_FRAME_INTERPOLATION_EXP <= exp <= MAX_FRAME_INTERPOLATION_EXP
    ):
        raise ValueError(
            "frame_interpolation_exp must be an int in "
            f"[{MIN_FRAME_INTERPOLATION_EXP}, {MAX_FRAME_INTERPOLATION_EXP}], "
            f"got {exp!r}"
        )


@dataclass(frozen=True)
class SkipSoftmaxParams:
    """Validated request-scoped BLASST/Skip-Softmax controls."""

    threshold_scale_factor: float
    start_step: int = 0


def resolve_skip_softmax_params(
    params: dict[str, Any] | None,
) -> SkipSoftmaxParams | None:
    if params is None:
        return None
    if not isinstance(params, dict):
        raise ValueError(f"skip_softmax_params must be a dict, got {params!r}")

    valid_keys = {"threshold_scale_factor", "start_step"}
    unknown = sorted(set(params) - valid_keys)
    if unknown:
        raise ValueError(
            f"Unknown skip_softmax_params keys: {unknown}. "
            f"Valid keys: {sorted(valid_keys)}."
        )
    if "threshold_scale_factor" not in params:
        raise ValueError("skip_softmax_params requires 'threshold_scale_factor'.")

    threshold = params["threshold_scale_factor"]
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isfinite(float(threshold))
        or float(threshold) <= 0
    ):
        raise ValueError(
            "skip_softmax_params.threshold_scale_factor must be a finite "
            f"positive number, got {threshold!r}"
        )

    start_step = params.get("start_step", 0)
    if (
        isinstance(start_step, bool)
        or not isinstance(start_step, int)
        or start_step < 0
    ):
        raise ValueError(
            "skip_softmax_params.start_step must be a non-negative int, "
            f"got {start_step!r}"
        )
    return SkipSoftmaxParams(float(threshold), start_step)


@dataclass(frozen=True)
class StepPrecision:
    """A request's per-step precision: which steps run high, and what switches.

    On the high-precision steps attention runs ``high_precision_attention``
    (the request's backend when None) and, with ``high_precision_linear``, FP8
    linears dequantize their weights for a 16-bit GEMM; the other steps run
    ``low_precision_attention`` (the request's backend when None).
    """

    first: int
    last: int
    steps: frozenset[int]
    low_precision_attention: str | None
    high_precision_attention: str | None
    high_precision_linear: bool

    def is_high_precision(self, step: int, num_steps: int) -> bool:
        return step < self.first or step >= num_steps - self.last or step in self.steps


def _parse_step_set(spec: Any) -> frozenset[int]:
    """[0, 1, 48] or "0-1,48" -> frozenset({0, 1, 48})."""
    if isinstance(spec, str):
        steps = set()
        for part in filter(None, (p.strip() for p in spec.split(","))):
            low, _, high = part.partition("-")
            steps.update(range(int(low), int(high or low) + 1))
        return frozenset(steps)
    if isinstance(spec, (list, tuple)) and all(
        isinstance(s, int) and not isinstance(s, bool) for s in spec
    ):
        return frozenset(spec)
    raise ValueError(
        "step_precision.high_precision_steps must be {'first': n, 'last': m}, a "
        f"list of step indices or a range string like '0-1,48-49'; got {spec!r}"
    )


def resolve_step_precision(params: dict[str, Any] | None) -> StepPrecision | None:
    if params is None:
        return None
    if not isinstance(params, dict):
        raise ValueError(f"step_precision must be a dict, got {params!r}")
    valid_keys = {
        "high_precision_steps",
        "low_precision_attention",
        "high_precision_attention",
        "high_precision_linear",
    }
    unknown = sorted(set(params) - valid_keys)
    if unknown:
        raise ValueError(
            f"Unknown step_precision keys: {unknown}. Valid keys: {sorted(valid_keys)}."
        )
    spec = params.get("high_precision_steps")
    first = last = 0
    steps = frozenset()
    if isinstance(spec, dict):
        if not spec or set(spec) - {"first", "last"}:
            raise ValueError(
                "step_precision.high_precision_steps takes 'first' and/or 'last'"
            )
        first, last = spec.get("first", 0), spec.get("last", 0)
    else:
        steps = _parse_step_set(spec)
    if any(
        isinstance(n, bool) or not isinstance(n, int) or n < 0
        for n in (first, last, *steps)
    ):
        raise ValueError(
            "step_precision.high_precision_steps holds non-negative step counts "
            f"and indices, got {spec!r}"
        )
    attention = {}
    for key in ("low_precision_attention", "high_precision_attention"):
        name = params.get(key)
        if name is not None and not isinstance(name, str):
            raise ValueError(f"step_precision.{key} must be a backend name")
        attention[key] = name
    linear = params.get("high_precision_linear", False)
    if not isinstance(linear, bool):
        raise ValueError("step_precision.high_precision_linear must be a bool")
    if not linear and not any(attention.values()):
        raise ValueError(
            "step_precision switches nothing: set low_precision_attention, "
            "high_precision_attention or high_precision_linear"
        )
    return StepPrecision(first, last, steps, high_precision_linear=linear, **attention)


def normalize_quality(quality: str) -> str:
    """Return the canonical quality level for ``quality``, resolving aliases."""
    level = QUALITY_ALIASES.get(quality, quality)
    if level not in QUALITY_LEVELS:
        raise ValueError(
            f"quality must be one of {[*QUALITY_LEVELS, *QUALITY_ALIASES]}, "
            f"got {quality!r}"
        )
    return level


def quality_allows(quality: str, tier: str) -> bool:
    """Whether a request at ``quality`` may run a fast path of class ``tier``."""
    return QUALITY_LEVELS.index(quality) >= QUALITY_LEVELS.index(tier)


def _sanitize_filename(name: str, replacement: str = "_", max_length: int = 150) -> str:
    """Create a filesystem- and ffmpeg-friendly filename.

    - Normalize to ASCII (drop accents and unsupported chars)
    - Replace spaces with underscores
    - Replace any char not in [A-Za-z0-9_.-] with replacement
    - Collapse multiple underscores
    - Trim leading/trailing dots/underscores and limit length
    """
    normalized = unicodedata.normalize("NFKD", name)
    ascii_name = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_name = ascii_name.replace(" ", "_")
    ascii_name = re.sub(r"[^A-Za-z0-9._-]", replacement, ascii_name)
    ascii_name = re.sub(r"_+", "_", ascii_name).strip("._")
    if not ascii_name:
        ascii_name = "output"
    if max_length and len(ascii_name) > max_length:
        ascii_name = ascii_name[:max_length]
    return ascii_name


_SEQUENCE_SHARD_PIPELINE_FAMILIES = (
    "wan",
    "helios",
    "joy",
    "cosmos3",
    "hunyuanvideo15",
)


def resolve_sequence_shard(
    pipeline_config: Any, enable_sequence_shard: bool | None
) -> bool:
    """Whether this pipeline shards the sequence dim instead of aligning frames.

    Shared by ``SamplingParams._adjust_visual_fields`` and the synthetic
    warmup builder so warmup requests follow the same frame contract as real
    requests.
    """
    pipeline_name_lower = pipeline_config.__class__.__name__.lower()
    return any(
        family in pipeline_name_lower for family in _SEQUENCE_SHARD_PIPELINE_FAMILIES
    ) and (enable_sequence_shard is None or enable_sequence_shard)


def align_num_frames_for_num_gpus(
    num_frames: int,
    *,
    num_gpus: int,
    vae_config: Any,
    round_down: bool,
) -> int:
    """Align the latent frame count to be divisible by ``num_gpus``."""
    if num_gpus <= 1:
        return num_frames
    use_temporal_scaling_frames = vae_config.use_temporal_scaling_frames
    temporal_scale_factor = vae_config.arch_config.temporal_compression_ratio

    if use_temporal_scaling_frames:
        orig_latent_num_frames = (num_frames - 1) // temporal_scale_factor + 1
    else:
        orig_latent_num_frames = num_frames

    if orig_latent_num_frames % num_gpus == 0:
        return num_frames

    if round_down:
        # Ensure we have at least 1 batch per GPU
        new_latent_num_frames = max(1, (orig_latent_num_frames // num_gpus)) * num_gpus
    else:
        new_latent_num_frames = math.ceil(orig_latent_num_frames / num_gpus) * num_gpus

    if use_temporal_scaling_frames:
        # Convert back to frames, keeping num_frames-1 a multiple of the
        # temporal scale factor
        return (new_latent_num_frames - 1) * temporal_scale_factor + 1
    return new_latent_num_frames


class MissingSidePolicy(Enum):
    """How request-size alignment treats an unset or non-positive side."""

    # Align only when both sides are set and positive.
    KEEP = "keep"
    # Align each set, positive side on its own.
    PER_SIDE = "per_side"
    # Derive an unset side from 16:9 first, as InputValidationStage does, then KEEP.
    FILL_16_9 = "fill_16_9"


def _fill_missing_side_16_9(
    *, width: int | None, height: int | None
) -> tuple[int | None, int | None]:
    if height is None and width is not None:
        return width, width * 720 // 1280
    if width is None and height is not None:
        return height * 1280 // 720, height
    return width, height


def _floor_to_multiple(size: int, multiple: int) -> int:
    return max(multiple, size // multiple * multiple)


def _round_down_request_size(
    *, width: int | None, height: int | None, multiple: int, per_side: bool
) -> tuple[int | None, int | None] | None:
    """Round a request size down to ``multiple``; None leaves it unchanged.

    A non-positive side is never rounded up, so request validation still rejects it.
    """
    if per_side:
        return tuple(
            _floor_to_multiple(size, multiple)
            if size is not None and size > 0
            else size
            for size in (width, height)
        )
    if width is None or height is None or width <= 0 or height <= 0:
        return None
    return _floor_to_multiple(width, multiple), _floor_to_multiple(height, multiple)


# Arbitrary upper bounds; upscaling_scale squares the pixel count.
_FRAME_INTERPOLATION_SCALE_RANGE = (0.25, 4.0)
_MAX_UPSCALING_SCALE = 8


def _check_postprocess_controls(params: "SamplingParams") -> None:
    scale = params.frame_interpolation_scale
    low, high = _FRAME_INTERPOLATION_SCALE_RANGE
    if (
        isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not low <= scale <= high
    ):
        raise ValueError(
            f"frame_interpolation_scale must be in [{low}, {high}], got {scale!r}"
        )
    up = params.upscaling_scale
    if (
        isinstance(up, bool)
        or not isinstance(up, int)
        or not 1 <= up <= _MAX_UPSCALING_SCALE
    ):
        raise ValueError(
            f"upscaling_scale must be an int in [1, {_MAX_UPSCALING_SCALE}], got {up!r}"
        )


@dataclass
class SamplingParams:
    """
    Model-agnostic sampling parameters for generation.

    Dynamic batching compares these fields for compatibility, except fields
    marked with `batch_sig_exclude`.

    New fields in this base class must be shared across model families; legacy
    compatibility fields are not precedent. A model-specific field belongs on
    that model's SamplingParams subclass and, when accepted by an online
    endpoint, must also be declared via ``image_request_extra_fields`` or
    ``video_request_extra_fields``. Do not add model fields here merely to make
    the common API transport accept them.
    """

    data_type: DataType = DataType.VIDEO
    # Included in the dynamic batching signature and retained by replace/pickle.
    task_type: ModelTaskType | str | None = None

    request_id: str | None = field(default=None, metadata={"batch_sig_exclude": True})

    # All fields below are copied from ForwardBatch

    # Image inputs
    # Per-request conditioning input: excluded from the dynamic-batch
    # signature so image-conditioned requests can still group (the grouping
    # gate is supports_batching_image_conditioning()).
    image_path: str | list[str] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    # Audio conditioning stays in the signature: S2V output follows the audio,
    # so two requests with different audio must not share a batch.
    audio_path: str | None = None
    pose_video_path: str | None = None
    num_clip: int | None = None

    # Video inputs (video-to-video conditioning)
    video_path: str | list[str] | None = None

    # Text inputs
    prompt: str | list[str] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    negative_prompt: str = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
    prompt_path: str | None = field(default=None, metadata={"batch_sig_exclude": True})
    output_path: str | None = field(default=None, metadata={"batch_sig_exclude": True})
    output_file_name: str | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    output_quality: str | None = "default"
    output_compression: int | None = None
    # MP4 encode speed; None keeps the server's default preset
    x264_preset: str | None = None
    # Model-owned, request-scoped quality level (see QUALITY_LEVELS).
    #
    # - "exact": the reference path, plus the fast paths that reproduce its
    #   rounding exactly. Output is bit-identical to it in the same
    #   environment; ask for this when a run has to be reproducible or when
    #   bisecting a numerical bug.
    # - "lossless" (default): also mount the fast paths that keep the
    #   reference math and the precision of every operand and accumulator,
    #   and only move where the rounding happens. Output matches the
    #   reference to rounding error rather than bit for bit, by less than the
    #   same path already moves between two legal environments.
    # - "high": also allow model-owned approximate optimizations (lower
    #   precision, sparse computation, feature caching), which need
    #   model-specific quality validation.
    #
    # It intentionally participates in the dynamic-batch signature.
    quality: str = "lossless"
    # Which network decodes the final latents: "full" (the model's VAE) or
    # "light", the lightweight decoder the server loaded with
    # --light-decoder-path. "light" changes the output and is never implied by
    # a quality level; None takes the server's --default-vae-decoder.
    vae_decoder: str | None = None
    # Send a preview every N denoising steps, decoded from the denoised
    # estimate by the light decoder (0: none). Previews leave the output
    # unchanged; the video API serves the latest one while the job runs.
    preview_interval: int = 0

    # Frame interpolation
    enable_frame_interpolation: bool = False
    frame_interpolation_exp: int = 1  # 1=2x, 2=4x
    frame_interpolation_scale: float = 1.0  # RIFE inference scale (0.5 for high-res)
    frame_interpolation_model_path: str | None = (
        None  # local dir or HF repo ID with flownet.pkl (default: elfgum/RIFE-4.22.lite)
    )

    # Upscaling
    enable_upscaling: bool = False
    upscaling_model_path: str | None = (
        None  # local .pth, HF repo ID, or repo_id:filename (default: ai-forever/Real-ESRGAN)
    )
    upscaling_scale: int = 4

    # Batch info
    num_outputs_per_prompt: int = 1
    # Admission only: this request may share a scheduler batch with other requests.
    allow_dynamic_batching: bool | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )
    seed: int | list[int] = field(default=42, metadata={"batch_sig_exclude": True})
    generator_device: str | None = None  # None means use the pipeline/model default

    # Original dimensions (before VAE scaling)
    num_frames: int = 1  # Default for image models
    num_frames_round_down: bool = (
        False  # Whether to round down num_frames if it's not divisible by num_gpus
    )

    # Model-owned records that may appear in Req.extra on the worker wire.
    request_extra_types: ClassVar[tuple[type, ...]] = ()

    # Subclasses can set these to provide model-specific default resolutions.
    # The base __post_init__ will apply them when height/width are not provided.
    _default_height: ClassVar[int | None] = None
    _default_width: ClassVar[int | None] = None
    # Fewest denoising steps the model's schedule accepts. Warmup requests are
    # clamped to it, so a generic 1-step warmup stays a valid request.
    min_num_inference_steps: ClassVar[int] = 1

    # A prompt-free pipeline (e.g. a text-free SR / video-to-video DiT) sets this to
    # ``True`` so the multipart video-generation route does not require ``prompt``.
    prompt_optional: ClassVar[bool] = False
    # False when a smaller frame count or resolution fails this type's validation,
    # so warmup probes keep their shape instead of being halved.
    supports_warmup_lightening: ClassVar[bool] = True

    # A model whose pipeline rejects sizes off its grid names itself here (for the
    # warning) and overrides _request_size_multiple; None means no alignment rule.
    _request_size_model_name: ClassVar[str | None] = None
    _request_size_missing_side: ClassVar[MissingSidePolicy] = MissingSidePolicy.KEEP
    # True aligns in __post_init__ instead of _adjust_visual_fields.
    _request_size_aligned_at_init: ClassVar[bool] = False

    height: int | None = None
    width: int | None = None
    fps: int = 24

    # Resolution validation
    supported_resolutions: list[tuple[int, int]] | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )  # None means all resolutions allowed

    # Denoising parameters
    num_inference_steps: int = None
    guidance_scale: float = 1.0
    guidance_scale_2: float = None
    true_cfg_scale: float = None  # for CFG vs guidance distillation (e.g., QwenImage)
    guidance_rescale: float = 0.0
    cfg_normalization: float | bool = 0.0
    boundary_ratio: float | None = None
    # CFG gating (lossy): reuse the cached cond-uncond residual after this
    # fraction of the steps. None = follow the SGLANG_DIFFUSION_CFG_GATE_STEP
    # server default; 1.0 = off for this request.
    cfg_gate_step: float | None = None
    # Refresh the cached CFG residual every N steps after the gate. 0 keeps the
    # original behavior (reuse until invalidation); 1 disables reuse after the
    # gate. Only applies when CFG gating is active.
    cfg_gate_refresh_every: int = 0

    progressive_mode: str = "fullres"
    progressive_levels: int = 1
    progressive_delta: float = 0.01

    # TeaCache parameters
    enable_teacache: bool = False
    teacache_params: Any = (
        None  # TeaCacheParams or WanTeaCacheParams, set by model-specific subclass
    )

    # Cache-DiT (lossy). None = follow the SGLANG_CACHE_DIT_ENABLED server
    # default; True/False = explicit per-request opt-in/out.
    enable_cache_dit: bool | None = None
    # Per-request knob overrides on top of the SGLANG_CACHE_DIT_* defaults.
    # Valid keys: CACHE_DIT_REQUEST_PARAM_KEYS in cache_dit_integration.py.
    cache_dit_params: dict[str, Any] | None = None

    # LoRA adapters for this request (see configs/sample/lora.py). None uses
    # the server's LoRA state; a list replaces it for this request only.
    lora: tuple[LoRAAdapterRequest, ...] | None = None

    # Per-request DiT attention backend ("fa", "torch_sdpa", "sage_attn",
    # "sage_attn_3", "fp8_fa_sm120"; the last three are lossy). Incompatible
    # server settings reject the request; see
    # DenoisingStage._maybe_override_attention_backend.
    attention_backend_override: str | None = None

    # Request-scoped BLASST/Skip-Softmax sparse attention. This is an explicit
    # lossy opt-in; compatible self-attention layers are dispatched through
    # FlashInfer while cross-attention remains on its normal backend.
    skip_softmax_params: dict[str, Any] | None = None

    # Per-step precision for quality="high" (StepPrecision): e.g. the first and
    # last steps on 16-bit attention and the rest on a quantized backend. None
    # takes the model's pipeline_config.high_quality_step_precision.
    step_precision: dict[str, Any] | None = None

    # "fp8": carry the Ulysses all-to-alls of dense 16-bit attention in E4M3,
    # one FP32 scale per token and head (about half the bytes). An explicit
    # lossy opt-in for PCIe and multi-node groups; not with quality="exact".
    ulysses_comm_quantization: str | None = None

    # Spectrum parameters
    enable_spectrum: bool = False
    spectrum_params: Any = None  # SpectrumParams

    # Profiling
    profile: bool = field(default=False, metadata={"batch_sig_exclude": True})
    num_profiled_timesteps: int = field(default=5, metadata={"batch_sig_exclude": True})
    profile_all_stages: bool = field(
        default=False, metadata={"batch_sig_exclude": True}
    )

    # Debugging
    debug: bool = field(default=False, metadata={"batch_sig_exclude": True})
    perf_dump_path: str | None = field(
        default=None, metadata={"batch_sig_exclude": True}
    )

    # Misc
    save_output: bool = True
    return_frames: bool = field(default=False, metadata={"batch_sig_exclude": True})
    rollout: bool = False
    rollout_sde_type: str = "sde"
    rollout_noise_level: float = 0.7
    rollout_log_prob_no_const: bool = False  # exclude constants in rollout logprob
    rollout_debug_mode: bool = (
        False  # return rollout debug tensors (intermediate states)
    )
    return_trajectory_latents: bool = False  # returns all latents for each timestep
    return_trajectory_decoded: bool = False  # returns decoded latents for each timestep
    rollout_return_denoising_env: bool = False  # populate ``denoising_env`` (image/pos/neg kwargs, guidance) for RL replay
    rollout_return_dit_trajectory: bool = False  # per-step noisy latents + final latent + timesteps (RolloutDitTrajectory)
    # 0-indexed denoising-loop step filters; None = all steps.
    rollout_sde_step_indices: list[int] | None = None
    rollout_return_step_indices: list[int] | None = None
    # if True, disallow user params to override subclass-defined protected fields
    no_override_protected_fields: bool = field(
        default=False, metadata={"batch_sig_exclude": True}
    )
    # whether to adjust num_frames for multi-GPU friendly splitting (default: True)
    adjust_frames: bool = True
    # if True, suppress verbose logging for this request
    suppress_logs: bool = field(default=False, metadata={"batch_sig_exclude": True})

    # return output file paths directly to client
    return_file_paths_only: bool = True
    # also return each image's encoded bytes, which are written to disk only when save_output
    return_image_bytes: bool = False
    enable_sequence_shard: bool | None = None
    diffusers_kwargs: dict | None = None
    max_sequence_length: int | None = None
    flow_shift: float | None = None

    condition_inputs: dict[str, Any] = field(default_factory=dict)
    realtime_chunk_size: int | None = None

    def _set_output_file_ext(self):
        # add extension if needed
        output_extensions = (".mp4", ".jpg", ".png", ".webp", ".obj", ".glb", ".json")
        if not any(self.output_file_name.endswith(ext) for ext in output_extensions):
            self.output_file_name = (
                f"{self.output_file_name}.{self.data_type.get_default_extension()}"
            )

    def _set_output_file_name(self):
        if self.output_file_name is None:
            self.output_file_name = f"output_{uuid.uuid4().hex}"
        self.output_file_name = _sanitize_filename(self.output_file_name)
        self._set_output_file_ext()

    def __post_init__(self) -> None:
        assert self.num_frames >= 1

        if self.width is None and self._default_width is not None:
            self.width = self._default_width
        if self.height is None and self._default_height is not None:
            self.height = self._default_height

        # Handle output_quality to output_compression conversion
        if self.output_compression is None and self.output_quality is not None:
            self.output_compression = self._adjust_output_quality(
                self.output_quality, self.data_type
            )

        self._validate()

        # Allow env var to override num_inference_steps (for faster CI testing on AMD)
        env_steps = envs.SGLANG_TEST_NUM_INFERENCE_STEPS
        if env_steps is not None and self.num_inference_steps is not None:
            self.num_inference_steps = env_steps

        if self.enable_spectrum and isinstance(self.spectrum_params, dict):
            from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams

            self.spectrum_params = SpectrumParams(**self.spectrum_params)

        if self.enable_spectrum and self.spectrum_params is None:
            from sglang.multimodal_gen.configs.sample.spectrum import SpectrumParams

            self.spectrum_params = SpectrumParams()

        if self._request_size_aligned_at_init:
            self._align_request_size(pipeline_config=None)

    def build_request_extra(self) -> dict[str, Any]:
        """Return optional request-scoped extras for downstream pipeline stages."""
        extra = {}
        diffusers_kwargs = getattr(self, "diffusers_kwargs", None)
        if diffusers_kwargs:
            extra["diffusers_kwargs"] = diffusers_kwargs
        explicit_fields = getattr(self, "_explicit_fields", None)
        if explicit_fields is not None:
            extra["explicit_fields"] = sorted(explicit_fields)
        return extra

    def apply_request_extra(self, req: Any) -> None:
        """Merge request extras (model specific, e.g., LTX2.3) into an already-created pipeline request."""
        req.extra.update(self.build_request_extra())
        if self.condition_inputs:
            req.condition_inputs.update(self.condition_inputs)
        if self.realtime_chunk_size is not None:
            req.realtime_chunk_size = self.realtime_chunk_size

    @classmethod
    def image_request_extra_fields(cls) -> frozenset[str]:
        """Declare model-owned JSON fields accepted by the image API.

        Every returned name must be an init field on ``cls``. The common
        endpoint resolves the active subclass before reading these fields, so
        model-specific extraction and defaults stay out of the API layer.
        """

        return frozenset()

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        """Declare model-owned JSON or multipart fields accepted by the video API.

        Dataclass-backed names are forwarded to ``cls``. Transport-only aliases
        may also be declared so multipart parsing preserves them, but the
        subclass must consume those aliases in ``lower_video_request_kwargs``.
        """

        return frozenset()

    @classmethod
    def request_media_fields(cls) -> dict[str, MediaFieldSpec]:
        """Declare request fields carrying client-supplied media sources.

        Entry points validate remote URLs, enforce local-media admission, and
        resolve multipart ``upload://`` references using this mapping. Setting
        ``localize=True`` materializes accepted remote/base64 sources into
        request-owned local files before a video job is queued.
        """

        return dict(_DEFAULT_REQUEST_MEDIA_FIELDS)

    @property
    def num_samples_per_request(self) -> int:
        """Number of final samples produced by one expanded scheduler request."""
        return 1

    def should_use_classifier_free_guidance(self) -> bool:
        cfg_scale = (
            self.true_cfg_scale
            if self.true_cfg_scale is not None
            else self.guidance_scale
        )
        return (
            cfg_scale is not None
            and cfg_scale > 1.0
            and self.negative_prompt is not None
        )

    @classmethod
    def default_image_output_format(cls) -> str | None:
        """Return a model-owned default format for the image API, if any."""

        return None

    @classmethod
    def default_image_response_format(cls) -> str | None:
        """Return a model-owned default response format for the image API, if any."""

        return None

    @classmethod
    def default_image_generator_device(cls) -> str | None:
        """Return a model-owned image API generator device when the request omits it."""

        return None

    @classmethod
    def lower_video_request_kwargs(
        cls,
        request: Any,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """Adapt generic video-API kwargs before constructing this params type."""
        del request
        return kwargs

    def prepare_video_request_for_queue(self, req: Any) -> None:
        """Resolve model-specific admission facts before a video job is queued."""
        localize_specs = {
            name: spec
            for name, spec in type(self).request_media_fields().items()
            if spec.localize
        }
        if not localize_specs:
            return
        from sglang.multimodal_gen.runtime.entrypoints.local_media import (
            localize_request_media_fields,
        )

        localize_request_media_fields(self, req, localize_specs)

    def expand_video_request_outputs_for_queue(self, req: Any) -> list[Any] | None:
        """Return per-output requests when a model owns grouped execution.

        ``None`` preserves the default model-native ``num_outputs`` handling.
        Models that need the framework's independent-seed request expansion
        can opt in after their shared pre-queue work has completed.
        """
        del req
        return None

    def prepare_synthetic_warmup_request_for_queue(
        self, req: Any, server_args: Any
    ) -> None:
        """Resolve model-specific facts for one synthetic warmup request."""
        del req
        if self._request_size_model_name is not None:
            # Warmup overwrites the dimensions after _adjust has run.
            self._align_request_size(server_args.pipeline_config)

    def _request_size_multiple(self, pipeline_config: Any) -> int | None:
        """The grid request sizes round down to, or None to leave them as is."""
        del pipeline_config
        return None

    def _align_request_size(self, pipeline_config: Any) -> None:
        multiple = self._request_size_multiple(pipeline_config)
        if multiple is None:
            return
        requested_size = (self.width, self.height)
        if self._request_size_missing_side is MissingSidePolicy.FILL_16_9:
            # Kept even when the size is then left to validation.
            self.width, self.height = _fill_missing_side_16_9(
                width=self.width, height=self.height
            )
        aligned_size = _round_down_request_size(
            width=self.width,
            height=self.height,
            multiple=multiple,
            per_side=self._request_size_missing_side is MissingSidePolicy.PER_SIDE,
        )
        if aligned_size is None:
            return
        self.width, self.height = aligned_size
        if aligned_size != requested_size:
            logger.warning(
                "%s requires dimensions divisible by %s; adjusted requested "
                "resolution from %sx%s to %sx%s",
                self._request_size_model_name,
                multiple,
                *requested_size,
                *aligned_size,
            )

    def request_task(self) -> str | None:
        """Task name that ``--request-time-limit TASK=SECONDS`` matches, or None
        for models without named tasks."""
        return None

    def project_video_queued_job_fields(self, req: Any) -> dict[str, str]:
        """Return model-resolved fields to publish with the queued video job."""
        del req
        return {}

    def validate_video_final_outputs(
        self,
        output_paths: list[str],
        req: Any,
    ) -> dict[str, str]:
        """Validate final files and return truthful completion metadata."""
        del output_paths, req
        return {}

    def cleanup_video_request(self, req: Any) -> None:
        """Release request-scoped resources owned by the model integration."""
        from sglang.multimodal_gen.runtime.entrypoints.local_media import (
            cleanup_request_media_fields,
        )

        cleanup_request_media_fields(req)

    def refresh_request_extra_after_output_expansion(self, req: Any) -> None:
        """Refresh request identity after assigning a per-output seed."""
        del req

    def _adjust_output_quality(self, output_quality: str, data_type: DataType) -> int:
        """Convert output_quality string to compression level."""
        if data_type == DataType.ACTION:
            return 0
        output_quality_mapper = {"maximum": 100, "high": 90, "medium": 55, "low": 35}
        if output_quality == "default":
            return 50 if data_type == DataType.VIDEO else 75
        if output_quality not in output_quality_mapper:
            valid = list(output_quality_mapper.keys()) + ["default"]
            raise ValueError(
                f"Invalid output_quality {output_quality!r}. Expected one of: {valid}"
            )
        return output_quality_mapper[output_quality]

    def _validate(self):
        """
        check if the sampling params is correct by itself
        """
        if self.prompt_path and not self.prompt_path.endswith(".txt"):
            raise ValueError(
                f"prompt_path must be a txt file, got {self.prompt_path!r}"
            )

        self.quality = normalize_quality(self.quality)
        self.lora = normalize_request_lora(self.lora)
        if (
            isinstance(self.cfg_gate_refresh_every, bool)
            or not isinstance(self.cfg_gate_refresh_every, int)
            or self.cfg_gate_refresh_every < 0
        ):
            raise ValueError(
                "cfg_gate_refresh_every must be a non-negative int, "
                f"got {self.cfg_gate_refresh_every!r}"
            )
        if self.vae_decoder not in (None, "full", "light"):
            raise ValueError(
                f'vae_decoder must be "full" or "light", got {self.vae_decoder!r}'
            )
        if (
            isinstance(self.preview_interval, bool)
            or not isinstance(self.preview_interval, int)
            or self.preview_interval < 0
        ):
            raise ValueError(
                "preview_interval must be a non-negative int, "
                f"got {self.preview_interval!r}"
            )

        if self.allow_dynamic_batching is not None and not isinstance(
            self.allow_dynamic_batching, bool
        ):
            raise ValueError("allow_dynamic_batching must be a boolean")

        resolve_skip_softmax_params(self.skip_softmax_params)
        if resolve_step_precision(self.step_precision) and self.quality != "high":
            raise ValueError(
                "step_precision changes precision per step and needs quality='high'"
            )
        if self.ulysses_comm_quantization not in (None, "fp8"):
            raise ValueError(
                "ulysses_comm_quantization must be None or 'fp8', got "
                f"{self.ulysses_comm_quantization!r}"
            )
        if self.ulysses_comm_quantization is not None and self.quality == "exact":
            raise ValueError(
                "ulysses_comm_quantization is lossy and cannot run with quality='exact'"
            )

        # These are always required to be sane regardless of pipeline.
        if (
            not isinstance(self.num_outputs_per_prompt, int)
            or self.num_outputs_per_prompt <= 0
        ):
            raise ValueError(
                f"num_outputs_per_prompt must be a positive int, got {self.num_outputs_per_prompt!r}"
            )

        if isinstance(self.seed, list):
            if not self.seed:
                raise ValueError("seed list must not be empty")
            for seed in self.seed:
                if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                    raise ValueError(
                        f"seed list must contain non-negative ints, got {self.seed!r}"
                    )
        elif (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError(
                f"seed must be a non-negative int or list of ints, got {self.seed!r}"
            )

        if self.x264_preset is not None and self.x264_preset not in X264_PRESETS:
            raise ValueError(
                f"x264_preset must be one of {', '.join(X264_PRESETS)}, "
                f"got {self.x264_preset!r}"
            )

        # Used by the video writer; fps <= 0 is always invalid.
        if not isinstance(self.fps, int) or self.fps <= 0:
            raise ValueError(f"fps must be a positive int, got {self.fps!r}")

        # scale bounds follow RIFE's supported range.
        _check_postprocess_controls(self)

        # num_frames is already asserted in __post_init__, but keep a friendly error here too
        # (e.g., when validation is triggered from other code paths).
        if not isinstance(self.num_frames, int) or self.num_frames <= 0:
            raise ValueError(
                f"num_frames must be a positive int, got {self.num_frames!r}"
            )

        if self.num_inference_steps is not None:
            if (
                not isinstance(self.num_inference_steps, int)
                or self.num_inference_steps <= 0
            ):
                raise ValueError(
                    f"num_inference_steps must be a positive int, got {self.num_inference_steps!r}"
                )

        validate_frame_interpolation_exp(self.frame_interpolation_exp)

        if self.progressive_mode not in ("fullres", "dct", "dct_rewind"):
            raise ValueError(
                "progressive_mode must be one of 'fullres', 'dct', or "
                f"'dct_rewind', got {self.progressive_mode!r}"
            )
        if (
            isinstance(self.progressive_levels, bool)
            or not isinstance(self.progressive_levels, int)
            or self.progressive_levels <= 0
        ):
            raise ValueError(
                f"progressive_levels must be a positive int, got {self.progressive_levels!r}"
            )
        if (
            isinstance(self.progressive_delta, bool)
            or not isinstance(self.progressive_delta, (int, float))
            or not 0 < float(self.progressive_delta) < 1
        ):
            raise ValueError(
                f"progressive_delta must be in (0, 1), got {self.progressive_delta!r}"
            )

        # Numeric hyperparams should not be NaN/Inf and should be within basic ranges.
        # Note: bool is a subclass of int; reject it explicitly to avoid silent surprises.
        def _finite_non_negative_float(
            name: str, value: Any, allow_none: bool = True
        ) -> None:
            if value is None and allow_none:
                return
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value!r}")

        _finite_non_negative_float(
            "guidance_scale", self.guidance_scale, allow_none=True
        )
        _finite_non_negative_float(
            "guidance_scale_2", self.guidance_scale_2, allow_none=True
        )
        _finite_non_negative_float(
            "true_cfg_scale", self.true_cfg_scale, allow_none=True
        )
        _finite_non_negative_float(
            "guidance_rescale", self.guidance_rescale, allow_none=False
        )

        if self.cfg_normalization is None:
            self.cfg_normalization = 0.0
        elif isinstance(self.cfg_normalization, bool):
            self.cfg_normalization = 1.0 if self.cfg_normalization else 0.0

        if self.boundary_ratio is not None:
            if isinstance(self.boundary_ratio, bool) or not isinstance(
                self.boundary_ratio, (int, float)
            ):
                raise ValueError(
                    f"boundary_ratio must be a number, got {self.boundary_ratio!r}"
                )
            if not math.isfinite(float(self.boundary_ratio)):
                raise ValueError(
                    f"boundary_ratio must be finite, got {self.boundary_ratio!r}"
                )
            if not (0.0 <= float(self.boundary_ratio) <= 1.0):
                raise ValueError(
                    f"boundary_ratio must be within [0, 1], got {self.boundary_ratio!r}"
                )

        if self.enable_teacache and self.enable_spectrum:
            raise ValueError(
                "enable_teacache and enable_spectrum are mutually exclusive; enable only one."
            )

        RLRolloutArgs.validate_sampling_params(self)
        if self.num_clip is not None:
            if not isinstance(self.num_clip, int) or self.num_clip <= 0:
                raise ValueError(
                    f"num_clip must be a positive int, got {self.num_clip!r}"
                )

    def _validate_with_pipeline_config(self, pipeline_config):
        """
        check if the sampling params is compatible and valid with server_args
        """
        task_type = self.resolve_task_type(pipeline_config)
        if task_type.is_action_gen():
            return

        if task_type.requires_image_input():
            # requires image input
            if not self.image_path:
                raise ValueError(
                    f"Served model with task type '{task_type.name}' requires an 'image_path' input, but none was provided"
                )

        if not task_type.accepts_image_input():
            # does not support image input
            if self.image_path is not None:
                raise ValueError(
                    f"input_reference is not supported for {task_type.name} models."
                )

        if task_type.requires_video_input() and not self.video_path:
            raise ValueError(f"Task {task_type.name} requires a 'video_path' input")
        # Legacy pipelines retain their model-owned video conditioning checks.
        # Explicit multi-task declarations use the standard per-task contract.
        if (
            self.video_path
            and (
                getattr(pipeline_config, "supported_task_types", None) is not None
                or (
                    hasattr(pipeline_config, "get_supported_task_types")
                    and len(pipeline_config.get_supported_task_types()) > 1
                )
            )
            and not task_type.accepts_video_input()
        ):
            raise ValueError(f"video_path is not supported for task {task_type.name}")

        if pipeline_config.task_type.requires_audio_input():
            if self.audio_path is None:
                raise ValueError(
                    f"Served model with task type '{pipeline_config.task_type.name}' requires an 'audio_path' input, but none was provided"
                )

        if not pipeline_config.task_type.accepts_audio_input():
            if self.audio_path is not None:
                raise ValueError(
                    f"audio_path is not supported for {pipeline_config.task_type.name} models."
                )

        if (
            self.pose_video_path is not None
            and not pipeline_config.task_type.accepts_audio_input()
        ):
            raise ValueError(
                f"pose_video_path is not supported for {pipeline_config.task_type.name} models."
            )

    def resolve_task_type(self, pipeline_config) -> ModelTaskType:
        resolver = getattr(pipeline_config, "resolve_task_type", None)
        if resolver is None:
            # Compatibility with integrations that supply a lightweight config.
            return ModelTaskType.parse(self.task_type or pipeline_config.task_type)
        return resolver(
            self.task_type,
            has_image=bool(self.image_path),
            has_video=bool(self.video_path),
        )

    def _adjust(
        self,
        server_args,
    ):
        """
        final adjustment, called after merged with user params
        """
        expand_path_fields(self)

        # TODO: SamplingParams should not rely on ServerArgs
        pipeline_config = server_args.pipeline_config
        task_type = self.resolve_task_type(pipeline_config)
        self.task_type = task_type
        self.data_type = task_type.data_type()

        self._adjust_output_path(server_args)
        if task_type.is_action_gen():
            self._adjust_action_fields(server_args)
            return

        if task_type.is_mesh_gen():
            self._adjust_mesh_fields(server_args, pipeline_config)
            return

        if task_type.is_visual_gen():
            self._adjust_visual_fields(server_args, pipeline_config)
            self._adjust_vae_decoder(pipeline_config)

    def _adjust_vae_decoder(self, pipeline_config):
        if self.vae_decoder is None:
            self.vae_decoder = getattr(pipeline_config, "default_vae_decoder", "full")
        if (self.vae_decoder == "light" or self.preview_interval) and not getattr(
            pipeline_config, "light_decoder_path", None
        ):
            raise ValueError(
                'vae_decoder="light" and previews need a light decoder; start '
                "the server with --light-decoder-path"
            )

    def _adjust_output_path(self, server_args):
        if self.output_path is None:
            if server_args.output_path is not None:
                self.output_path = server_args.output_path
                logger.debug(
                    f"Overriding output_path with server configuration: {self.output_path}"
                )
            else:
                self.save_output = False

    def _adjust_action_fields(self, server_args):
        self.return_file_paths_only = False
        self.num_frames = 1
        self.adjust_frames = False
        if self.save_output and not server_args.comfyui_mode:
            self._set_output_file_name()

    def _adjust_mesh_fields(self, server_args, pipeline_config):
        if self.guidance_scale is None:
            try:
                from sglang.multimodal_gen.configs.pipeline_configs.hunyuan3d import (
                    Hunyuan3D2PipelineConfig,
                )

                if isinstance(pipeline_config, Hunyuan3D2PipelineConfig):
                    self.guidance_scale = pipeline_config.guidance_scale
                else:
                    self.guidance_scale = 1.0
            except ImportError:
                self.guidance_scale = 1.0
        self.return_frames = False
        self.num_frames = 1
        self.adjust_frames = False
        if self.save_output and not server_args.comfyui_mode:
            self._set_output_file_name()

    def _adjust_visual_fields(self, server_args, pipeline_config):
        if self.guidance_scale is None:
            self.guidance_scale = 1.0

        # Process negative prompt
        if self.negative_prompt is not None and not self.negative_prompt.isspace():
            # avoid stripping default negative prompt: ' ' for qwen-image
            self.negative_prompt = self.negative_prompt.strip()

        # Validate dimensions
        if self.num_frames <= 0:
            raise ValueError(
                f"height, width, and num_frames must be positive integers, got "
                f"height={self.height}, width={self.width}, "
                f"num_frames={self.num_frames}"
            )

        # Validate resolution against pipeline-specific supported resolutions
        if self.height is None and self.width is None:
            if self.supported_resolutions is not None:
                self.width, self.height = self.supported_resolutions[0]
                logger.info(
                    f"Resolution unspecified, using default: {self.supported_resolutions[0]}"
                )

        if self.height is not None and self.width is not None:
            if self.supported_resolutions is not None:
                if (self.width, self.height) not in self.supported_resolutions:
                    supported_str = ", ".join(
                        [f"{w}x{h}" for w, h in self.supported_resolutions]
                    )
                    error_msg = (
                        f"Unsupported resolution: {self.width}x{self.height}, output quality may suffer. "
                        f"Supported resolutions: {supported_str}"
                    )
                    logger.warning(error_msg)

        if resolve_sequence_shard(
            server_args.pipeline_config, self.enable_sequence_shard
        ):
            self.enable_sequence_shard = True
            logger.debug("Automatically enabled enable_sequence_shard")
        else:
            self.enable_sequence_shard = False

        if (
            self.enable_sequence_shard
            and pipeline_config.task_type != ModelTaskType.S2V
        ):
            self.adjust_frames = False
            logger.info(
                "Sequence dimension shard is enabled, disabling frame adjustment for better performance"
            )

        if self.resolve_task_type(pipeline_config).is_image_gen():
            # settle num_frames
            if not server_args.pipeline_config.allow_set_num_frames():
                logger.debug("Setting `num_frames` to 1 for image generation model")
                self.num_frames = 1
        else:
            # mandatory frame adjusting logic, mod
            # NOTE: We must apply adjust_num_frames BEFORE the SP alignment logic below.
            # If we apply it after, adjust_num_frames might modify the frame count
            # and break the divisibility constraint (alignment) required by num_gpus.
            original_num_frames = self.num_frames
            self.num_frames = server_args.pipeline_config.adjust_num_frames(
                original_num_frames
            )
            logger.info(
                "Adjusting number of frames from %s to %s based on model",
                original_num_frames,
                self.num_frames,
            )

            # Wan S2V trims one frame and shards its own padded sequence, so the
            # generic per-GPU latent-frame alignment does not apply to it.
            if self.adjust_frames and pipeline_config.task_type != ModelTaskType.S2V:
                new_num_frames = align_num_frames_for_num_gpus(
                    self.num_frames,
                    num_gpus=server_args.num_gpus,
                    vae_config=pipeline_config.vae_config,
                    round_down=self.num_frames_round_down,
                )
                if new_num_frames != self.num_frames:
                    logger.info(
                        "Adjusting number of frames from %s to %s based on number of GPUs (%s)",
                        self.num_frames,
                        new_num_frames,
                        server_args.num_gpus,
                    )
                    self.num_frames = new_num_frames

        if not server_args.comfyui_mode:
            self._set_output_file_name()

        # After the output name, which hashes the requested size.
        if not self._request_size_aligned_at_init:
            self._align_request_size(pipeline_config)

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "SamplingParams":
        from sglang.multimodal_gen.registry import get_model_info

        backend = kwargs.pop("backend", None)
        model_id = kwargs.pop("model_id", None)
        revision = kwargs.pop("revision", None)
        transformer_path = kwargs.pop("transformer_path", None)
        model_info = get_model_info(
            model_path,
            backend=backend,
            model_id=model_id,
            revision=revision,
            transformer_path=transformer_path,
        )
        sampling_params: SamplingParams = model_info.sampling_param_cls(**kwargs)
        return sampling_params

    @staticmethod
    def from_user_sampling_params_args(
        model_path: str, server_args: "ServerArgs", *args, **kwargs
    ):
        pipeline_class_name = getattr(server_args, "pipeline_class_name", None)
        try:
            sampling_params = None
            if pipeline_class_name:
                from sglang.multimodal_gen.registry import get_pipeline_config_classes

                config_classes = get_pipeline_config_classes(pipeline_class_name)
                if config_classes is not None:
                    _, sampling_params_cls = config_classes
                    sampling_params = sampling_params_cls()

            if sampling_params is None:
                sampling_params = SamplingParams.from_pretrained(
                    model_path,
                    backend=server_args.backend,
                    model_id=server_args.model_id,
                    revision=getattr(server_args, "revision", None),
                    transformer_path=(
                        getattr(server_args, "component_paths", None) or {}
                    ).get("transformer"),
                )
        except (AttributeError, ValueError):
            # Handle safetensors files or other cases where model_index.json is not available
            # Use appropriate SamplingParams based on pipeline_class_name from registry
            if os.path.isfile(model_path) and model_path.endswith(".safetensors"):
                # Determine which sampling params to use based on pipeline_class_name
                from sglang.multimodal_gen.registry import get_pipeline_config_classes

                config_classes = (
                    get_pipeline_config_classes(pipeline_class_name)
                    if pipeline_class_name
                    else None
                )

                if config_classes is not None:
                    _, sampling_params_cls = config_classes
                    try:
                        sampling_params = sampling_params_cls()
                        logger.info(
                            f"Using {sampling_params_cls.__name__} for {pipeline_class_name} safetensors file (no model_index.json): %s",
                            model_path,
                        )
                    except Exception as import_error:
                        logger.warning(
                            f"Failed to instantiate {sampling_params_cls.__name__}: {import_error}. "
                            "Using default SamplingParams"
                        )
                        sampling_params = SamplingParams()
                else:
                    raise ValueError(
                        f"Could not get pipeline config classes for {pipeline_class_name}"
                    )
            else:
                # Re-raise if it's not a safetensors file issue
                raise

        user_kwargs = dict(kwargs)
        diffusers_kwargs = user_kwargs.pop("diffusers_kwargs", None)

        user_sampling_params = type(sampling_params)(*args, **user_kwargs)
        # TODO: refactor
        sampling_params._merge_with_user_params(
            user_sampling_params, explicit_fields=set(user_kwargs.keys())
        )
        sampling_params._explicit_fields = set(user_kwargs.keys())
        if diffusers_kwargs is not None:
            sampling_params.diffusers_kwargs = diffusers_kwargs
        sampling_params._adjust(server_args)
        # __post_init__ maps the default output_quality before _adjust knows the
        # data type, so an image got the video default and its PNG the slow
        # compressed encode instead of the stored one. Only image requests are
        # touched: action sampling params carry no output quality at all.
        if (
            sampling_params.data_type == DataType.IMAGE
            and user_kwargs.get("output_compression") is None
            and sampling_params.output_quality is not None
            and sampling_params.output_compression
            == sampling_params._adjust_output_quality(
                sampling_params.output_quality, DataType.VIDEO
            )
        ):
            sampling_params.output_compression = sampling_params._adjust_output_quality(
                sampling_params.output_quality, DataType.IMAGE
            )

        sampling_params._validate_with_pipeline_config(server_args.pipeline_config)

        return sampling_params

    @staticmethod
    def add_cli_args(parser: Any) -> Any:
        """Add CLI arguments for SamplingParam fields.

        This shared parser still contains legacy model-specific flags because
        argparse is constructed before the active model is resolved. Do not add
        new model-specific dataclass fields to ``SamplingParams`` or new API
        special cases here; model request ownership remains on subclasses.
        """

        def add_argument(*name_or_flags, **kwargs):
            kwargs.setdefault("default", argparse.SUPPRESS)
            return parser.add_argument(*name_or_flags, **kwargs)

        add_argument("--data-type", type=str, nargs="+")
        add_argument(
            "--task-type",
            type=str,
            help="Request task (for example t2i, i2i, t2v, i2v, v2v, f2v); must be supported by the pipeline.",
        )
        add_argument("--use-diffusion-decoder", action="store_true")
        # Predict the shot length from the caption, overriding `--num-frames`.
        add_argument("--auto-duration", action="store_true")
        add_argument("--auto-duration-min-seconds", type=float)
        add_argument("--auto-duration-max-seconds", type=float)
        add_argument(
            "--num-frames-round-down",
            action="store_true",
        )
        add_argument(
            "--enable-teacache",
            action="store_true",
        )
        add_argument(
            "--enable-cache-dit",
            action=StoreBoolean,
        )
        add_argument(
            "--cache-dit-params",
            type=json.loads,
        )
        add_argument(
            "--cfg-gate-step",
            type=float,
        )
        add_argument(
            "--cfg-gate-refresh-every",
            type=int,
            help=(
                "Refresh the cached CFG residual every N steps after cfg_gate_step; "
                "0 (default) reuses until invalidation, 1 disables reuse."
            ),
        )
        add_argument(
            "--attention-backend-override",
            type=str,
        )
        add_argument(
            "--step-precision",
            type=json.loads,
        )
        add_argument(
            "--ulysses-comm-quantization",
            type=str,
            choices=["fp8"],
        )
        add_argument(
            "--enable-spectrum",
            action="store_true",
        )
        add_argument("--w", type=float)
        add_argument(
            "--taylor-order",
            "--taylor_order",
            dest="taylor_order",
            type=int,
        )
        add_argument(
            "--history-size",
            "--history_size",
            dest="history_size",
            type=int,
        )
        add_argument(
            "--spectrum-window-size",
            "--spectrum_window_size",
            "--window-size",
            "--window_size",
            dest="spectrum_window_size",
            type=float,
            help="Spectrum initial skip window size.",
        )
        add_argument(
            "--spectrum-flex-window",
            "--spectrum_flex_window",
            "--flex-window",
            "--flex_window",
            dest="spectrum_flex_window",
            type=float,
            help="Spectrum adaptive window growth slope.",
        )
        add_argument(
            "--spectrum-warmup-steps",
            "--spectrum_warmup_steps",
            dest="spectrum_warmup_steps",
            type=int,
            help="Spectrum warmup denoising steps before caching.",
        )
        add_argument(
            "--spectrum-m",
            "--spectrum_m",
            dest="spectrum_m",
            type=int,
            help="Spectrum Chebyshev polynomial degree (M).",
        )
        add_argument(
            "--spectrum-lam",
            "--spectrum_lam",
            dest="spectrum_lam",
            type=float,
            help="Spectrum ridge regularization strength.",
        )
        add_argument(
            "--spectrum-tau-num-steps",
            "--spectrum_tau_num_steps",
            dest="spectrum_tau_num_steps",
            type=int,
            help="Spectrum tau normalization horizon.",
        )

        # LongCat-Image parameters
        add_argument(
            "--enable-cfg-renorm",
            action=StoreBoolean,
            help="Enable CFG renormalization for LongCat-Image (enabled by default).",
        )
        add_argument(
            "--cfg-renorm-min",
            type=float,
            help="Minimum CFG renorm scale for LongCat-Image (default: 0.0).",
        )
        add_argument(
            "--enable-prompt-rewrite",
            action=StoreBoolean,
            help="Enable prompt rewriting via Qwen2.5-VL before encoding for LongCat-Image (enabled by default).",
        )

        # profiling
        add_argument(
            "--profile",
            action="store_true",
            help="Enable torch profiler for denoising stage",
        )
        add_argument(
            "--num-profiled-timesteps",
            type=int,
            help="Number of timesteps to profile after warmup",
        )
        add_argument(
            "--profile-all-stages",
            action="store_true",
            dest="profile_all_stages",
            help="Used with --profile, profile all pipeline stages",
        )

        add_argument(
            "--debug",
            action="store_true",
            help="",
        )

        # Progressive resolution growing (DCT spectral upsampling)
        add_argument(
            "--progressive-mode",
            type=str,
            dest="progressive_mode",
            choices=["fullres", "dct", "dct_rewind"],
            help="Progressive resolution mode. 'fullres' disables (default). "
            "'dct_rewind' uses DCT-II upsample + scheduler sigma rewind (recommended).",
        )
        add_argument(
            "--progressive-levels",
            type=int,
            dest="progressive_levels",
            help="Number of resolution halvings for progressive generation (default: 1).",
        )
        add_argument(
            "--progressive-delta",
            type=float,
            dest="progressive_delta",
            help="Noise-dominated tolerance δ for stage-transition thresholds (default: 0.01).",
        )

        add_argument(
            "--prompt",
            type=str,
            nargs="+",
            help="Text prompt(s) for generation. Use space-separated values for multiple prompts, e.g., --prompt 'prompt 1' 'prompt 2'",
        )
        add_argument(
            "--negative-prompt",
            type=str,
            help="Negative text prompt for generation",
        )
        add_argument(
            "--prompt-path",
            type=str,
            help="Path to a text file containing prompts (one per line)",
        )
        add_argument(
            "--output-file-name",
            type=str,
            help="Name of the output file",
        )
        add_argument(
            "--output-quality",
            type=str,
            choices=["maximum", "high", "medium", "low", "default"],
            help="Output quality setting (default, low, medium, high, maximum)",
        )
        add_argument(
            "--output-compression",
            type=int,
            help="Output compression level (0-100, higher means better quality but larger file size)",
        )
        add_argument(
            "--x264-preset",
            type=str,
            choices=list(X264_PRESETS),
            help=(
                "libx264 preset for MP4 output. Faster presets encode sooner "
                "and produce larger files at the same quality setting; "
                "unset keeps the default (fast)."
            ),
        )
        add_argument(
            "--quality",
            type=str,
            choices=[*QUALITY_LEVELS, *QUALITY_ALIASES],
            help=(
                "Request-level quality: 'lossless' (default) runs every fast "
                "path that keeps the reference math and operand precision and "
                "only moves the rounding, so output matches the reference to "
                "rounding error; 'exact' restricts it to the fast paths that "
                "reproduce the reference's rounding exactly, giving "
                "bit-identical output in the same environment; 'high' may "
                "also enable model-owned approximate paths. 'extra-high' is "
                "accepted as the former name of 'lossless'. Support and "
                "validated deployment constraints are model-specific."
            ),
        )
        add_argument(
            "--vae-decoder",
            type=str,
            choices=["full", "light"],
            help=(
                "Decoder for the final latents: 'full' runs the model's VAE; "
                "'light' runs the lightweight decoder loaded with "
                "--light-decoder-path, cheaper but approximate. Unset takes "
                "--default-vae-decoder."
            ),
        )
        add_argument(
            "--num-outputs-per-prompt",
            "--num-outputs",
            dest="num_outputs_per_prompt",
            type=int,
            help="Number of outputs to generate per prompt (alias: --num-outputs)",
        )
        add_argument(
            "--seed",
            type=int,
            nargs="+",
            help="Random seed for generation",
        )
        add_argument(
            "--generator-device",
            type=str,
            choices=["cuda", "musa", "cpu"],
            help="Device for random generator (cuda, musa or cpu). Default: use the model-specific setting.",
        )
        add_argument(
            "--num-frames",
            type=int,
            help="Number of frames to generate",
        )
        add_argument(
            "--sound-duration",
            type=float,
            help="Duration of generated audio in seconds; 0 disables audio output (audio-capable models only)",
        )
        add_argument(
            "--height",
            type=int,
            help="Height of generated output",
        )
        add_argument(
            "--width",
            type=int,
            help="Width of generated output",
        )
        # resolution shortcuts
        add_argument(
            "--4k",
            action="store_true",
            dest="resolution_4k",
            help="Set resolution to 4K (3840x2160)",
        )
        add_argument(
            "--2k",
            action="store_true",
            dest="resolution_2k",
            help="Set resolution to 2K (2560x1440)",
        )
        add_argument(
            "--1080p",
            action="store_true",
            dest="resolution_1080p",
            help="Set resolution to 1080p (1920x1080)",
        )
        add_argument(
            "--720p",
            action="store_true",
            dest="resolution_720p",
            help="Set resolution to 720p (1280x720)",
        )

        add_argument(
            "--fps",
            type=int,
            help="Frames per second for saved output",
        )
        add_argument(
            "--num-inference-steps",
            type=int,
            help="Number of denoising steps",
        )
        add_argument(
            "--guidance-scale",
            type=float,
            help="Classifier-free guidance scale",
        )
        add_argument(
            "--guidance-scale-2",
            type=float,
            dest="guidance_scale_2",
            help="Secondary guidance scale for dual-guidance models (e.g., Wan low-noise expert)",
        )
        add_argument(
            "--true-cfg-scale",
            type=float,
            dest="true_cfg_scale",
            help="True CFG scale for models that distinguish distilled guidance from standard CFG (e.g., Qwen-Image, FLUX.1)",
        )
        add_argument(
            "--guidance-rescale",
            type=float,
            help="Guidance rescale factor",
        )
        add_argument(
            "--cfg-normalization",
            type=float,
            dest="cfg_normalization",
            help="CFG renormalization factor (for Z-Image). ",
        )
        add_argument(
            "--boundary-ratio",
            type=float,
            help="Boundary timestep ratio",
        )
        add_argument(
            "--save-output",
            action="store_true",
            help="Whether to save the output to disk",
        )
        add_argument(
            "--no-save-output",
            action="store_false",
            dest="save_output",
            help="Don't save the output to disk",
        )
        add_argument(
            "--return-frames",
            action="store_true",
            help="Whether to return the raw frames",
        )
        add_argument(
            "--image-path",
            "--image-paths",
            type=str,
            nargs="+",
            help=(
                "Path(s) to input image(s) for image-to-image / image-to-video "
                "generation. For multiple images, pass them space-separated "
                "(alias: --image-paths), e.g.: "
                '--image-paths "img1.png" "img2.png"'
            ),
        )
        add_argument(
            "--action",
            type=str,
            help=(
                "Action input. SANA-WM uses a WASD/IJKL DSL, e.g. "
                "'w-80,jw-40,w-40,lw-60,w-100'. Cosmos3 uses a JSON array of "
                "shape [T, D], e.g. '[[0.1, 0.2, ...], ...]'. Model-specific "
                "fields are ignored by other pipelines."
            ),
        )
        add_argument(
            "--translation-speed",
            "--translation_speed",
            type=float,
            dest="translation_speed",
            help="SANA-WM action DSL per-frame translation speed.",
        )
        add_argument(
            "--rotation-speed-deg",
            "--rotation_speed_deg",
            type=float,
            dest="rotation_speed_deg",
            help="SANA-WM action DSL per-frame rotation speed in degrees.",
        )
        add_argument(
            "--pitch-limit-deg",
            "--pitch_limit_deg",
            type=float,
            dest="pitch_limit_deg",
            help="SANA-WM action DSL absolute pitch clamp in degrees.",
        )
        add_argument(
            "--video-path",
            type=str,
            nargs="+",
            help=(
                "Path(s) to input video(s) for video-to-video generation. "
                "The first/last frames of the video become the conditioning "
                "frames for the generated output."
            ),
        )
        # Kandinsky6 video super-resolution (ignored by other models)
        add_argument(
            "--sr-resolution-scale",
            type=float,
            help="Kandinsky6 SR total upscale factor: 2, 4 or 2.25 (default: 2.25).",
        )
        add_argument(
            "--sr-tiles-batch-size",
            type=int,
            help="Kandinsky6 SR: number of tiles denoised together (default: 1).",
        )
        add_argument(
            "--sr-tile-min-overlap",
            type=float,
            help="Kandinsky6 SR: minimum tile overlap fraction in [0, 1) "
            "(default: 0.2).",
        )
        add_argument(
            "--sr-target-resolution",
            type=str,
            help="Kandinsky6 SR delivery resolution: hd, fullhd, 2k or WxH; the "
            "result is only ever downscaled to it (default: keep the SR size).",
        )
        add_argument(
            "--sr-target-resize-mode",
            type=str,
            choices=["fit", "exact"],
            help="Kandinsky6 SR: 'fit' keeps the aspect ratio inside the target "
            "resolution, 'exact' resizes to it exactly (default: fit).",
        )
        add_argument(
            "--action-mode",
            type=str,
            dest="action_mode",
            help=(
                "Cosmos3 action mode: 'forward_dynamics' (predict next frame "
                "from action), 'policy' (predict action from frame), or "
                "'inverse_dynamics' (predict action from two frames)."
            ),
        )
        add_argument(
            "--domain-id",
            type=int,
            dest="domain_id",
            help="Action embodiment domain ID (integer). Overrides --domain-name.",
        )
        add_argument(
            "--domain-name",
            type=str,
            dest="domain_name",
            help="Action embodiment domain name (e.g. 'av', 'camera_pose', 'umi').",
        )
        add_argument(
            "--raw-action-dim",
            type=int,
            dest="raw_action_dim",
            help=(
                "Number of active action dimensions to predict; remaining "
                "dimensions are zero-padded. Required for 'policy' and "
                "'inverse_dynamics' modes."
            ),
        )
        add_argument(
            "--action-fps",
            type=float,
            dest="action_fps",
            help=(
                "Frame rate used for action token temporal mRoPE positions. "
                "Defaults to the video fps when not set."
            ),
        )
        add_argument(
            "--audio-path",
            type=str,
            help="Path to the input audio file for speech-driven video generation.",
        )
        add_argument(
            "--pose-video-path",
            type=str,
            help="Optional pose guidance video for speech-driven video generation.",
        )
        add_argument(
            "--num-clip",
            type=int,
            help="Optional clip repeat/count override for speech-driven video generation.",
        )
        add_argument(
            "--return-trajectory-latents",
            action="store_true",
            help="Whether to return the trajectory",
        )

        # Rollout arguments
        RLRolloutArgs.add_cli_args(parser, add_argument=add_argument)

        add_argument(
            "--return-trajectory-decoded",
            action="store_true",
            help="Whether to return the decoded trajectory",
        )
        add_argument(
            "--diffusers-kwargs",
            type=str,
            help="JSON string of extra kwargs to pass to diffusers pipeline. "
            'Example: \'{"output_type": "latent", "clip_skip": 2}\'',
        )
        add_argument(
            "--no-override-protected-fields",
            action="store_true",
            help=(
                "If set, disallow user params to override fields defined in subclasses."
            ),
        )
        add_argument(
            "--adjust-frames",
            action=StoreBoolean,
            help=(
                "Enable/disable adjusting num_frames to evenly split latent frames across GPUs "
                "and satisfy model temporal constraints. If disabled, tokens might be padded for SP."
                "Default: true. Examples: --adjust-frames, --adjust-frames true, --adjust-frames false."
            ),
        )
        add_argument(
            "--return-file-paths-only",
            action=StoreBoolean,
            help="If set, output file will be saved early to get a performance boost, while output tensors will not be returned.",
        )
        add_argument(
            "--enable-sequence-shard",
            action=StoreBoolean,
            help="Enable sequence dimension shard with sequence parallelism.",
        )
        add_argument(
            "--enable-frame-interpolation",
            action="store_true",
            help="Enable post-generation frame interpolation using RIFE 4.22.lite.",
        )
        add_argument(
            "--frame-interpolation-exp",
            type=int,
            help="Frame interpolation exponent: 1=2x, 2=4x (default: 1).",
        )
        add_argument(
            "--frame-interpolation-scale",
            type=float,
            help="RIFE inference scale factor (default: 1.0; use 0.5 for high-res).",
        )
        add_argument(
            "--frame-interpolation-model-path",
            type=str,
            help="Local directory or HuggingFace repo ID containing RIFE flownet.pkl weights "
            "(default: elfgum/RIFE-4.22.lite, downloaded automatically). "
            "Only RIFE 4.22.lite architecture is supported; other RIFE versions or "
            "frame interpolation models are not compatible.",
        )
        add_argument(
            "--enable-upscaling",
            action="store_true",
            help="Enable post-generation upscaling using Real-ESRGAN.",
        )
        add_argument(
            "--upscaling-model-path",
            type=str,
            help="Local .pth file, HuggingFace repo ID, or repo_id:filename for Real-ESRGAN weights "
            "(default: ai-forever/Real-ESRGAN with RealESRGAN_x4.pth). "
            "Only RRDBNet (e.g. RealESRGAN_x4plus) and SRVGGNetCompact (e.g. realesr-animevideov3) "
            "architectures are supported; other super-resolution models are not compatible. "
            "Use 'repo_id:filename' to specify a custom weight file from a HF repo.",
        )
        add_argument(
            "--upscaling-scale",
            type=int,
            help="Upscaling factor (default: 4).",
        )
        # HunyuanImage-3 and similar model-specific tokenizer/prompt arguments
        add_argument(
            "--bot-task",
            dest="bot_task",
            type=str,
            help=(
                "Tokenizer bot task (model-specific). For HunyuanImage-3: "
                "auto, image, think, recaption, think_recaption, img_ratio, none. "
                "Controls the bot response prefix in the tokenizer."
            ),
        )
        add_argument(
            "--system-prompt",
            dest="system_prompt",
            type=str,
            help=(
                "System prompt: preset name or raw custom text. "
                "Presets: none, en_unified, en_vanilla, en_recaption, "
                "en_think_recaption, dynamic, auto. "
                "Any other string is used directly as the system prompt. "
                "Default: en_unified."
            ),
        )
        return parser

    @classmethod
    def get_cli_args(cls, args: argparse.Namespace):
        # handle resolution shortcuts
        if hasattr(args, "resolution_4k") and args.resolution_4k:
            args.width = 3840
            args.height = 2160
        elif hasattr(args, "resolution_2k") and args.resolution_2k:
            args.width = 2560
            args.height = 1440
        elif hasattr(args, "resolution_1080p") and args.resolution_1080p:
            args.width = 1920
            args.height = 1080
        elif hasattr(args, "resolution_720p") and args.resolution_720p:
            args.width = 1280
            args.height = 720

        sampling_params_fields = {attr.name for attr in dataclasses.fields(cls)}
        args_attrs = set(vars(args).keys())
        attrs = sampling_params_fields & args_attrs
        cli_args = {
            attr: getattr(args, attr)
            for attr in attrs
            if hasattr(args, attr) and getattr(args, attr) is not None
        }
        if isinstance(cli_args.get("seed"), list) and len(cli_args["seed"]) == 1:
            cli_args["seed"] = cli_args["seed"][0]

        spectrum_overrides = {}
        spectrum_flag_map = {
            "w": "w",
            "taylor_order": "taylor_order",
            "window_size": "spectrum_window_size",
            "flex_window": "spectrum_flex_window",
            "history_size": "history_size",
            "warmup_steps": "spectrum_warmup_steps",
            "m": "spectrum_m",
            "lam": "spectrum_lam",
            "tau_num_steps": "spectrum_tau_num_steps",
        }
        for field_name, arg_name in spectrum_flag_map.items():
            if hasattr(args, arg_name) and getattr(args, arg_name) is not None:
                spectrum_overrides[field_name] = getattr(args, arg_name)
        if spectrum_overrides:
            if not cli_args.get("enable_spectrum", False):
                logger.info(
                    "Spectrum override flags were provided without --enable-spectrum; "
                    "auto-enabling Spectrum caching."
                )
                cli_args["enable_spectrum"] = True
            existing_spectrum_params = cli_args.get("spectrum_params")
            if isinstance(existing_spectrum_params, dict):
                spectrum_overrides = {**existing_spectrum_params, **spectrum_overrides}
            cli_args["spectrum_params"] = spectrum_overrides

        return cli_args

    def output_file_path(self):
        if self.output_path is None:
            return None
        return os.path.join(self.output_path, self.output_file_name)

    def _merge_with_user_params(
        self,
        user_params: "SamplingParams",
        explicit_fields: set[str] | None = None,
    ):
        """
        Merges parameters from a user-provided SamplingParams object.

        Args:
            explicit_fields: field names explicitly set by the user (e.g. from
                CLI kwargs). These are always treated as user-modified even when
                their value matches the base-class default.
        """
        if user_params is None:
            return

        predefined_fields = set(type(self).__annotations__.keys())

        # global switch: if True, allow overriding protected fields
        allow_override_protected = not user_params.no_override_protected_fields
        for field_info in dataclasses.fields(user_params):
            field_name = field_info.name
            user_value = getattr(user_params, field_name)
            if hasattr(SamplingParams, field_name):
                default_class_value = getattr(SamplingParams, field_name)
            elif field_info.default is not dataclasses.MISSING:
                default_class_value = field_info.default
            elif field_info.default_factory is not dataclasses.MISSING:
                default_class_value = field_info.default_factory()
            else:
                default_class_value = dataclasses.MISSING

            if explicit_fields is not None:
                is_user_modified = field_name in explicit_fields
            else:
                is_user_modified = user_value != default_class_value
            is_protected_field = field_name in predefined_fields
            if is_user_modified and (
                allow_override_protected or not is_protected_field
            ):
                setattr(self, field_name, user_value)
        if explicit_fields is not None:
            self._explicit_fields = set(explicit_fields)
        self.__post_init__()


@dataclass
class CacheParams:
    cache_type: str = "none"

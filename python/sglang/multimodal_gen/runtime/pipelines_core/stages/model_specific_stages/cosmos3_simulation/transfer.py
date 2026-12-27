# SPDX-License-Identifier: Apache-2.0
"""Cosmos-Dreams-Transfer stages: control-video conditioned causal rollout.

Mirrors imaginaire4's ``video_transfer`` autoregressive path. The control clip
(edge, blur, depth, or segmentation video) is resized to a trained canvas,
VAE-encoded, and committed chunk by chunk as clean vision K/V that shares the
target frames' temporal positions. Each target chunk is then denoised against
``[text | history | current control chunk]`` and its clean frames are
committed afterwards. History retention follows the resolved
``CosmosDreamsTransferHistoryProfile``: everything by default, or the artifact's
paired control/RGB window with pinned sink frames.
"""

import hashlib
import json
import math
import os
from collections.abc import Callable, Iterator
from functools import partial
from itertools import count
from typing import Any

import imageio.v3 as iio
import msgspec
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from sglang.multimodal_gen.configs.models.dits.cosmos_dreams import (
    CONTROL_VIDEO_CONDITIONING_MODE,
    TRANSFER_MAX_ASPECT_DISTORTION,
    TRANSFER_OUTPUT_ORIGINAL,
    TRANSFER_RESIZE_CENTER_CROP,
    TRANSFER_RESIZE_DIRECT,
    TRANSFER_RESIZE_MODES,
    CosmosDreamsManifest,
    CosmosDreamsTransferHistoryProfile,
)
from sglang.multimodal_gen.runtime.cache.conditioning import (
    _inference_cache,
    cached_vae_call,
    use_gpu_conditioning_hash,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_world_size,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos_dreams import (
    CosmosDreamsTransformer,
    KVPair,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    PipelineStage,
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3 import (
    Cosmos3DecodingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_action import (
    VIDEO_RES_SIZE_INFO,
    canonical_aspect_ratio,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.control_clip import (
    ControlClipDecode,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.dreams import (
    EXTRA_GEOMETRY,
    EXTRA_TARGET_LATENT_FRAMES,
    EXTRA_TEXT_IDS,
    EXTRA_TEXT_MASK,
    CosmosDreamsGeometry,
    CosmosDreamsRolloutStage,
    closest_canvas,
    commit_clean_kv,
    iter_ar_chunk_ranges,
    iter_clean_commit_frames,
    latent_frame_count,
    resolve_geometry,
    run_fixed_step_sde,
    single_prompt,
    tokenize_dreams_prompt,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.cosmos3_simulation.kv_history import (
    CosmosDreamsKVHistory,
    new_kv_history,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

EXTRA_CONTROL_LATENT = "cosmos_dreams_control_latent"
# The control clip while it still decodes, in place of EXTRA_PREPROCESSED_CONTROL
# and the plan, which the prepare stage records once the clip's length is known.
EXTRA_CONTROL_DECODE = "cosmos_dreams_control_decode"
EXTRA_CONTROL_HINT = "cosmos_dreams_control_hint"
EXTRA_CONTROL_FPS = "cosmos_dreams_control_fps"
# (height, width) of the control clip before resizing.
EXTRA_CONTROL_SOURCE_HW = "cosmos_dreams_control_source_hw"
# Resize recipe actually applied ("direct_resize" or "center_crop"; warmups crop).
EXTRA_CONTROL_RESIZE_MODE = "cosmos_dreams_control_resize_mode"
# Read by Cosmos3DecodingStage to place the control clip beside the output.
EXTRA_PREPROCESSED_CONTROL = "preprocessed_control"
EXTRA_TRANSFER_PLAN = "transfer_plan"

TRANSFER_SYSTEM_PROMPT = (
    "You are a helpful assistant that generates images or videos following the "
    "user's instructions and control signals (edge maps, blur, depth, or segmentation)."
)
# Caption augmentors of the Transfer training data (imaginaire4
# duration_fps_text_timestamps.py and resolution_text_info.py defaults).
DURATION_TEMPLATE = "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS."
RESOLUTION_TEMPLATE = "This video is of {height}x{width} resolution."
CONTROL_EMPHASIS_TEMPLATE = (
    " Follow the {hint} control video precisely: shape, contour, silhouette, position,"
    " and motion of every visible structure must align with the {hint} signal at every frame."
)
# Longest clip of the legacy chunkwise 480p Transfer recipe (601 pixel frames).
MAX_TRAINED_LATENT_FRAMES = 151


def align_pixel_frames_to_chunks(
    num_pixel_frames: int, *, temporal_compression_factor: int, chunk_size: int
) -> int:
    """Largest pixel-frame count whose latents fit the trained ``[1, C, C, ...]`` partition."""
    latent = latent_frame_count(num_pixel_frames, temporal_compression_factor)
    if latent < 1 + chunk_size:
        raise ValueError(
            "Cosmos-Dreams-Transfer needs at least one full latent chunk after the first "
            f"frame: {num_pixel_frames} pixel frames give {latent} latent frames but "
            f"{1 + chunk_size} are required "
            f"({1 + chunk_size * temporal_compression_factor} pixel frames)."
        )
    aligned_latent = 1 + ((latent - 1) // chunk_size) * chunk_size
    return 1 + (aligned_latent - 1) * temporal_compression_factor


def _json_object(text: str) -> dict[str, Any] | None:
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def format_transfer_prompt(
    prompt: str,
    *,
    hint: str,
    fps: int,
    num_frames: int,
    height: int,
    width: int,
    emphasize_control: bool,
) -> str:
    """Caption as the Transfer training data saw it.

    JSON-object prompts receive ``duration``/``fps``/``resolution``/``aspect_ratio``
    fields; plain prompts receive the duration and resolution sentences. The
    control-adherence sentence names the hint so the model gets the exact
    control type.
    """
    if fps <= 0 or num_frames <= 0:
        raise ValueError(
            f"Cosmos-Dreams-Transfer prompt metadata needs positive fps and num_frames, got fps={fps}, num_frames={num_frames}."
        )
    text = prompt.strip()
    parsed = _json_object(text)
    if parsed is not None:
        parsed.update(
            {
                "duration": f"{int(num_frames / fps)}s",
                "fps": float(fps),
                "resolution": {"H": int(height), "W": int(width)},
                "aspect_ratio": canonical_aspect_ratio(int(width), int(height)),
            }
        )
        text = json.dumps(parsed)
    else:
        sentences = (
            DURATION_TEMPLATE.format(duration=num_frames / fps, fps=fps),
            RESOLUTION_TEMPLATE.format(height=height, width=width),
        )
        for sentence in sentences:
            text = f"{text.rstrip('.')}. {sentence}" if text else sentence
    if emphasize_control:
        text = text.rstrip() + CONTROL_EMPHASIS_TEMPLATE.format(hint=hint)
    return text


def read_video_fps(path: str) -> float | None:
    """Frame rate from the container metadata of a local file, or None.

    A URL is never opened here: the caller fetches it under the media URL
    policy and passes the local copy.
    """
    if not os.path.isfile(path):
        return None
    try:
        fps = iio.immeta(path).get("fps")
    except (OSError, ValueError, RuntimeError, KeyError):
        return None
    return float(fps) if fps else None


def control_frames_used(
    decoded_frames: int, *, requested_frames: int, manifest: CosmosDreamsManifest
) -> int:
    return align_pixel_frames_to_chunks(
        min(decoded_frames, requested_frames),
        temporal_compression_factor=manifest.temporal_compression_factor,
        chunk_size=manifest.chunk_size,
    )


def resize_center_crop_uint8(
    frames: torch.Tensor, *, height: int, width: int
) -> torch.Tensor:
    """Aspect-preserving resize then center crop of ``uint8 [3, T, H, W]`` frames."""
    if frames.ndim != 4 or frames.shape[0] != 3:
        raise ValueError(
            f"Control frames must have shape [3, T, H, W], got {tuple(frames.shape)}."
        )
    # A decoded clip arrives as a view of channels-last frames; the resize kernel
    # is chosen by layout, so it gets the channels-first one it was matched on.
    frames = frames.contiguous()
    orig_h, orig_w = int(frames.shape[2]), int(frames.shape[3])
    scale = max(width / orig_w, height / orig_h)
    resize_h = math.ceil(scale * orig_h)
    resize_w = math.ceil(scale * orig_w)
    resized = F.interpolate(
        frames.permute(1, 0, 2, 3).to(torch.float32),
        size=(resize_h, resize_w),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    top = (resize_h - height) // 2
    left = (resize_w - width) // 2
    cropped = resized[:, :, top : top + height, left : left + width]
    return (
        cropped.round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()
    )


_DIRECT_ASPECT_KEYS = ("1,1", "4,3", "3,4", "16,9", "9,16")


def transfer_scale_ratio(
    source_hw: tuple[int, int], target_hw: tuple[int, int]
) -> float:
    """``max(scale_x, scale_y) / min(scale_x, scale_y)`` of a direct resize."""
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError(
            f"Media dimensions must be positive: source={source_hw}, target={target_hw}"
        )
    width_product = target_w * source_h
    height_product = target_h * source_w
    return max(width_product, height_product) / min(width_product, height_product)


def check_direct_distortion(
    *, source_hw: tuple[int, int], canvas_hw: tuple[int, int]
) -> float:
    """Aspect distortion of resizing ``source_hw`` onto ``canvas_hw``; the training
    recipe rejected anything above 3%."""
    distortion = transfer_scale_ratio(source_hw, canvas_hw) - 1.0
    if distortion > TRANSFER_MAX_ASPECT_DISTORTION:
        raise ValueError(
            f"Transfer control {source_hw[1]}x{source_hw[0]} -> canvas "
            f"{canvas_hw[1]}x{canvas_hw[0]} distorts the aspect by {distortion:.2%}, above "
            f"the {TRANSFER_MAX_ASPECT_DISTORTION:.0%} the checkpoint trained with; choose a "
            "source closer to a trained aspect ratio."
        )
    return distortion


def select_direct_canvas(
    *, height: int, width: int, tier: str
) -> tuple[int, int, float]:
    """Trained ``(canvas_width, canvas_height, distortion)`` of ``tier`` that
    distorts the control's aspect the least under a direct resize."""
    if tier not in VIDEO_RES_SIZE_INFO:
        raise ValueError(
            f"Unknown Cosmos-Dreams canvas tier {tier!r}; expected one of {sorted(VIDEO_RES_SIZE_INFO)}."
        )
    sizes = VIDEO_RES_SIZE_INFO[tier]
    canvas_w, canvas_h = min(
        (sizes[key] for key in _DIRECT_ASPECT_KEYS if key in sizes),
        key=lambda size: transfer_scale_ratio((height, width), (size[1], size[0])),
    )
    distortion = check_direct_distortion(
        source_hw=(height, width), canvas_hw=(canvas_h, canvas_w)
    )
    return canvas_w, canvas_h, distortion


def direct_resize_control(
    frames: torch.Tensor, *, height: int, width: int, hint: str
) -> torch.Tensor:
    """Resize ``uint8 [3, T, H, W]`` control frames onto the canvas like training:
    nearest for label maps (seg, edge), antialiased bilinear in float32 for depth
    (fractional values survive), antialiased bicubic on uint8 for blur."""
    if frames.ndim != 4 or frames.shape[0] != 3:
        raise ValueError(
            f"Control frames must have shape [3, T, H, W], got {tuple(frames.shape)}."
        )
    frames = frames.contiguous()
    pixels = frames.permute(1, 0, 2, 3)
    size = [int(height), int(width)]
    if hint in ("seg", "edge"):
        resized = TF.resize(
            pixels, size, interpolation=TF.InterpolationMode.NEAREST, antialias=False
        )
    elif hint == "depth":
        resized = TF.resize(
            pixels.to(torch.float32),
            size,
            interpolation=TF.InterpolationMode.BILINEAR,
            antialias=True,
        )
    else:
        resized = TF.resize(
            pixels, size, interpolation=TF.InterpolationMode.BICUBIC, antialias=True
        )
    return resized.permute(1, 0, 2, 3).contiguous()


def control_fit(
    batch: Req, source_hw: tuple[int, int]
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """Every recipe fits each frame alone, so a clip can be fitted in pieces."""
    height, width = int(batch.height), int(batch.width)
    if batch.extra[EXTRA_CONTROL_RESIZE_MODE] != TRANSFER_RESIZE_DIRECT:
        return partial(resize_center_crop_uint8, height=height, width=width)
    if source_hw == (height, width):
        return None
    return partial(
        direct_resize_control,
        height=height,
        width=width,
        hint=batch.extra[EXTRA_CONTROL_HINT],
    )


def restore_transfer_output_size(
    video: torch.Tensor, *, original_hw: tuple[int, int], model_hw: tuple[int, int]
) -> torch.Tensor:
    """Undo the direct resize of ``[B, C, T, H, W_panels]`` float video in ``[0, 1]``:
    every canvas-wide panel is resized separately with antialiased bicubic
    interpolation, a few frames at a time; odd source sizes get one replicated
    bottom/right pixel row so the video encoder sees even dimensions."""
    source_h, source_w = original_hw
    model_h, model_w = model_hw
    if video.ndim != 5 or video.shape[3] != model_h or video.shape[4] % model_w:
        raise ValueError(
            f"Transfer output {tuple(video.shape)} must hold whole {model_h}x{model_w} panels."
        )
    if (source_h, source_w) == (model_h, model_w):
        return video
    panels = video.shape[4] // model_w
    out_h, out_w = source_h + source_h % 2, source_w + source_w % 2
    restored = video.new_empty(
        (video.shape[0], video.shape[1], video.shape[2], out_h, out_w * panels)
    )
    for panel in range(panels):
        for start in range(0, video.shape[2], 8):
            stop = min(start + 8, video.shape[2])
            chunk = video[0, :, start:stop, :, panel * model_w : (panel + 1) * model_w]
            resized = F.interpolate(
                chunk.permute(1, 0, 2, 3).float(),
                size=(source_h, source_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0, 1)
            resized = F.pad(
                resized, (0, out_w - source_w, 0, out_h - source_h), mode="replicate"
            )
            restored[0, :, start:stop, :, panel * out_w : (panel + 1) * out_w] = (
                resized.permute(1, 0, 2, 3).to(video.dtype)
            )
    return restored


def synthetic_control_frames(
    *, num_frames: int, height: int, width: int
) -> torch.Tensor:
    """Black ``uint8 [3, T, H, W]`` clip standing in for a control video on warmup requests."""
    if num_frames <= 0 or height <= 0 or width <= 0:
        raise ValueError(
            f"Synthetic control frames need positive dimensions, got {num_frames}x{height}x{width}."
        )
    return torch.zeros((3, num_frames, height, width), dtype=torch.uint8)


def normalize_control_pixels(
    frames: torch.Tensor, *, dtype: torch.dtype, float32_first: bool
) -> torch.Tensor:
    """``[0, 255]`` pixels to ``[-1, 1]`` in ``dtype``. The legacy reference casts
    first and divides in the model dtype; the direct-resize reference divides in
    float32 and casts the result, which keeps fractional depth values."""
    if float32_first:
        return (frames.to(torch.float32) / 127.5 - 1.0).to(dtype)
    return frames.to(dtype) / 127.5 - 1.0


def upload_control_frames(frames: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Channels-last host frames move in one copy and are reordered on the device."""
    channels_last = frames.permute(1, 2, 3, 0)
    if frames.is_contiguous() or not channels_last.is_contiguous():
        return frames.to(device=device).contiguous()
    return channels_last.to(device=device).permute(3, 0, 1, 2).contiguous()


def _normalized_latent(vae: Any, latent: torch.Tensor) -> torch.Tensor:
    mean = torch.as_tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(latent)
    std = torch.as_tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(latent)
    return ((latent - mean) / std).to(torch.bfloat16)


def encode_control_latent(
    vae: Any,
    frames: torch.Tensor,
    *,
    device: torch.device,
    float32_normalization: bool = False,
) -> torch.Tensor:
    """VAE-encode ``uint8 [3, T, H, W]`` frames to normalized bf16 ``[1, C, T_lat, h, w]``."""
    vae_dtype = next(vae.parameters()).dtype
    # The reference normalizes to [-1, 1] directly in the checkpoint dtype.
    pixels = normalize_control_pixels(
        upload_control_frames(frames, device).unsqueeze(0),
        dtype=vae_dtype,
        float32_first=float32_normalization,
    )
    with torch.no_grad(), use_gpu_conditioning_hash():
        latent = vae.encode(pixels).mode()
    return _normalized_latent(vae, latent)


def streams_control_encode(vae: Any) -> bool:
    """Whether causal control encoding can overlap clip decoding."""
    return vae.use_feature_cache


def _compact_control_frames(raw: torch.Tensor) -> torch.Tensor:
    if raw.untyped_storage().nbytes() > raw.numel() * raw.element_size():
        return raw.permute(1, 2, 3, 0).clone().permute(3, 0, 1, 2)
    return raw


def _fit_control_in_chunks(
    frames_at: Callable[[int, int], torch.Tensor],
    total_frames: int,
    *,
    fit: Callable[[torch.Tensor], torch.Tensor],
    chunk_frames: int,
) -> torch.Tensor:
    return torch.cat(
        [
            fit(frames_at(start, min(start + chunk_frames, total_frames)))
            for start in range(0, total_frames, chunk_frames)
        ],
        dim=1,
    )


def _frame_digest(frames: torch.Tensor, *, digest: Any | None = None) -> bytes:
    hasher = hashlib.sha256() if digest is None else digest
    for start in range(0, int(frames.shape[1]), 16):
        chunk = (
            frames[:, start : start + 16]
            .permute(1, 2, 3, 0)
            .detach()
            .cpu()
            .contiguous()
        )
        hasher.update(memoryview(chunk.reshape(-1).view(torch.uint8).numpy()).cast("B"))
    return hasher.digest()


def encode_decoding_control_latent(
    vae: Any,
    decode: ControlClipDecode,
    *,
    fit: Callable[[torch.Tensor], torch.Tensor] | None,
    device: torch.device,
    float32_normalization: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Latent and fitted frames of each whole causal group, a trailing partial one left out."""
    vae_dtype = next(vae.parameters()).dtype
    encoded_frames = 0
    fitted: list[torch.Tensor] = []

    def groups() -> Iterator[torch.Tensor]:
        nonlocal encoded_frames
        for latent_frames in count(1):
            stop = vae.causal_prefix_frames(latent_frames)
            if decode.wait(stop) < stop:
                return
            frames = decode.frames(encoded_frames, stop)
            if fit is not None:
                frames = fit(frames)
                fitted.append(frames)
            yield normalize_control_pixels(
                upload_control_frames(frames, device).unsqueeze(0),
                dtype=vae_dtype,
                float32_first=float32_normalization,
            )
            encoded_frames = stop

    def stream_posterior():
        with torch.no_grad():
            return vae.encode_causal_groups(groups())

    cache = _inference_cache(vae)
    use_cache = (
        cache is not None
        and cache.max_bytes > 0
        and not (model_parallel_is_initialized() and get_world_size() > 1)
    )
    if use_cache:
        digest = hashlib.sha256()
        group_bounds: list[tuple[int, int]] = []
        frame_channels = 0
        frame_dtype: torch.dtype | None = None
        frame_hw: tuple[int, int] | None = None
        for latent_frames in count(1):
            stop = vae.causal_prefix_frames(latent_frames)
            if decode.wait(stop) < stop:
                break
            group = decode.frames(encoded_frames, stop)
            if fit is not None:
                group = fit(group)
                fitted.append(group)
            frame_channels = int(group.shape[0])
            frame_dtype = group.dtype
            frame_hw = (int(group.shape[2]), int(group.shape[3]))
            _frame_digest(group, digest=digest)
            group_bounds.append((encoded_frames, stop))
            encoded_frames = stop
        if encoded_frames == 0:
            latent = stream_posterior().mode()
            return _normalized_latent(vae, latent), decode.frames(0, 0)
        cache_args = (
            "control_frames",
            str(frame_dtype),
            (frame_channels, encoded_frames, *frame_hw),
            digest.digest(),
            bool(float32_normalization),
            str(vae_dtype),
        )

        def encode_consumed():
            def consumed_groups() -> Iterator[torch.Tensor]:
                group_tensors = (
                    iter(fitted)
                    if fit is not None
                    else (decode.frames(start, stop) for start, stop in group_bounds)
                )
                for group in group_tensors:
                    yield normalize_control_pixels(
                        upload_control_frames(group, device).unsqueeze(0),
                        dtype=vae_dtype,
                        float32_first=float32_normalization,
                    )

            with torch.no_grad():
                return vae.encode_causal_groups(consumed_groups())

        posterior = cached_vae_call(
            vae, "encode_decoding_control_latent", cache_args, encode_consumed
        )
        frames = (
            _compact_control_frames(decode.frames(0, encoded_frames))
            if fit is None
            else torch.cat(fitted, dim=1)
        )
        return _normalized_latent(vae, posterior.mode()), frames

    latent = stream_posterior().mode()
    frames = (
        _compact_control_frames(decode.frames(0, encoded_frames))
        if fit is None
        else torch.cat(fitted, dim=1)
    )
    return _normalized_latent(vae, latent), frames


def record_transfer_plan(
    stage: PipelineStage,
    batch: Req,
    *,
    manifest: CosmosDreamsManifest,
    frames: torch.Tensor,
    source: str,
) -> None:
    total_frames = int(frames.shape[1])
    target_frame = latent_frame_count(
        total_frames, manifest.temporal_compression_factor
    )
    if target_frame > MAX_TRAINED_LATENT_FRAMES:
        stage.log_warning(
            f"{target_frame} latent frames exceed the trained Transfer horizon of "
            f"{MAX_TRAINED_LATENT_FRAMES}; quality may degrade past it."
        )
    batch.num_frames = total_frames
    batch.extra[EXTRA_PREPROCESSED_CONTROL] = [frames.unsqueeze(0)]
    chunk_pixel_frames = manifest.chunk_size * manifest.temporal_compression_factor
    batch.extra[EXTRA_TRANSFER_PLAN] = {
        "total_frames": total_frames,
        "chunk_frames": chunk_pixel_frames,
        "num_chunks": 1 + (target_frame - 1) // manifest.chunk_size,
        "stride": chunk_pixel_frames,
    }
    batch.extra[EXTRA_TARGET_LATENT_FRAMES] = target_frame
    stage.log_info(
        f"Control clip {source} ({batch.extra[EXTRA_CONTROL_HINT]}): {total_frames} "
        f"frames at {batch.extra[EXTRA_CONTROL_FPS]:.3g} fps on canvas "
        f"{batch.height}x{batch.width}, {target_frame} latent frames"
    )


class CosmosDreamsControlVideoStage(PipelineStage):
    """Start decoding the control clip and snap the canvas to its first frame."""

    parallelism_type = StageParallelismType.REPLICATED

    def __init__(
        self,
        *,
        manifest: CosmosDreamsManifest,
        canvas_tier: str,
        max_pixels: int,
        resize_mode: str = TRANSFER_RESIZE_DIRECT,
    ) -> None:
        super().__init__()
        if resize_mode not in TRANSFER_RESIZE_MODES:
            raise ValueError(
                f"resize_mode must be one of {TRANSFER_RESIZE_MODES}, got {resize_mode!r}."
            )
        self.manifest = manifest
        self.canvas_tier = canvas_tier
        self.max_pixels = max_pixels
        self.resize_mode = resize_mode

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("prompt", batch.prompt, V.string_or_list_strings)
        result.add_check("num_frames", batch.num_frames, V.positive_int)
        return result

    def _resolve_fps(self, batch: Req, local_path: str) -> float:
        if batch.sampling_params.is_explicit("fps"):
            return float(batch.fps)
        fps = read_video_fps(local_path)
        if fps is None:
            raise ValueError(
                "Could not read the frame rate of the control video; pass fps explicitly."
            )
        return fps

    def _start_control(
        self, batch: Req
    ) -> tuple[torch.Tensor | ControlClipDecode, str, float, str]:
        manifest = self.manifest
        sampling_params = batch.sampling_params
        if batch.is_warmup:
            frames = synthetic_control_frames(
                num_frames=int(batch.num_frames), height=batch.height, width=batch.width
            )
            return (
                frames,
                manifest.control_contract.hints[0],
                float(batch.fps),
                "<warmup>",
            )
        control_path = sampling_params.resolved_control_path
        hint = sampling_params.resolved_control_hint
        allowed_hints = manifest.control_contract.hints
        if hint not in allowed_hints:
            raise ValueError(
                f"Checkpoint {manifest.checkpoint_id} accepts control hints {list(allowed_hints)}, got {hint!r}."
            )
        # The rollout never uses more than num_frames of the clip.
        decode = ControlClipDecode(
            control_path,
            max_frames=min(int(sampling_params.max_frames), int(batch.num_frames)),
        )
        try:
            fps = self._resolve_fps(batch, decode.local_path)
        except BaseException:
            decode.close()
            raise
        return decode, hint, fps, control_path

    def _resolve_canvas(
        self, batch: Req, *, hint: str, source_hw: tuple[int, int]
    ) -> None:
        direct = self.resize_mode == TRANSFER_RESIZE_DIRECT and not batch.is_warmup
        batch.extra[EXTRA_CONTROL_RESIZE_MODE] = (
            TRANSFER_RESIZE_DIRECT if direct else TRANSFER_RESIZE_CENTER_CROP
        )
        if batch.sampling_params.canvas_from_control:
            if direct:
                canvas_width, canvas_height, distortion = select_direct_canvas(
                    height=source_hw[0], width=source_hw[1], tier=self.canvas_tier
                )
            else:
                canvas_width, canvas_height = closest_canvas(
                    height=source_hw[0], width=source_hw[1], tier=self.canvas_tier
                )
            batch.height, batch.width = canvas_height, canvas_width
        elif direct:
            distortion = check_direct_distortion(
                source_hw=source_hw, canvas_hw=(batch.height, batch.width)
            )
        if direct:
            self.log_info(
                f"Direct resize {source_hw[1]}x{source_hw[0]} -> {batch.width}x{batch.height} "
                f"({distortion:.2%} aspect distortion, {hint})"
            )

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        clip, hint, fps, control_path = self._start_control(batch)
        try:
            return self._place_control(
                batch, clip, hint=hint, fps=fps, control_path=control_path
            )
        except BaseException:
            if isinstance(clip, ControlClipDecode):
                clip.close()
            raise

    def _place_control(
        self,
        batch: Req,
        clip: torch.Tensor | ControlClipDecode,
        *,
        hint: str,
        fps: float,
        control_path: str,
    ) -> Req:
        manifest = self.manifest
        decoding = isinstance(clip, ControlClipDecode)
        source_hw = (
            clip.source_hw if decoding else (int(clip.shape[2]), int(clip.shape[3]))
        )
        self._resolve_canvas(batch, hint=hint, source_hw=source_hw)
        batch.fps = int(round(fps))
        batch.extra[EXTRA_CONTROL_FPS] = fps
        batch.extra[EXTRA_CONTROL_HINT] = hint
        batch.extra[EXTRA_CONTROL_SOURCE_HW] = source_hw
        batch.extra[EXTRA_GEOMETRY] = resolve_geometry(
            height=batch.height,
            width=batch.width,
            manifest=manifest,
            max_pixels=self.max_pixels,
        )
        if decoding:
            batch.extra[EXTRA_CONTROL_DECODE] = clip
            return batch
        total_frames = control_frames_used(
            int(clip.shape[1]),
            requested_frames=int(batch.num_frames),
            manifest=manifest,
        )
        fit = control_fit(batch, source_hw)
        fitted_frames = (
            clip[:, :total_frames]
            if fit is None
            else _fit_control_in_chunks(
                lambda start, stop: clip[:, start:stop],
                total_frames,
                fit=fit,
                chunk_frames=manifest.temporal_compression_factor,
            )
        )
        record_transfer_plan(
            self,
            batch,
            manifest=manifest,
            frames=fitted_frames,
            source=control_path,
        )
        return batch


class CosmosDreamsTransferPrepareStage(PipelineStage):
    """Fit the control clip to the canvas and VAE-encode it; format and tokenize
    the prompt."""

    parallelism_type = StageParallelismType.REPLICATED

    def __init__(
        self,
        *,
        vae: Any,
        tokenizer: Any,
        manifest: CosmosDreamsManifest,
        emphasize_control_default: bool | None = None,
    ) -> None:
        super().__init__()
        self.vae = vae
        self.tokenizer = tokenizer
        self.manifest = manifest
        # Request default for the control-adherence sentence; None follows the artifact.
        self.emphasize_control_default = emphasize_control_default

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("geometry", batch.extra.get(EXTRA_GEOMETRY), V.not_none)
        result.add_check(
            "control_clip",
            batch.extra.get(
                EXTRA_CONTROL_DECODE, batch.extra.get(EXTRA_PREPROCESSED_CONTROL)
            ),
            V.not_none,
        )
        return result

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        return [ComponentUse(self._component_stage_name(stage_name), "vae")]

    def _format_prompt(self, batch: Req, geometry: CosmosDreamsGeometry) -> str:
        emphasize = batch.sampling_params.emphasize_control_in_prompt
        if emphasize is None:
            emphasize = self.emphasize_control_default
        if emphasize is None:
            emphasize = self.manifest.control_contract.emphasize_control_in_prompt
        return format_transfer_prompt(
            single_prompt(batch.prompt),
            hint=batch.extra[EXTRA_CONTROL_HINT],
            fps=int(batch.fps),
            num_frames=int(batch.num_frames),
            height=geometry.height,
            width=geometry.width,
            emphasize_control=emphasize,
        )

    def _encode_control(self, batch: Req, device: torch.device) -> torch.Tensor:
        float32_normalization = (
            batch.extra[EXTRA_CONTROL_RESIZE_MODE] == TRANSFER_RESIZE_DIRECT
        )
        decode: ControlClipDecode | None = batch.extra.pop(EXTRA_CONTROL_DECODE, None)
        if decode is None:
            return encode_control_latent(
                self.vae,
                batch.extra[EXTRA_PREPROCESSED_CONTROL][0][0],
                device=device,
                float32_normalization=float32_normalization,
            )
        latent = None
        try:
            fit = control_fit(batch, decode.source_hw)
            # One-frame chunks use every whole VAE group, longer ones trim at the clip end.
            if self.manifest.chunk_size == 1 and streams_control_encode(self.vae):
                latent, frames = encode_decoding_control_latent(
                    self.vae,
                    decode,
                    fit=fit,
                    device=device,
                    float32_normalization=float32_normalization,
                )
            total_frames = control_frames_used(
                decode.wait(),
                requested_frames=int(batch.num_frames),
                manifest=self.manifest,
            )
            if latent is None:
                # Trimmed first: a frame the rollout never sees is not resized.
                frames = (
                    _compact_control_frames(decode.frames(0, total_frames))
                    if fit is None
                    else _fit_control_in_chunks(
                        decode.frames,
                        total_frames,
                        fit=fit,
                        chunk_frames=self.manifest.temporal_compression_factor,
                    )
                )
        finally:
            decode.close()
        if int(frames.shape[1]) != total_frames:
            raise ValueError(
                f"The control encode covered {int(frames.shape[1])} frames but the "
                f"rollout of this clip uses {total_frames}."
            )
        if latent is not None:
            self.log_info("Encoded the control clip while it decoded")
        record_transfer_plan(
            self, batch, manifest=self.manifest, frames=frames, source=decode.path
        )
        if latent is None:
            latent = encode_control_latent(
                self.vae,
                frames,
                device=device,
                float32_normalization=float32_normalization,
            )
        return latent

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        device = get_local_torch_device()
        geometry: CosmosDreamsGeometry = batch.extra[EXTRA_GEOMETRY]
        with self.use_declared_component(component_name="vae", module=self.vae):
            latent = self._encode_control(batch, device)
        target_frame: int = batch.extra[EXTRA_TARGET_LATENT_FRAMES]

        # After the encode: the prompt states the clip's length, which a clip
        # that was still decoding only has now.
        prompt = self._format_prompt(batch, geometry)
        self.log_info(f"Prompt: {prompt}")
        text_ids, text_mask = tokenize_dreams_prompt(
            self.tokenizer, prompt, device=device, system_prompt=TRANSFER_SYSTEM_PROMPT
        )
        expected = (
            1,
            latent.shape[1],
            target_frame,
            geometry.latent_height,
            geometry.latent_width,
        )
        if tuple(latent.shape) != expected:
            raise ValueError(
                "Encoded control clip does not match the resolved geometry: "
                f"expected {expected}, got {tuple(latent.shape)}."
            )
        batch.extra[EXTRA_CONTROL_LATENT] = latent
        batch.extra[EXTRA_TEXT_IDS] = text_ids
        batch.extra[EXTRA_TEXT_MASK] = text_mask
        batch.raw_latent_shape = expected
        self.log_info(
            f"Prepared Cosmos-Dreams-Transfer request: {geometry.height}x{geometry.width}, "
            f"{target_frame} latent frames, {text_ids.shape[1]} text tokens"
        )
        return batch


class _TransferRolloutContext(msgspec.Struct):
    """Per-request constants shared by every chunk of one rollout."""

    text_kv: list[KVPair]
    fps: float
    tokens_per_frame: int
    latent_channels: int
    geometry: CosmosDreamsGeometry
    device: torch.device
    dtype: torch.dtype

    @property
    def text_length(self) -> int:
        return int(self.text_kv[0][0].shape[1])


class CosmosDreamsTransferRolloutStage(CosmosDreamsRolloutStage):
    """Chunked denoising against committed control and clean-RGB K/V history."""

    def __init__(
        self,
        *,
        transformer: CosmosDreamsTransformer,
        scheduler: FlowMatchEulerDiscreteScheduler,
        manifest: CosmosDreamsManifest,
        history_profile: CosmosDreamsTransferHistoryProfile | None = None,
    ) -> None:
        super().__init__(
            transformer=transformer, scheduler=scheduler, manifest=manifest
        )
        if manifest.conditioning_mode != CONTROL_VIDEO_CONDITIONING_MODE:
            raise ValueError(
                "CosmosDreamsTransferRolloutStage needs a control_video checkpoint, got "
                f"{manifest.conditioning_mode!r}."
            )
        self.history_profile = history_profile or CosmosDreamsTransferHistoryProfile(
            history_mode="full", window_frames=None, sink_frames=0
        )

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("text_ids", batch.extra.get(EXTRA_TEXT_IDS), V.is_tensor)
        result.add_check(
            "control_latent", batch.extra.get(EXTRA_CONTROL_LATENT), V.is_tensor
        )
        return result

    def _commit(
        self,
        context: _TransferRolloutContext,
        history: CosmosDreamsKVHistory,
        latent: torch.Tensor,
        *,
        frame_start: int,
        keep_entries: int | None,
    ) -> None:
        # The history helper counts frames; here one entry is one control or
        # RGB latent, so the profile hands over entry counts.
        commit_clean_kv(
            self.transformer,
            latent,
            history=history,
            dtype=context.dtype,
            tokens_per_frame=context.tokens_per_frame,
            window_frames=keep_entries,
            text_length=context.text_length,
            frame_start=frame_start,
            fps=context.fps,
        )

    def _rollout(self, batch: Req) -> torch.Tensor:
        manifest = self.manifest
        device = get_local_torch_device()
        text_kv, _ = self.transformer.encode_und_kv(
            batch.extra[EXTRA_TEXT_IDS], batch.extra[EXTRA_TEXT_MASK]
        )
        geometry: CosmosDreamsGeometry = batch.extra[EXTRA_GEOMETRY]
        context = _TransferRolloutContext(
            text_kv=text_kv,
            fps=float(batch.extra[EXTRA_CONTROL_FPS]),
            tokens_per_frame=geometry.vision_tokens_per_frame,
            latent_channels=self.transformer.latent_channel,
            geometry=geometry,
            device=device,
            dtype=torch.bfloat16,
        )
        control: torch.Tensor = batch.extra[EXTRA_CONTROL_LATENT].to(
            device=device, dtype=context.dtype
        )
        target_frame: int = batch.extra[EXTRA_TARGET_LATENT_FRAMES]
        seed = batch.seed
        if not isinstance(seed, int):
            raise ValueError(
                f"Cosmos-Dreams requires a single integer seed, got {seed!r}."
            )

        profile = self.history_profile
        if profile.window_frames is not None and target_frame > profile.window_frames:
            self.log_info(
                f"Rollout of {target_frame} latent frames exceeds the sliding history of "
                f"{profile.window_frames} frames ({profile.sink_frames} pinned); older "
                "control/RGB pairs are evicted once it fills."
            )
        # Every latent frame commits two entries, its control and its RGB; the
        # control commit keeps the longer tail of the two.
        history = new_kv_history(
            text_kv,
            tokens_per_frame=context.tokens_per_frame,
            sink_frames=profile.sink_entries,
            window_frames=profile.entries_after_control_commit(),
            chunk_frames=manifest.chunk_size,
            rollout_frames=2 * target_frame,
        )
        latents: list[torch.Tensor] = []
        for chunk_start, chunk_end in iter_ar_chunk_ranges(
            0, target_frame, manifest.chunk_size
        ):
            self._commit(
                context,
                history,
                control[:, :, chunk_start:chunk_end],
                frame_start=chunk_start,
                keep_entries=profile.entries_after_control_commit(),
            )
            generator = torch.Generator(device=device).manual_seed(seed + chunk_start)
            # The reference draws checkpoint-dtype noise, then promotes it to fp32.
            noise = torch.randn(
                (
                    1,
                    context.latent_channels,
                    chunk_end - chunk_start,
                    geometry.latent_height,
                    geometry.latent_width,
                ),
                generator=generator,
                device=device,
                dtype=context.dtype,
            )
            clean_chunk = run_fixed_step_sde(
                self.transformer,
                self.schedules,
                noise,
                t_list=manifest.t_list,
                seed=seed,
                frame_start=chunk_start,
                dtype=context.dtype,
                text_length=context.text_length,
                fps=context.fps,
                kv_slots=history.slots(
                    (chunk_end - chunk_start) * context.tokens_per_frame
                ),
            )
            for local_idx, frame_idx in iter_clean_commit_frames(
                chunk_start, chunk_end, target_frame=target_frame
            ):
                self._commit(
                    context,
                    history,
                    clean_chunk[:, :, local_idx : local_idx + 1],
                    frame_start=frame_idx,
                    keep_entries=profile.entries_after_rgb_commit(),
                )
            latents.append(clean_chunk)
            self.log_info(
                f"Committed latent frames [{chunk_start}, {chunk_end}) of {target_frame}"
            )
        return torch.cat(latents, dim=2)


class CosmosDreamsTransferDecodingStage(Cosmos3DecodingStage):
    """Cosmos3 decoding plus the optional restore of a directly resized clip to the
    control video's own size (``transfer_output_size="original"``)."""

    @staticmethod
    def _transfer_display_is_composed(batch: Req) -> bool:
        # The rollout decodes exactly the plan's frames and no source video is
        # kept for ``show_input``, so only these two options touch the output.
        return (
            batch.sampling_params.show_control_condition
            or batch.sampling_params.transfer_output_size == TRANSFER_OUTPUT_ORIGINAL
        )

    @staticmethod
    def _compose_transfer_display(output: torch.Tensor, batch: Req) -> torch.Tensor:
        output = Cosmos3DecodingStage._compose_transfer_display(output, batch)
        if batch.sampling_params.transfer_output_size != TRANSFER_OUTPUT_ORIGINAL:
            return output
        return restore_transfer_output_size(
            output,
            original_hw=batch.extra[EXTRA_CONTROL_SOURCE_HW],
            model_hw=(int(batch.height), int(batch.width)),
        )

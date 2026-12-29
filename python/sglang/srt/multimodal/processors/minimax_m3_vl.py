# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
"""HF processor classes live in sglang.srt.configs.minimax_vl_processor to avoid circular imports with model classes."""

import asyncio
import dataclasses
import io
import itertools
import math
import struct
import sys
from array import array
from contextlib import nullcontext
from functools import cached_property, partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import msgspec
import torch
import torchvision
import torchvision.transforms.v2.functional as tvF
from PIL import ExifTags, Image
from torchvision.transforms import InterpolationMode

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalProcessorOutput
from sglang.srt.models.minimax_m3_vl import MiniMaxM3SparseForConditionalGeneration
from sglang.srt.multimodal.cache import (
    MediaSnapshot,
    build_artifact_key,
    build_processor_fingerprint,
    metadata_item_hash,
    parse_content_hash,
    resolve_multimodal_item_identity,
    snapshot_media,
)
from sglang.srt.multimodal.cache.identity import next_uncached_identity
from sglang.srt.multimodal.media_budget import (
    decoding_admitted_media,
    decoding_admitted_media_buffers,
)
from sglang.srt.multimodal.media_errors import media_load_error
from sglang.srt.multimodal.media_io import (
    CLIENT_MEDIA_EXCEPTIONS,
    ImageData,
    VideoData,
    load_image,
    smart_to_rgb,
)
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.qwen_vl import smart_resize

# Per-request media limits; requests outside them are rejected with HTTP 400.
MAX_IMAGE_PIXELS = 12845056
MAX_VIDEO_PIXELS = 301056000
MIN_VIDEO_FPS = 0.2
MAX_VIDEO_FPS = 5.0
# Per the MiniMax-M3 size spec; an image without max_long_side_pixel uses the default.
MIN_SHORT_SIDE = 112
MIN_LONG_SIDE_PIXEL = 112
MAX_LONG_SIDE_PIXEL = 3584
MAX_ASPECT_RATIO = 200
DEFAULT_IMAGE_LONG_SIDE = 2016


def _compute_aligned_size(
    height: int, width: int, factor: int, max_long_side_pixel: int
) -> Tuple[int, int]:
    # Returns (height, width): shrink the long side to the cap (max_long_side_pixel
    # rounded down to factor), else enlarge a short side below MIN_SHORT_SIDE;
    # the cap wins when an extreme aspect ratio cannot satisfy both.
    ratio = max(height, width) / min(height, width)
    if ratio > MAX_ASPECT_RATIO:
        raise ValueError(
            f"media aspect ratio must be <= {MAX_ASPECT_RATIO}, got {ratio:.1f}"
        )
    cap = max_long_side_pixel - max_long_side_pixel % factor
    if max(height, width) > cap:
        beta = cap / max(height, width)
    elif min(height, width) < MIN_SHORT_SIDE:
        beta = min(MIN_SHORT_SIDE / min(height, width), cap / max(height, width))
    else:
        beta = 1.0
    return (
        max(factor, round(height * beta / factor) * factor),
        max(factor, round(width * beta / factor) * factor),
    )


def _check_max_long_side_pixel(value: Any, factor: int) -> Optional[int]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not MIN_LONG_SIDE_PIXEL <= value <= MAX_LONG_SIDE_PIXEL
        or value % factor
    ):
        raise ValueError(
            f"max_long_side_pixel must be a multiple of {factor} in "
            f"[{MIN_LONG_SIDE_PIXEL}, {MAX_LONG_SIDE_PIXEL}], got {value!r}"
        )
    return value


def _check_video_fps(value: Any) -> Optional[float]:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not MIN_VIDEO_FPS <= value <= MAX_VIDEO_FPS
    ):
        raise ValueError(
            f"video fps must be in [{MIN_VIDEO_FPS}, {MAX_VIDEO_FPS}], got {value!r}"
        )
    return float(value)


def _max_long_side_pixel(item: Any) -> Any:
    if isinstance(item, (ImageData, VideoData)):
        return item.max_long_side_pixel
    if isinstance(item, dict):
        return item.get("max_long_side_pixel")
    return None


def _video_fps(item: Any) -> Any:
    # The chat template path carries per-video fps in preprocess_kwargs.
    if isinstance(item, VideoData):
        return (item.preprocess_kwargs or {}).get("fps")
    if isinstance(item, dict):
        fps = item.get("fps")
        return (
            fps if fps is not None else (item.get("preprocess_kwargs") or {}).get("fps")
        )
    return None


def _check_video_pixels(num_frames: int, height: int, width: int) -> None:
    total = num_frames * height * width
    if total > MAX_VIDEO_PIXELS:
        raise ValueError(
            f"video pixels exceed {MAX_VIDEO_PIXELS}, got {total} "
            f"({num_frames} frames of {width}x{height})"
        )


def _compute_sampled_frame_indices(
    total_frames: int,
    video_fps: float,
    fps: float,
    max_frames: Optional[int] = None,
) -> List[int]:
    """Frame indices must match SFT extract_frame.py constant-mode sampling (>=1/fps apart, always keep last) or eval diverges from training."""
    if total_frames <= 0 or video_fps <= 0 or fps <= 0:
        return [0] if total_frames > 0 else []

    read_time_interval = 1.0 / fps
    eps = 1e-4

    indices: List[int] = []
    prev_kept_ts = -float("inf")
    while True:
        if not indices:
            target_frame = 0
        else:
            target_ts = prev_kept_ts + read_time_interval - eps
            target_frame = math.ceil(target_ts * video_fps)
            target_frame = max(target_frame, indices[-1] + 1)
        if target_frame >= total_frames:
            break
        indices.append(target_frame)
        prev_kept_ts = target_frame / video_fps

    last_frame_idx = total_frames - 1
    last_ts = last_frame_idx / video_fps
    if indices and indices[-1] != last_frame_idx and last_ts - prev_kept_ts > eps:
        indices.append(last_frame_idx)

    if not indices:
        indices = [0]
    if max_frames is not None and len(indices) > max_frames > 0:
        last = indices[-1]
        if max_frames == 1:
            # max_frames == 1 would divide by (max_frames - 1) == 0 below; keep only the last frame.
            indices = [last]
        else:
            step = len(indices) / (max_frames - 1)
            indices = [indices[int(i * step)] for i in range(max_frames - 1)]
            indices.append(last)
    return indices


def sample_video_frames(
    vr,
    *,
    image_factor: int,
    max_size: Tuple[int, int],
    fps: Optional[float] = None,
    frame_max_size: Optional[int] = None,
    max_frames: Optional[int] = None,
    resize_fn=None,
    max_long_side_pixel: Optional[int] = None,
) -> Tuple[torch.Tensor, dict]:
    if fps is None:
        fps = 1.0
    if frame_max_size is None:
        frame_max_size = max_size[0]
    if fps <= 0:
        raise ValueError(f"video fps must be > 0, got {fps}")

    def resized_hw(height, width, default_long_side):
        return _compute_aligned_size(
            height, width, image_factor, max_long_side_pixel or default_long_side
        )

    def resize(video_tchw, size):
        if resize_fn is not None:
            return resize_fn(video_tchw, size)
        return torchvision.transforms.functional.resize(
            video_tchw, list(size), interpolation=InterpolationMode.BICUBIC
        )

    if isinstance(vr, torch.Tensor):
        video_tchw = vr
        num_frames, _, height, width = video_tchw.shape
        resized_size = resized_hw(height, width, max(max_size))
        _check_video_pixels(num_frames, *resized_size)
        resized = resize(video_tchw, resized_size)
        return resized, {
            "total_num_frames": resized.shape[0],
            "fps": None,
            "frames_indices": None,
        }

    total_frames = len(vr)
    video_fps = vr.avg_fps
    if video_fps <= 0 or total_frames <= 0:
        raise ValueError(
            f"Invalid video metadata: fps={video_fps}, frames={total_frames}"
        )
    indices = _compute_sampled_frame_indices(total_frames, video_fps, fps, max_frames)
    # Reject oversized videos before decoding the sampled frames.
    _check_video_pixels(len(indices), *resized_hw(*vr.frame_shape, frame_max_size))

    video_tchw = vr.get_frames_as_tensor(indices)
    video_tchw = video_tchw.permute(0, 3, 1, 2).float()
    # Container metadata may ignore rotation; size from the decoded frames.
    _, _, height, width = video_tchw.shape
    resized_size = resized_hw(height, width, frame_max_size)
    _check_video_pixels(len(indices), *resized_size)
    resized = resize(video_tchw, resized_size)
    return resized, {
        "total_num_frames": total_frames,
        "fps": video_fps,
        "frames_indices": indices,
    }


def video_resize_config(video_processor) -> Tuple[int, Tuple[int, int]]:
    image_factor = video_processor.patch_size * video_processor.merge_size
    # Newer M3 video processors expose max_pixels (area) instead of max_size; derive an equivalent (max_w, max_h) cap.
    max_size = getattr(video_processor, "max_size", None)
    if max_size is None:
        max_pixels = getattr(video_processor, "max_pixels", None)
        if max_pixels is not None:
            side = int(math.isqrt(int(max_pixels)))
            side -= side % image_factor
            max_size = (side, side)
        else:
            max_size = video_processor._max_size_from_size(video_processor.size)
    assert max_size is not None, "video processor max_size is required"
    return image_factor, max_size


_RESIZE_ONLY_IMAGE_KEYS = frozenset(
    {"do_resize", "max_pixels", "min_pixels", "max_size"}
)


class _ImagePlan(msgspec.Struct, frozen=True):
    snapshot: MediaSnapshot
    method: str
    height: int
    width: int
    grid: List[int]
    key: str
    item_hash: int


def _read_pil_exif_orientation(image: Image.Image) -> int:
    try:
        orientation = image.getexif().get(ExifTags.Base.Orientation, 1)
    except Exception:
        return 1
    return orientation if orientation in (2, 3, 4, 5, 6, 7, 8) else 1


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_ORIENTATION_TEXT_KEYWORDS = frozenset(
    {b"XML:com.adobe.xmp", b"Raw profile type exif"}
)


def _read_png_header_exif_orientation(data: bytes) -> Optional[int]:
    """Extract PNG eXIf orientation without decompressing IDAT pixels.

    Matches Pillow's Image.getexif() precedence: an explicit Orientation tag in
    ``eXIf`` takes precedence over XMP and ``Raw profile type exif`` text
    chunks, while missing Orientation alongside either text chunk returns ``None``
    so callers conservatively fall back to full decode instead of diverging.
    """
    if not data.startswith(_PNG_SIGNATURE):
        return None
    pos = len(_PNG_SIGNATURE)
    end = len(data)
    explicit_exif_orientation: Optional[int] = None
    has_supplementary_exif_text = False
    while pos + 12 <= end:
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        payload_start = pos + 8
        payload_end = payload_start + length
        next_pos = payload_end + 4
        if next_pos > end:
            return None
        if chunk_type == b"eXIf":
            try:
                exif = Image.Exif()
                exif.load(b"Exif\x00\x00" + data[payload_start:payload_end])
            except Exception:
                return None
            if ExifTags.Base.Orientation in exif:
                val = exif[ExifTags.Base.Orientation]
                explicit_exif_orientation = val if val in (2, 3, 4, 5, 6, 7, 8) else 1
        elif chunk_type in (b"tEXt", b"zTXt", b"iTXt"):
            payload = data[payload_start:payload_end]
            sep = payload.find(b"\x00")
            if sep > 0 and payload[:sep] in _PNG_ORIENTATION_TEXT_KEYWORDS:
                has_supplementary_exif_text = True
        elif chunk_type == b"IEND":
            if explicit_exif_orientation is not None:
                return explicit_exif_orientation
            return None if has_supplementary_exif_text else 1
        pos = next_pos
    return None


def _read_header_exif_orientation(data: bytes, image: Image.Image) -> Optional[int]:
    """Read EXIF orientation from image headers without materializing pixels."""
    fmt = (image.format or "").upper()
    if fmt == "PNG":
        return _read_png_header_exif_orientation(data)
    if fmt in ("JPEG", "WEBP"):
        return _read_pil_exif_orientation(image)
    if fmt in ("GIF", "BMP"):
        return 1
    if fmt == "TIFF":
        tag_v2 = getattr(image, "tag_v2", None)
        raw_tag = tag_v2.get(ExifTags.Base.Orientation) if tag_v2 is not None else None
        if raw_tag in (2, 3, 4, 5, 6, 7, 8):
            # Pillow's libtiff decoder applies orientation during open/load and
            # clears Orientation on load(); fall back so header/full never diverge.
            return None
        if raw_tag is None and _read_pil_exif_orientation(image) != 1:
            return None
        return 1
    return None


def _image_options(item: Any) -> dict:
    if isinstance(item, ImageData):
        return dict(item.preprocess_kwargs or {})
    if isinstance(item, dict) and "format" not in item:
        opts = dict(item.get("preprocess_kwargs") or {})
        for k in _RESIZE_ONLY_IMAGE_KEYS:
            if k in item and k not in opts:
                opts[k] = item[k]
        return opts
    return {}


def _normalize_image_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Canonicalize sequence/scalar types so tuples and JSON lists hash identically."""
    normalized = dict(config or {})
    max_size = normalized.get("max_size")
    if isinstance(max_size, (list, tuple)):
        normalized["max_size"] = [
            int(side) if isinstance(side, int) and not isinstance(side, bool) else side
            for side in max_size
        ]
    for key in ("image_mean", "image_std"):
        val = normalized.get(key)
        if isinstance(val, (list, tuple)):
            normalized[key] = [
                (
                    float(x)
                    if isinstance(x, (int, float)) and not isinstance(x, bool)
                    else x
                )
                for x in val
            ]
    rescale_factor = normalized.get("rescale_factor")
    if isinstance(rescale_factor, (int, float)) and not isinstance(
        rescale_factor, bool
    ):
        normalized["rescale_factor"] = float(rescale_factor)
    return normalized


def _strip_resize_only_image_kwargs(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {k: v for k, v in (config or {}).items() if k not in _RESIZE_ONLY_IMAGE_KEYS}


def _validate_pixel_bound(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _plan_image_resize(
    width: int,
    height: int,
    *,
    limit: Optional[int],
    option: dict,
    factor: int,
    max_pixels: Optional[int],
    default_max_size: Any = None,
) -> Tuple[str, int, int]:
    if option.get("do_resize") is False:
        if any(side <= 0 or side % factor for side in (width, height)):
            raise ValueError(
                "MiniMax image do_resize=false requires width and height divisible "
                f"by patch_size * spatial_merge_size ({factor}), got {(width, height)}"
            )
        method, new_height, new_width = "native", height, width
    else:
        image_max_pixels = option.get("max_pixels", max_pixels)
        image_min_pixels = option.get("min_pixels")
        if image_max_pixels is not None:
            image_max_pixels = _validate_pixel_bound("max_pixels", image_max_pixels)
        if image_min_pixels is not None:
            image_min_pixels = _validate_pixel_bound("min_pixels", image_min_pixels)
        if (
            image_min_pixels is not None
            and image_max_pixels is not None
            and image_min_pixels > image_max_pixels
        ):
            raise ValueError(
                f"min_pixels ({image_min_pixels}) cannot exceed max_pixels ({image_max_pixels})"
            )
        max_size = option.get("max_size", default_max_size)
        if limit is None and max_size is not None:
            limit = _check_max_long_side_pixel(
                max(max_size) if isinstance(max_size, (list, tuple)) else max_size,
                factor,
            )
        if limit is None and (
            image_max_pixels is not None or image_min_pixels is not None
        ):
            resize_kwargs: Dict[str, Any] = {"factor": factor}
            if image_min_pixels is not None:
                resize_kwargs["min_pixels"] = image_min_pixels
            resize_kwargs["max_pixels"] = (
                image_max_pixels if image_max_pixels is not None else MAX_IMAGE_PIXELS
            )
            new_height, new_width = smart_resize(
                height=height, width=width, **resize_kwargs
            )
            method = "max_pixels"
        else:
            new_height, new_width = _compute_aligned_size(
                height,
                width,
                factor,
                DEFAULT_IMAGE_LONG_SIDE if limit is None else limit,
            )
            method = "long_side"

    if new_height <= 0 or new_width <= 0:
        raise ValueError(
            f"resized image dimensions must be positive, got {new_width}x{new_height}"
        )
    if new_height * new_width > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"image pixels exceed {MAX_IMAGE_PIXELS}, got {new_height * new_width} "
            f"({new_width}x{new_height})"
        )
    return method, new_height, new_width


def _apply_planned_image_resize(
    image: Image.Image, method: str, new_height: int, new_width: int
) -> Image.Image:
    if method == "native":
        return image
    if method == "max_pixels":
        pixels = tvF.pil_to_tensor(image)
        if (new_height, new_width) == tuple(pixels.shape[-2:]):
            return image
        resized = tvF.resize(
            pixels.unsqueeze(0),
            [new_height, new_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        )
        return Image.fromarray(resized[0].permute(1, 2, 0).numpy())
    if (new_width, new_height) == image.size:
        return image
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


def resize_images_for_request(
    images: list,
    image_data: list,
    *,
    image_processor,
    max_pixels: Optional[int],
    default_max_size: Any = None,
    default_options: Optional[Dict[str, Any]] = None,
) -> list:
    # The HF image processor takes one resize setting per call, so every image
    # is resized here; one without the option uses DEFAULT_IMAGE_LONG_SIDE,
    # or the HF area cap when the server sets an image max_pixels.
    factor = image_processor.patch_size * image_processor.merge_size
    base_opts = {
        k: v for k, v in (default_options or {}).items() if k in _RESIZE_ONLY_IMAGE_KEYS
    }
    items = list(image_data or [])
    limits = [
        _check_max_long_side_pixel(_max_long_side_pixel(item), factor) for item in items
    ]
    per_item_opts = [_image_options(item) for item in items]
    if len(limits) != len(images):
        if any(limit is not None for limit in limits) or any(per_item_opts):
            raise ValueError(
                f"per-image options need one loaded image per image item, "
                f"got {len(images)} images for {len(limits)} items"
            )
        limits = [None] * len(images)
        options = [dict(base_opts) for _ in images]
    else:
        options = [{**base_opts, **opt} for opt in per_item_opts]
    resized = []
    for image, limit, option in zip(images, limits, options):
        if not isinstance(image, Image.Image):
            raise ValueError(
                f"max_long_side_pixel requires raw image input, got "
                f"{type(image).__name__}"
            )
        width, height = image.size
        method, new_height, new_width = _plan_image_resize(
            width,
            height,
            limit=limit,
            option=option,
            factor=factor,
            max_pixels=max_pixels,
            default_max_size=default_max_size,
        )
        resized.append(
            _apply_planned_image_resize(image, method, new_height, new_width)
        )
    return resized


def expand_media_tokens(
    ids: List[int], replacements: Dict[int, List[List[int]]], *, im_start_id: int
) -> List[int]:
    output = []
    consumed = dict.fromkeys(replacements, 0)
    pos = 0
    while pos < len(ids):
        # Already expanded media must match its processed grid exactly.
        for token, chunks in replacements.items():
            index = consumed[token]
            if (
                index < len(chunks)
                and ids[pos : pos + len(chunks[index])] == chunks[index]
            ):
                chunk = chunks[index]
                output.extend(chunk)
                consumed[token] += 1
                pos += len(chunk)
                break
        else:
            token = ids[pos]
            if token == im_start_id:
                raise ValueError(
                    "Expanded media tokens do not match the processed media"
                )
            if token in replacements:
                index = consumed[token]
                if index >= len(replacements[token]):
                    raise ValueError("More media placeholders than supplied media")
                output.extend(replacements[token][index])
                consumed[token] += 1
                pos += 1
                continue
            output.append(token)
            pos += 1
    if any(consumed[token] != len(chunks) for token, chunks in replacements.items()):
        raise ValueError("Supplied media is missing a matching placeholder")
    return output


def video_frame_timestamps(
    metadata: dict, num_frames: int, temporal_patch_size: int
) -> Optional[List[float]]:
    fps = metadata.get("fps")
    indices = metadata.get("frames_indices")
    if fps is None or indices is None:
        return None
    return [
        indices[min(frame * temporal_patch_size, len(indices) - 1)] / fps
        for frame in range(num_frames)
    ]


def preprocess_for_encoder(
    items: list, modality: Modality, *, processor, mm_process_config: dict
) -> dict:
    if modality == Modality.IMAGE:
        return _preprocess_images_for_encoder(
            items, processor=processor, image_config=mm_process_config.get("image", {})
        )
    if modality == Modality.VIDEO:
        return _preprocess_videos_for_encoder(
            items, processor=processor, video_config=mm_process_config.get("video", {})
        )
    raise ValueError(f"MiniMax-M3 does not accept {modality.name.lower()} input")


def _preprocess_images_for_encoder(items: list, *, processor, image_config: dict):
    image_config = _normalize_image_config(image_config)
    images = [item["image"] if isinstance(item, dict) else item for item in items]
    resized = resize_images_for_request(
        images,
        items,
        image_processor=processor.image_processor,
        max_pixels=image_config.get("max_pixels"),
        default_max_size=image_config.get("max_size"),
        default_options=image_config,
    )
    call_cfg = _strip_resize_only_image_kwargs(image_config)
    return processor.image_processor(
        images=resized, return_tensors="pt", **{**call_cfg, "do_resize": False}
    )


def _preprocess_videos_for_encoder(items: list, *, processor, video_config: dict):
    video_config = dict(video_config)
    default_fps = video_config.pop("fps", None)
    frame_max_size = video_config.pop("frame_max_size", None)
    max_frames = video_config.pop("max_frames", None)
    video_processor = processor.video_processor
    image_factor, max_size = video_resize_config(video_processor)
    videos, metadata = [], []
    for item in items:
        fps = _check_video_fps(_video_fps(item))
        frames, frame_metadata = sample_video_frames(
            item["video"] if isinstance(item, dict) else item,
            image_factor=image_factor,
            max_size=max_size,
            fps=default_fps if fps is None else fps,
            frame_max_size=frame_max_size,
            max_frames=max_frames,
            resize_fn=getattr(video_processor, "resize_frames", None),
            max_long_side_pixel=_check_max_long_side_pixel(
                _max_long_side_pixel(item), image_factor
            ),
        )
        videos.append(frames)
        metadata.append(frame_metadata)
    result = video_processor(
        videos=videos, return_tensors="pt", **{"do_resize": False, **video_config}
    )
    result["video_timestamps"] = [
        video_frame_timestamps(
            frame_metadata, int(grid[0]), video_processor.temporal_patch_size
        )
        for frame_metadata, grid in zip(metadata, result["video_grid_thw"])
    ]
    return result


def _media_token_runs(input_ids: List[int], token_id: int) -> List[Tuple[int, int]]:
    runs = []
    start = None
    for pos, token in enumerate(input_ids + [None]):
        if token == token_id and start is None:
            start = pos
        elif token != token_id and start is not None:
            runs.append((start, pos - 1))
            start = None
    return runs


class MiniMaxM3VLProcessor(BaseMultimodalProcessor):
    pixel_values_in_model_dtype = True
    models = [MiniMaxM3SparseForConditionalGeneration]

    gpu_image_decode = False
    # The tokenizer process shares GPU 0 with the scheduler; long videos
    # preprocessed there run it out of memory.
    video_preprocessing_device = "cpu"

    # M3's tokenizer has no pad_token.
    tokenizer_padding = False

    IMAGE_TOKEN = "]<]image[>["
    VIDEO_TOKEN = "]<]video[>["
    IMAGE_START_TOKEN = "]<]start of image[>["
    IMAGE_END_TOKEN = "]<]end of image[>["

    @staticmethod
    def _token_id(tokenizer, token):
        token_id = tokenizer.convert_tokens_to_ids(token)
        assert token_id is not None, f"token id for {token!r} not found"
        return token_id

    @property
    def spatial_merge_size(self):
        return self._processor.image_processor.merge_size

    def _video_resize_config(self):
        return video_resize_config(self._processor.video_processor)

    def _resize_images_for_request(self, images: list, image_data: list) -> list:
        return resize_images_for_request(
            images,
            image_data,
            image_processor=self._processor.image_processor,
            max_pixels=self.image_config.get("max_pixels"),
            default_max_size=self.image_config.get("max_size"),
            default_options=self.image_config,
        )

    def _resize_loaded_media(
        self, *, images: list, videos: list, image_data: list, video_data: list
    ) -> Tuple[list, bool, list, Optional[list]]:
        # Precomputed inputs keep their own processing unless they ask for a resize.
        images_resized = bool(images) and (
            all(isinstance(image, Image.Image) for image in images)
            or any(
                _max_long_side_pixel(item) is not None or bool(_image_options(item))
                for item in image_data or []
            )
        )
        if images_resized:
            images = self._resize_images_for_request(images, image_data)
        video_metadata = None
        if videos and not any(self._is_preprocessed_input(v) for v in videos):
            videos, video_metadata = self._sample_videos(videos, video_data)
        return images, images_resized, videos, video_metadata

    def _sample_videos(self, videos: list, video_data: list) -> Tuple[list, list]:
        image_factor, max_size = self._video_resize_config()
        video_items = video_data or []
        if len(video_items) != len(videos):
            if any(
                _video_fps(item) is not None or _max_long_side_pixel(item) is not None
                for item in video_items
            ):
                raise ValueError(
                    f"per-video options need one loaded video per video item, "
                    f"got {len(videos)} videos for {len(video_items)} items"
                )
            video_items = [None] * len(videos)
        sampled = []
        for video, item in zip(videos, video_items):
            fps = _check_video_fps(_video_fps(item))
            sampled.append(
                sample_video_frames(
                    video,
                    image_factor=image_factor,
                    max_size=max_size,
                    fps=self.video_fps if fps is None else fps,
                    frame_max_size=self.video_frame_max_size,
                    max_frames=self.video_max_frames,
                    resize_fn=getattr(
                        self._processor.video_processor, "resize_frames", None
                    ),
                    max_long_side_pixel=_check_max_long_side_pixel(
                        _max_long_side_pixel(item), image_factor
                    ),
                )
            )
        frames, metadata = map(list, zip(*sampled))
        return frames, metadata

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)

        tokenizer = _processor.tokenizer
        assert tokenizer is not None, "tokenizer is required"

        self.IM_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_TOKEN)
        self.VIDEO_TOKEN_ID = self._token_id(tokenizer, self.VIDEO_TOKEN)
        self.IM_START_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_START_TOKEN)
        self.IM_END_TOKEN_ID = self._token_id(tokenizer, self.IMAGE_END_TOKEN)
        self.image_config = _normalize_image_config(self.image_config)
        self.video_fps = self.video_config.pop("fps", None)
        self.video_frame_max_size = self.video_config.pop("frame_max_size", None)
        self.video_max_frames = self.video_config.pop("max_frames", None)
        self.processor_fingerprint: Optional[str] = None
        self._requests_in_flight = 0

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.IMAGE_TOKEN,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.VIDEO_TOKEN,
            video_token_id=self.VIDEO_TOKEN_ID,
        ).build(_processor)
        self._init_media_decode_slots()

    preserve_processor_input_ids = True
    epd_prefer_tokenized_input = True
    decode_mm_metadata_by_default = True
    normalize_precomputed_embeddings = True
    processor_fingerprint: Optional[str] = None
    _requests_in_flight: int = 0

    def preprocess_fingerprint_payload(self) -> Dict[str, Any]:
        has_dtype = (
            "server_args" in self.__dict__ and self.server_args is not None
        ) or "feature_dtype" in self.__dict__
        dtype_str = str(self.feature_dtype) if has_dtype else "unknown"
        return {
            "image_config": _normalize_image_config(self.image_config),
            "feature_dtype": dtype_str,
        }

    def _ensure_processor_fingerprint(self) -> str:
        if self.processor_fingerprint is None:
            hf_cfg = self.__dict__.get("hf_config")
            self.processor_fingerprint = build_processor_fingerprint(
                self,
                hf_cfg,
                include_server_mm_config=False,
                extra={"minimax_image_artifact_version": 2},
            )
        return self.processor_fingerprint

    def _bind_cache_namespaces(self, mm_items: List[MultimodalDataItem]) -> bool:
        self._ensure_processor_fingerprint()
        return super()._bind_cache_namespaces(mm_items)

    def _chosen_load_kwargs(self, **kwargs) -> dict:
        load_kwargs = super()._chosen_load_kwargs(**kwargs)
        load_kwargs["apply_exif_orientation"] = bool(self.apply_exif_orientation)
        load_kwargs["smart_rgb_conversion"] = bool(self.smart_rgb_conversion)
        return load_kwargs

    @classmethod
    def _decode_image_data(
        cls,
        data: Any,
        *,
        discard_alpha_channel: bool = True,
        gpu_image_decode=None,
        apply_exif_orientation: Optional[bool] = None,
        smart_rgb_conversion: Optional[bool] = None,
    ):
        if isinstance(data, dict) and "format" not in data:
            if "image" in data:
                data = data["image"]
            elif "url" in data:
                data = data["url"]
        if gpu_image_decode is None:
            gpu_image_decode = cls.gpu_image_decode
        if apply_exif_orientation is None:
            apply_exif_orientation = cls.apply_exif_orientation
        if smart_rgb_conversion is None:
            smart_rgb_conversion = cls.smart_rgb_conversion
        try:
            img, _ = load_image(
                data,
                gpu_image_decode,
                apply_exif_orientation=bool(apply_exif_orientation),
            )
            if isinstance(img, torch.Tensor):
                return img
            if discard_alpha_channel:
                if smart_rgb_conversion:
                    return smart_to_rgb(img)
                if img.mode != "RGB":
                    return img.convert("RGB")
            img.load()
            return img
        except CLIENT_MEDIA_EXCEPTIONS as e:
            error, cause = media_load_error(ValueError, Modality.IMAGE, data, e)
        except Exception as e:
            error, cause = media_load_error(RuntimeError, Modality.IMAGE, data, e)
        raise error from cause

    @classmethod
    def _load_single_item(
        cls,
        data,
        modality: Modality,
        frame_count_limit=None,
        audio_sample_rate: Optional[int] = None,
        discard_alpha_channel=True,
        video_decode_device: Optional[str] = None,
        gpu_image_decode=None,
        apply_exif_orientation: Optional[bool] = None,
        smart_rgb_conversion: Optional[bool] = None,
    ):
        if modality == Modality.IMAGE and not cls._is_preprocessed_input(data):
            return cls._decode_image_data(
                data,
                discard_alpha_channel=discard_alpha_channel,
                gpu_image_decode=gpu_image_decode,
                apply_exif_orientation=apply_exif_orientation,
                smart_rgb_conversion=smart_rgb_conversion,
            )
        return super()._load_single_item(
            data,
            modality,
            frame_count_limit,
            audio_sample_rate,
            discard_alpha_channel,
            video_decode_device=video_decode_device,
            gpu_image_decode=gpu_image_decode,
        )

    @cached_property
    def feature_dtype(self) -> torch.dtype:
        return model_config_of(self.server_args).dtype

    def _postprocess_mm_items_before_transport(
        self,
        mm_items: List[MultimodalDataItem],
        *,
        images: Optional[List[Any]],
    ) -> List[MultimodalDataItem]:
        self._normalize_precomputed_embedding_items(mm_items)
        for item in mm_items:
            if (
                getattr(item, "format", None)
                == MultimodalInputFormat.PRECOMPUTED_EMBEDDING
            ):
                if (
                    isinstance(item.precomputed_embeddings, torch.Tensor)
                    and item.precomputed_embeddings.is_floating_point()
                ):
                    item.precomputed_embeddings = item.precomputed_embeddings.to(
                        self.feature_dtype
                    )
            elif (
                isinstance(item.feature, torch.Tensor)
                and item.feature.is_floating_point()
            ):
                item.feature = item.feature.to(self.feature_dtype)
        return mm_items

    def process_mm_data(
        self,
        input_text,
        images=None,
        videos=None,
        audios=None,
        input_ids=None,
        video_metadata=None,
        images_resized=False,
        processor=None,
        **kwargs,
    ):
        processor, _ = self._resolve_processor(processor)
        image_config = (
            {**_strip_resize_only_image_kwargs(self.image_config), "do_resize": False}
            if images_resized
            else self.image_config
        )
        if input_ids is None:
            return super().process_mm_data(
                input_text=input_text,
                images=images,
                videos=videos,
                audios=audios,
                processor=processor,
                processor_image_config=image_config,
                video_metadata=video_metadata,
                **kwargs,
            )
        # Tokenized prompts must retain every text token. Decoding and encoding
        # the entire prompt can change BPE boundaries and special-token IDs.
        result = {}
        if images:
            result.update(
                processor.image_processor(
                    images=images, return_tensors="pt", **image_config
                )
            )
        if videos:
            result.update(
                processor.video_processor(
                    videos=videos,
                    return_tensors="pt",
                    **{"do_resize": False, **self.video_config},
                )
            )
            if video_metadata is not None:
                from types import SimpleNamespace

                result["video_metadata"] = [
                    SimpleNamespace(**m) if isinstance(m, dict) else m
                    for m in video_metadata
                ]
        ids = torch.as_tensor(input_ids, dtype=torch.long).flatten().tolist()
        image_grids = result.get("image_grid_thw")
        video_grids = result.get("video_grid_thw")
        video_timestamps = [
            (
                None
                if metadata is None
                else video_frame_timestamps(
                    vars(metadata),
                    int(grid[0]),
                    processor.video_processor.temporal_patch_size,
                )
            )
            for grid, metadata in zip(
                [] if video_grids is None else video_grids,
                result.get("video_metadata") or itertools.repeat(None),
            )
        ]
        # Checkpoint processors may define their own __call__ without the optional
        # replace_image_token/replace_video_token hooks, so build the text here.
        replacements = {
            self.IM_TOKEN_ID: [
                self._encode_media_text(self._image_placeholder_text(grid))
                for grid in ([] if image_grids is None else image_grids)
            ],
            self.VIDEO_TOKEN_ID: [
                self._encode_media_text(self._video_placeholder_text(grid, timestamps))
                for grid, timestamps in zip(
                    [] if video_grids is None else video_grids, video_timestamps
                )
            ],
        }
        output = expand_media_tokens(
            ids, replacements, im_start_id=self.IM_START_TOKEN_ID
        )
        result["input_ids"] = torch.tensor([output], dtype=torch.long)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        return result

    @staticmethod
    def _is_raw_image_item(item: Any) -> bool:
        if isinstance(item, ImageData):
            return isinstance(item.url, (str, bytes, Image.Image))
        if isinstance(item, (str, bytes, Image.Image)):
            return True
        if (
            isinstance(item, dict)
            and "format" not in item
            and "pixel_values" not in item
        ):
            if "image" in item:
                return isinstance(item["image"], (str, bytes, Image.Image))
            if "url" in item:
                return isinstance(item["url"], (str, bytes, Image.Image))
        return False

    def _extract_content_hashes(
        self, request_obj, image_count: int
    ) -> List[Optional[str]]:
        content_hashes = getattr(request_obj, "mm_content_hashes", None)
        if content_hashes is None:
            return [None] * image_count
        if len(content_hashes) != image_count:
            raise ValueError("mm_content_hashes must align with image_data")
        return list(content_hashes)

    def _acquire_image_snapshot(
        self, source: Any, content_hash: Optional[str] = None
    ) -> Optional[MediaSnapshot]:
        expected = parse_content_hash(content_hash)
        try:
            snapshot = snapshot_media(
                source, apply_exif_orientation=bool(self.apply_exif_orientation)
            )
        except (*CLIENT_MEDIA_EXCEPTIONS, OSError, TypeError, ValueError) as exc:
            if expected is not None:
                raise ValueError(f"Error while loading image data: {exc}") from exc
            return None
        if expected is not None and expected != snapshot.content_digest:
            raise ValueError("Image content hash does not match the supplied media")
        return snapshot

    def _plan_image_from_snapshot(
        self, source: Any, snapshot: MediaSnapshot
    ) -> Optional[_ImagePlan]:
        apply_exif = bool(self.apply_exif_orientation)
        if isinstance(snapshot.data, bytes):
            try:
                with Image.open(io.BytesIO(snapshot.data)) as img:
                    width, height = img.size
                    if apply_exif:
                        raw_orientation = _read_header_exif_orientation(
                            snapshot.data, img
                        )
                        if raw_orientation is None:
                            return None
                    else:
                        raw_orientation = 1
            except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                return None
        elif isinstance(snapshot.data, Image.Image):
            width, height = snapshot.data.size
            raw_orientation = (
                _read_pil_exif_orientation(snapshot.data) if apply_exif else 1
            )
        else:
            return None

        effective_orientation = raw_orientation if apply_exif else 1
        if effective_orientation in (5, 6, 7, 8):
            width, height = height, width

        image_processor = self._processor.image_processor
        patch_size = int(image_processor.patch_size)
        factor = patch_size * int(image_processor.merge_size)
        img_cfg = _normalize_image_config(self.image_config)
        merged_option = {
            **{k: img_cfg[k] for k in _RESIZE_ONLY_IMAGE_KEYS if k in img_cfg},
            **_image_options(source),
        }
        method, new_height, new_width = _plan_image_resize(
            width,
            height,
            limit=_check_max_long_side_pixel(_max_long_side_pixel(source), factor),
            option=merged_option,
            factor=factor,
            max_pixels=img_cfg.get("max_pixels"),
            default_max_size=img_cfg.get("max_size"),
        )
        fingerprint = self._ensure_processor_fingerprint()
        key = build_artifact_key(
            snapshot.content_digest,
            modality="image",
            processor_fingerprint=fingerprint,
            preprocess_kwargs={
                **img_cfg,
                "resize": method,
                "height": new_height,
                "width": new_width,
                "exif_orientation": effective_orientation,
            },
        )
        grid = [1, new_height // patch_size, new_width // patch_size]
        return _ImagePlan(
            snapshot=snapshot,
            method=method,
            height=new_height,
            width=new_width,
            grid=grid,
            key=key,
            item_hash=metadata_item_hash(key),
        )

    def _plan_image_from_header(
        self, source: Any, content_hash: Optional[str] = None
    ) -> Optional[_ImagePlan]:
        snapshot = self._acquire_image_snapshot(source, content_hash)
        if snapshot is None:
            return None
        return self._plan_image_from_snapshot(source, snapshot)

    def _acquire_and_plan_image(
        self, source: Any, content_hash: Optional[str] = None
    ) -> Tuple[Optional[MediaSnapshot], Optional[_ImagePlan]]:
        snapshot = self._acquire_image_snapshot(source, content_hash)
        if snapshot is None:
            return None, None
        return snapshot, self._plan_image_from_snapshot(source, snapshot)

    @staticmethod
    def _reuse_snapshot_in_source(
        source: Any, snapshot_or_plan: MediaSnapshot | _ImagePlan
    ) -> Any:
        snapshot = (
            snapshot_or_plan.snapshot
            if isinstance(snapshot_or_plan, _ImagePlan)
            else snapshot_or_plan
        )
        if not isinstance(snapshot.data, (bytes, Image.Image)):
            return source
        if isinstance(source, ImageData):
            return dataclasses.replace(source, url=snapshot.data)
        if isinstance(source, dict):
            copied = dict(source)
            if "url" in copied and "image" not in copied:
                copied["url"] = snapshot.data
            else:
                copied["image"] = snapshot.data
            return copied
        if isinstance(source, (str, bytes, Image.Image)):
            return snapshot.data
        return source

    async def _resolve_image_snapshots_and_plans(
        self, image_data: list, request_obj
    ) -> Tuple[List[Optional[MediaSnapshot]], Optional[List[_ImagePlan]]]:
        content_hashes = self._extract_content_hashes(request_obj, len(image_data))
        self._ensure_processor_fingerprint()
        loop = asyncio.get_running_loop()
        io_exec = self.__dict__.get("io_executor")
        results = await asyncio.gather(
            *(
                loop.run_in_executor(io_exec, self._acquire_and_plan_image, src, ch)
                for src, ch in zip(image_data, content_hashes)
            )
        )
        snapshots = [snap for snap, _ in results]
        plans = [plan for _, plan in results]
        if any(p is None for p in plans):
            return snapshots, None
        return snapshots, list(plans)

    async def _resolve_image_plans(
        self, image_data: list, request_obj
    ) -> Optional[List[_ImagePlan]]:
        _, plans = await self._resolve_image_snapshots_and_plans(
            image_data, request_obj
        )
        return plans

    async def process_mm_data_async(
        self,
        image_data: Optional[list],
        audio_data: Optional[list],
        input_text: str | list[int],
        request_obj,
        **kwargs,
    ) -> dict:
        fallback_cache = kwargs.get("_fallback_cache")
        preacquired_snapshots = (
            fallback_cache.pop("image_snapshots", None)
            if isinstance(fallback_cache, dict)
            else None
        )
        self._requests_in_flight += 1
        try:
            return await self._process_request(
                image_data=image_data,
                audio_data=audio_data,
                input_text=input_text,
                request_obj=request_obj,
                preacquired_snapshots=preacquired_snapshots,
            )
        finally:
            self._requests_in_flight -= 1

    async def _process_request(
        self,
        *,
        image_data: Optional[list],
        audio_data: Optional[list] = None,
        input_text: str | list[int],
        request_obj,
        preacquired_snapshots: Optional[List[Optional[MediaSnapshot]]] = None,
    ) -> MultimodalProcessorOutput:
        if audio_data:
            raise ValueError("MiniMax-M3 does not accept audio input")
        video_data = getattr(request_obj, "video_data", None)
        acquired_snapshots: List[Optional[MediaSnapshot]] = []
        planned_images: Optional[List[_ImagePlan]] = None
        image_data_to_load = image_data
        if (
            image_data
            and not video_data
            and all(self._is_raw_image_item(item) for item in image_data)
        ):
            if preacquired_snapshots is not None and len(preacquired_snapshots) == len(
                image_data
            ):
                acquired_snapshots = list(preacquired_snapshots)
            else:
                (
                    acquired_snapshots,
                    planned_images,
                ) = await self._resolve_image_snapshots_and_plans(
                    image_data, request_obj
                )
            image_data_to_load = [
                self._reuse_snapshot_in_source(src, snap) if snap is not None else src
                for src, snap in zip(image_data, acquired_snapshots)
            ]

        admitted_buffers = [
            snap.data for snap in acquired_snapshots if snap is not None
        ]
        admitted_ctx = (
            decoding_admitted_media_buffers(admitted_buffers)
            if admitted_buffers
            else nullcontext()
        )
        with admitted_ctx:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data_to_load,
                video_data=video_data,
                multimodal_tokens=self.mm_tokens,
            )

        images_resized, video_metadata = False, None
        decodes_videos = bool(base_output.videos)
        # decided before the decode slot: a request that waited for it was not alone
        offload = self._requests_in_flight > 1
        async with (
            self._hold_decode_slot(base_output) if decodes_videos else nullcontext()
        ):
            if base_output.images or base_output.videos:
                resize = partial(
                    self._resize_loaded_media,
                    images=base_output.images,
                    videos=base_output.videos,
                    image_data=image_data_to_load,
                    video_data=video_data,
                )
                # On the event loop this per-image work stalls the other requests;
                # a lone request skips the worker round trip, which costs it latency.
                if offload and decodes_videos:
                    # one video request decodes at a time, as on the event loop
                    resized = await self.video_preprocess_executor.run_to_completion(
                        resize
                    )
                elif offload:
                    resized = await asyncio.get_running_loop().run_in_executor(
                        self.io_executor, resize
                    )
                else:
                    resized = resize()
                (
                    base_output.images,
                    images_resized,
                    base_output.videos,
                    video_metadata,
                ) = resized
                del resize, resized

            mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
                base_output=base_output,
                mm_tokens=self.mm_tokens,
                video_metadata=video_metadata,
                **({"images_resized": True} if images_resized else {}),
                **({"input_ids": input_text} if isinstance(input_text, list) else {}),
            )

        out_ids = (
            input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids
        )
        padded_input_ids = None
        if planned_images is not None:
            if len(mm_items) != len(planned_images):
                raise ValueError(
                    f"Expected {len(planned_images)} image items, got {len(mm_items)}"
                )
            for item, plan in zip(mm_items, planned_images):
                actual_grid = item.model_specific_data.get("image_grid_thw")
                if actual_grid is None or actual_grid.tolist() != [plan.grid]:
                    raise ValueError(
                        f"Planned MiniMax image grid {[plan.grid]} does not match "
                        f"preprocessed grid {None if actual_grid is None else actual_grid.tolist()}"
                    )
                item.set_identity(
                    resolve_multimodal_item_identity(
                        namespace=plan.key,
                        existing_hash=plan.item_hash,
                        modality=Modality.IMAGE.name,
                    )
                )
                item.hash = plan.item_hash
            padded_input_ids = MultimodalProcessorOutput.build_padded_input_ids(
                out_ids, mm_items
            )

        return MultimodalProcessorOutput(
            input_ids=out_ids,
            padded_input_ids=padded_input_ids,
            mm_items=mm_items,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=self.VIDEO_TOKEN_ID,
        )

    async def process_mm_metadata_async(
        self,
        image_data: Optional[list],
        audio_data: Optional[list],
        input_text: str | list[int],
        request_obj,
        **kwargs,
    ) -> Optional[MultimodalProcessorOutput]:
        if (
            not image_data
            or audio_data
            or getattr(request_obj, "video_data", None)
            or not all(self._is_raw_image_item(item) for item in image_data)
        ):
            return None
        snapshots, plans = await self._resolve_image_snapshots_and_plans(
            image_data, request_obj
        )
        if plans is None:
            fallback_cache = kwargs.get("_fallback_cache")
            if isinstance(fallback_cache, dict) and any(
                snap is not None for snap in snapshots
            ):
                fallback_cache["image_snapshots"] = snapshots
            return None
        grids = [p.grid for p in plans]
        item_hashes = [p.item_hash for p in plans]
        artifact_keys = [p.key for p in plans]
        return self.build_epd_image_output(
            input_text,
            torch.tensor(grids, dtype=torch.long).reshape(-1, 3),
            item_hashes,
            artifact_keys=artifact_keys,
            max_req_input_len=kwargs.get("max_req_input_len"),
        )

    def epd_image_identity(self, source, content_hash=None):
        """EPD encoder: (snapshot, plan, grid [1,h,w], item_hash) from image header only."""
        plan = self._plan_image_from_header(source, content_hash)
        if plan is None:
            return None
        return plan.snapshot, plan, plan.grid, plan.item_hash

    def epd_preprocess_image(self, snapshot, plan: _ImagePlan):
        """EPD encoder: full pixel preprocessing for a single cache-miss image."""
        data = snapshot.data if isinstance(snapshot, MediaSnapshot) else snapshot
        with decoding_admitted_media(data if isinstance(data, bytes) else None):
            image = self._decode_image_data(
                data,
                gpu_image_decode=self.gpu_image_decode,
                apply_exif_orientation=bool(self.apply_exif_orientation),
                smart_rgb_conversion=bool(self.smart_rgb_conversion),
            )
        resized = _apply_planned_image_resize(
            image, plan.method, plan.height, plan.width
        )
        call_cfg = _strip_resize_only_image_kwargs(self.image_config)
        result = self._processor.image_processor(
            images=[resized], return_tensors="pt", **{**call_cfg, "do_resize": False}
        )
        return result["pixel_values"].to(self.feature_dtype), result["image_grid_thw"]

    @staticmethod
    def _epd_prompt_tensor(prompt) -> torch.Tensor:
        if isinstance(prompt, torch.Tensor):
            return prompt.flatten().to(torch.long)
        if isinstance(prompt, array) and prompt.typecode == "q":
            if len(prompt) == 0:
                return torch.empty(0, dtype=torch.long)
            return torch.frombuffer(prompt, dtype=torch.int64).clone()
        return torch.as_tensor(prompt, dtype=torch.long)

    @staticmethod
    def _int64_tensor_to_q_array(tensor: torch.Tensor) -> array:
        arr = array("q")
        if tensor.numel() > 0:
            arr.frombytes(
                tensor.detach()
                .to(device="cpu", dtype=torch.int64)
                .contiguous()
                .numpy()
                .tobytes()
            )
        return arr

    def _epd_expand_image_tokens(
        self,
        input_ids: torch.Tensor,
        grids: torch.Tensor,
        *,
        max_req_input_len: Optional[int] = None,
    ) -> torch.Tensor:
        if self.VIDEO_TOKEN_ID is not None and bool(
            (input_ids == self.VIDEO_TOKEN_ID).any()
        ):
            raise ValueError(
                "video placeholder count does not match the supplied media (0)"
            )
        counts = grids.prod(dim=1) // self.spatial_merge_size**2
        if bool((counts <= 0).any()):
            raise ValueError("Media grids must produce at least one token")
        pos = (input_ids == self.IM_TOKEN_ID).nonzero(as_tuple=True)[0]
        if pos.numel() != counts.numel():
            raise ValueError(
                f"image placeholder count ({pos.numel()}) does not match "
                f"the supplied media ({counts.numel()})"
            )
        expanded_len = int(input_ids.numel() + (counts + 1).sum().item())
        if max_req_input_len is not None and expanded_len > max_req_input_len:
            raise ValueError(
                f"The input ({expanded_len} tokens) is longer than the model's "
                f"context length ({max_req_input_len} tokens)."
            )
        reps = torch.ones_like(input_ids)
        reps[pos] = counts + 2
        out = torch.repeat_interleave(input_ids, reps)
        starts = torch.cumsum(reps, 0)[pos] - reps[pos]
        out[starts] = self.IM_START_TOKEN_ID
        out[starts + counts + 1] = self.IM_END_TOKEN_ID
        return out

    def build_epd_image_output(
        self,
        prompt,
        grids: torch.Tensor,
        item_hashes,
        embeddings=None,
        *,
        features=None,
        artifact_keys: Optional[Sequence[Optional[str]]] = None,
        already_expanded: Optional[bool] = None,
        owners=None,
        hidden_size=None,
        dtype=None,
        cache_keys=None,
        mooncake_store_config=None,
        weight_version: Optional[str] = None,
        as_array: bool = False,
        build_padded_ids: bool = True,
        max_req_input_len: Optional[int] = None,
    ) -> MultimodalProcessorOutput:
        """Build image MultimodalProcessorOutput from grids and unified item hashes."""
        if isinstance(prompt, str):
            tok = self._tokenizer or self._processor.tokenizer
            input_ids = torch.tensor(
                tok.encode(prompt, add_special_tokens=False), dtype=torch.long
            )
        else:
            input_ids = self._epd_prompt_tensor(prompt)
        grids = torch.as_tensor(grids, dtype=torch.long).reshape(-1, 3)
        num_images = int(grids.shape[0])
        counts = (grids.prod(dim=1) // self.spatial_merge_size**2).tolist()
        if any(count <= 0 for count in counts):
            raise ValueError("Media grids must produce at least one token")
        if already_expanded is None:
            already_expanded = int(
                (input_ids == self.IM_TOKEN_ID).sum().item()
            ) != num_images or bool((input_ids == self.IM_START_TOKEN_ID).any())
        if not already_expanded:
            input_ids = self._epd_expand_image_tokens(
                input_ids, grids, max_req_input_len=max_req_input_len
            )
        elif (
            max_req_input_len is not None and int(input_ids.numel()) > max_req_input_len
        ):
            raise ValueError(
                f"The input ({int(input_ids.numel())} tokens) is longer than the model's "
                f"context length ({max_req_input_len} tokens)."
            )
        ids_list = input_ids.tolist()
        if self.VIDEO_TOKEN_ID is not None and self.VIDEO_TOKEN_ID in ids_list:
            raise ValueError(
                "video placeholder count does not match the supplied media (0)"
            )
        offsets = _media_token_runs(ids_list, self.IM_TOKEN_ID)
        if len(offsets) != num_images or any(
            end - start + 1 != count for (start, end), count in zip(offsets, counts)
        ):
            raise ValueError("Image token spans must match the encoder image grids")
        if (
            ids_list.count(self.IM_START_TOKEN_ID) != num_images
            or ids_list.count(self.IM_END_TOKEN_ID) != num_images
            or any(
                start == 0
                or end + 1 >= len(ids_list)
                or ids_list[start - 1] != self.IM_START_TOKEN_ID
                or ids_list[end + 1] != self.IM_END_TOKEN_ID
                for start, end in offsets
            )
        ):
            raise ValueError("Expanded media tokens do not match the processed media")
        if len(item_hashes) != num_images:
            raise ValueError("Encoder item hashes must align with image grids")
        if artifact_keys is not None and len(artifact_keys) != num_images:
            raise ValueError("Encoder artifact keys must align with image grids")
        if owners is not None and len(owners) != num_images:
            raise ValueError("EPD segment owners must align with image grids")
        if cache_keys is not None and len(cache_keys) != num_images:
            raise ValueError("EPD cache keys must align with image grids")

        from sglang.srt.disaggregation.encoder.effective_mode import (
            EPD_SEG_CACHE_KEY,
            EPD_SEG_DTYPE_KEY,
            EPD_SEG_HIDDEN_KEY,
            EPD_SEG_MC_CFG_KEY,
            EPD_SEG_OWNER_KEY,
            EPD_SEG_WEIGHT_VERSION_KEY,
        )

        grids_list = grids.tolist() if owners is not None else None
        hidden_int = int(hidden_size) if owners is not None else None
        dtype_str = sys.intern(str(dtype)) if owners is not None else None
        items = []
        for index, (item_hash, offset) in enumerate(zip(item_hashes, offsets)):
            if owners is not None:
                t, h, w = grids_list[index]
                model_specific_data: Dict[str, Any] = {
                    "image_grid_thw": ((int(t), int(h), int(w)),),
                    EPD_SEG_OWNER_KEY: int(owners[index]),
                    EPD_SEG_HIDDEN_KEY: hidden_int,
                    EPD_SEG_DTYPE_KEY: dtype_str,
                }
            else:
                model_specific_data = {
                    "image_grid_thw": grids[index : index + 1].clone()
                }
            if cache_keys is not None:
                model_specific_data[EPD_SEG_CACHE_KEY] = str(cache_keys[index])
            if index == 0 and mooncake_store_config is not None:
                model_specific_data[EPD_SEG_MC_CFG_KEY] = dict(mooncake_store_config)
            if index == 0 and weight_version is not None:
                model_specific_data[EPD_SEG_WEIGHT_VERSION_KEY] = str(weight_version)
            embedding = embeddings[index] if embeddings is not None else None
            if embedding is not None and embedding.shape[0] != counts[index]:
                raise ValueError(
                    f"Image {index} embedding has {embedding.shape[0]} rows, "
                    f"expected {counts[index]}"
                )
            item = MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=features[index] if features is not None else None,
                offsets=[offset],
                precomputed_embeddings=embedding,
                model_specific_data=model_specific_data,
            )
            artifact_key = artifact_keys[index] if artifact_keys is not None else None
            if artifact_key is None and isinstance(item_hash, str):
                artifact_key = item_hash
                resolved_hash = metadata_item_hash(artifact_key)
            else:
                resolved_hash = (
                    int(item_hash)
                    if item_hash is not None
                    else (
                        metadata_item_hash(artifact_key)
                        if artifact_key is not None
                        else None
                    )
                )
            if artifact_key is not None:
                item.set_identity(
                    resolve_multimodal_item_identity(
                        namespace=artifact_key,
                        existing_hash=resolved_hash,
                        modality=Modality.IMAGE.name,
                    )
                )
            elif item.feature is not None or item.precomputed_embeddings is not None:
                item.set_identity(
                    resolve_multimodal_item_identity(
                        feature=item.feature,
                        precomputed_embeddings=item.precomputed_embeddings,
                        existing_hash=resolved_hash,
                        modality=Modality.IMAGE.name,
                        input_format=item.format.name,
                        metadata=item.model_specific_data,
                    )
                )
            elif owners is not None and resolved_hash is not None:
                item.set_identity(
                    resolve_multimodal_item_identity(
                        existing_hash=resolved_hash,
                        modality=Modality.IMAGE.name,
                        metadata={"image_grid_thw": grids[index : index + 1].clone()},
                    )
                )
            else:
                item.set_identity(next_uncached_identity())
            if resolved_hash is not None:
                item.hash = resolved_hash
            items.append(item)
        out_input_ids = (
            self._int64_tensor_to_q_array(input_ids) if as_array else input_ids.tolist()
        )
        if build_padded_ids:
            if as_array:
                padded = input_ids.clone()
                for item in items:
                    for start, end in item.offsets:
                        padded[start : end + 1] = torch.tensor(
                            item.padding_sequence(end - start + 1), dtype=padded.dtype
                        )
                out_padded_ids = self._int64_tensor_to_q_array(padded)
            else:
                out_padded_ids = MultimodalProcessorOutput.build_padded_input_ids(
                    out_input_ids, items
                )
        else:
            out_padded_ids = None
        return MultimodalProcessorOutput(
            input_ids=out_input_ids,
            padded_input_ids=out_padded_ids,
            mm_items=items,
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=self.VIDEO_TOKEN_ID,
        )

    def get_mm_data(self, prompt, embeddings, **kwargs):
        image_grids = kwargs.get("img_grid_thw")
        video_grids = kwargs.get("video_grid_thw")
        item_hashes = kwargs.get("item_hashes")
        if (
            image_grids is not None
            and video_grids is None
            and item_hashes is not None
            and isinstance(embeddings, dict)
            and Modality.IMAGE in embeddings
        ):
            grids = torch.as_tensor(image_grids, dtype=torch.long).reshape(-1, 3)
            counts = (grids.prod(dim=1) // self.spatial_merge_size**2).tolist()
            image_embedding = embeddings[Modality.IMAGE]
            per_image, start = [], 0
            for count in counts:
                per_image.append(image_embedding[start : start + count])
                start += count
            if start != image_embedding.shape[0]:
                raise ValueError("Encoder embedding rows do not match the image grids")
            return self.build_epd_image_output(prompt, grids, item_hashes, per_image)
        replacements = {
            self.IM_TOKEN_ID: [
                self._encode_media_text(self._image_placeholder_text(grid))
                for grid in ([] if image_grids is None else image_grids)
            ],
            self.VIDEO_TOKEN_ID: [
                self._encode_media_text(self._video_placeholder_text(grid, timestamps))
                for grid, timestamps in zip(
                    [] if video_grids is None else video_grids,
                    kwargs.get("video_timestamps") or itertools.repeat(None),
                )
            ],
        }
        ids = (
            list(prompt)
            if isinstance(prompt, (list, array))
            else self._tokenizer.encode(prompt, add_special_tokens=False)
        )
        input_ids = expand_media_tokens(
            ids, replacements, im_start_id=self.IM_START_TOKEN_ID
        )
        return MultimodalProcessorOutput(
            input_ids=input_ids,
            mm_items=self._precomputed_media_items(
                input_ids=input_ids,
                embeddings=embeddings,
                frames_per_video=(
                    [] if video_grids is None else [int(g[0]) for g in video_grids]
                ),
            ),
            im_start_id=self.IM_START_TOKEN_ID,
            im_end_id=self.IM_END_TOKEN_ID,
            im_token_id=self.IM_TOKEN_ID,
            video_token_id=self.VIDEO_TOKEN_ID,
        )

    def _encode_media_text(self, text: str) -> List[int]:
        return self._processor.tokenizer.encode(text, add_special_tokens=False)

    def _image_placeholder_text(self, grid) -> str:
        merge_size = self._processor.image_processor.merge_size
        return (
            self.IMAGE_START_TOKEN
            + self.IMAGE_TOKEN * (int(grid[0] * grid[1] * grid[2]) // merge_size**2)
            + self.IMAGE_END_TOKEN
        )

    def _video_placeholder_text(self, grid, timestamps: Optional[List[float]]) -> str:
        merge_size = self._processor.video_processor.merge_size
        frame = (
            self.IMAGE_START_TOKEN
            + self.VIDEO_TOKEN * (int(grid[1] * grid[2]) // merge_size**2)
            + self.IMAGE_END_TOKEN
        )
        if timestamps is None:
            return frame * int(grid[0])
        return "".join(f"]<]{ts:.1f} seconds[>[" + frame for ts in timestamps)

    def _precomputed_media_items(
        self, *, input_ids: List[int], embeddings: dict, frames_per_video: List[int]
    ) -> List[MultimodalDataItem]:
        image_runs = _media_token_runs(input_ids, self.IM_TOKEN_ID)
        runs_per_item = {
            Modality.IMAGE: (image_runs, [1] * len(image_runs)),
            Modality.VIDEO: (
                _media_token_runs(input_ids, self.VIDEO_TOKEN_ID),
                frames_per_video,
            ),
        }
        items = []
        for modality, (runs, item_run_counts) in runs_per_item.items():
            run_start = row_start = 0
            for run_count in item_run_counts:
                offsets = runs[run_start : run_start + run_count]
                num_rows = sum(end - start + 1 for start, end in offsets)
                items.append(
                    MultimodalDataItem(
                        modality=modality,
                        offsets=offsets,
                        precomputed_embeddings=embeddings[modality][
                            row_start : row_start + num_rows
                        ],
                    )
                )
                run_start += run_count
                row_start += num_rows
        return items

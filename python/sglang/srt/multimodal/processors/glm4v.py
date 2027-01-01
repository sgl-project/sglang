import asyncio
import functools
import json
import math
import re
import threading
from concurrent.futures import Future
from copy import deepcopy
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch
from transformers import ProcessorMixin
from transformers.image_processing_utils import BatchFeature

from sglang.srt.environ import envs
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers.req_types import MultimodalProcessorOutput
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm4v_moe import Glm4vMoeForConditionalGeneration
from sglang.srt.multimodal.exact_gpu_image_preprocess import (
    with_exact_gpu_image_preprocess,
)
from sglang.srt.multimodal.media_budget import cpu_only_media_tasks
from sglang.srt.multimodal.media_io import GLM_MEDIA_CONFIG_KEYS
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import _glm4v_uses_mrope
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)
from sglang.srt.utils import is_cuda, print_warning_once
from sglang.srt.utils.video_decoder import VideoDecoderWrapper

try:
    from sglang.srt.models.glm_ocr import GlmOcrForConditionalGeneration
except ImportError:
    GlmOcrForConditionalGeneration = None

try:
    from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
except ImportError:
    Glm5NextForConditionalGeneration = None

_is_cuda = is_cuda()

GLM_VIDEO_DEFAULT_FPS = 2.0
GLM_VIDEO_DEFAULT_MAX_FRAMES = 2048
GLM_VIDEO_PATCH_SIZE = 14
GLM_VIDEO_MERGE_SIZE = 2
GLM_VIDEO_PATCH_EXPAND_FACTOR = 4
GLM_VIDEO_FRAME_PIXELS_PER_TOKEN = (GLM_VIDEO_PATCH_SIZE * GLM_VIDEO_MERGE_SIZE) ** 2

_RUST_GLM5_NEXT_UNSET = object()
_RUST_GLM5_NEXT_MOD: Any = _RUST_GLM5_NEXT_UNSET
_RUST_GLM5_NEXT_LOCK = threading.Lock()
_RUST_GLM5_NEXT_ALLOWED_VIDEO_KEYS = frozenset(
    {
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "patch_expand_factor",
        "min_image_tokens",
        "max_image_tokens",
        "do_resize",
        "do_rescale",
        "rescale_factor",
        "do_normalize",
        "image_mean",
        "image_std",
        "resample",
        "return_metadata",
        "device",
    }
)
_RUST_GLM5_NEXT_ALLOWED_TOP_LEVEL_VIDEO_CALL_KEYS = frozenset(
    {
        "videos",
        "video_metadata",
        "videos_kwargs",
        "do_sample_frames",
        "add_special_tokens",
        "device",
    }
)
_RUST_GLM5_NEXT_ALLOWED_TOP_LEVEL_MIXED_CALL_KEYS = (
    _RUST_GLM5_NEXT_ALLOWED_TOP_LEVEL_VIDEO_CALL_KEYS
    | frozenset({"images", "images_kwargs"})
)


class _PrecomputedRustVideo:
    """Video tensor already post-processed inside `io_executor`."""

    __slots__ = ("pixel_values", "video_grid_thw")

    def __init__(self, pixel_values: torch.Tensor, video_grid_thw: torch.Tensor):
        self.pixel_values = pixel_values
        self.video_grid_thw = video_grid_thw


def _get_rust_glm5_next():
    """Return the compiled `sglang-mm` `glm5_next` submodule when opted in, else None."""
    if not envs.SGLANG_GLM_RUST_MM_POSTPROCESS.get():
        return None
    global _RUST_GLM5_NEXT_MOD
    if _RUST_GLM5_NEXT_MOD is not _RUST_GLM5_NEXT_UNSET:
        return _RUST_GLM5_NEXT_MOD
    with _RUST_GLM5_NEXT_LOCK:
        if _RUST_GLM5_NEXT_MOD is not _RUST_GLM5_NEXT_UNSET:
            return _RUST_GLM5_NEXT_MOD
        try:
            try:
                from sglang.srt.rust_extensions.loader import load_rust_extension

                _multimodal = load_rust_extension(
                    "sglang.srt.rust_extensions._multimodal", mode="never"
                )
            except Exception:
                from sglang.srt.rust_extensions import _multimodal

            mod = getattr(_multimodal, "glm5_next", None)
            if mod is None:
                print_warning_once(
                    "SGLANG_GLM_RUST_MM_POSTPROCESS=1 is set, but "
                    "sglang.srt.rust_extensions._multimodal.glm5_next is not compiled; "
                    "falling back to Python preprocessing."
                )
            _RUST_GLM5_NEXT_MOD = mod
        except Exception as exc:
            print_warning_once(
                f"SGLANG_GLM_RUST_MM_POSTPROCESS=1 failed to load Rust extension ({exc}); "
                "falling back to Python preprocessing."
            )
            _RUST_GLM5_NEXT_MOD = None
    return _RUST_GLM5_NEXT_MOD


def _is_bicubic_resample(resample: Any) -> bool:
    if resample is None:
        return True
    if isinstance(resample, int) and int(resample) == 3:
        return True
    val = getattr(resample, "value", None)
    if isinstance(val, int) and val == 3:
        return True
    name = getattr(resample, "name", None)
    return isinstance(name, str) and name.upper() == "BICUBIC"


def _parse_rgb_triplet(value: Any, default: tuple[float, float, float]):
    if value is None:
        return default
    if isinstance(value, (int, float)):
        v = float(value)
        return (v, v, v) if math.isfinite(v) else None
    try:
        seq = list(value)
    except TypeError:
        return None
    if len(seq) != 3:
        return None
    try:
        triplet = (float(seq[0]), float(seq[1]), float(seq[2]))
    except (TypeError, ValueError):
        return None
    return triplet if all(math.isfinite(x) for x in triplet) else None


def _extract_rust_glm5_next_video_params(
    video_processor: Any, proc_video_cfg: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    if (
        video_processor is None
        or type(video_processor).__name__ != "Glm5NextVideoProcessor"
        or torch.get_default_dtype() != torch.float32
    ):
        return None
    overrides = dict(proc_video_cfg or {})
    if any(
        key not in _RUST_GLM5_NEXT_ALLOWED_VIDEO_KEYS or value is None
        for key, value in overrides.items()
    ):
        return None
    if "return_metadata" in overrides and overrides["return_metadata"] is False:
        return None
    if not getattr(video_processor, "max_image_tokens", None):
        return None
    if bool(getattr(video_processor, "do_center_crop", False)):
        return None
    input_data_format = getattr(video_processor, "input_data_format", None)
    if input_data_format is not None:
        fmt_val = getattr(input_data_format, "value", input_data_format)
        if fmt_val != "channels_last":
            return None
    if (
        hasattr(video_processor, "size")
        and getattr(video_processor, "size", None) is None
    ):
        return None
    for req_attr in (
        "do_resize",
        "do_rescale",
        "do_normalize",
        "rescale_factor",
        "image_mean",
        "image_std",
        "resample",
        "patch_size",
        "merge_size",
        "temporal_patch_size",
        "patch_expand_factor",
    ):
        if (
            req_attr not in overrides
            and getattr(video_processor, req_attr, None) is None
        ):
            return None

    def _get(name: str, default: Any):
        if name in overrides and overrides[name] is not None:
            return overrides[name]
        val = getattr(video_processor, name, None)
        return default if val is None else val

    if not _is_bicubic_resample(_get("resample", None)):
        return None
    resize_mode = str(_get("resize_mode", "pad"))
    if resize_mode != "pad":
        return None
    if not bool(_get("do_resize", True)):
        return None

    try:
        proc_patch_size = int(
            getattr(video_processor, "patch_size", None) or GLM_VIDEO_PATCH_SIZE
        )
        patch_size = int(_get("patch_size", proc_patch_size))
        if patch_size != proc_patch_size:
            return None
        proc_merge_size = int(
            getattr(video_processor, "merge_size", None) or GLM_VIDEO_MERGE_SIZE
        )
        merge_size = int(_get("merge_size", proc_merge_size))
        if merge_size != proc_merge_size:
            return None
        proc_tps = int(getattr(video_processor, "temporal_patch_size", None) or 2)
        temporal_patch_size = int(_get("temporal_patch_size", proc_tps))
        if temporal_patch_size != proc_tps or temporal_patch_size != 2:
            return None
        proc_expand_factor = int(
            getattr(video_processor, "patch_expand_factor", None) or 1
        )
        patch_expand_factor = int(_get("patch_expand_factor", proc_expand_factor))
        if proc_expand_factor != 1 or patch_expand_factor != 1:
            return None
        proc_min_tokens_raw = getattr(video_processor, "min_image_tokens", None)
        if proc_min_tokens_raw is None:
            return None
        proc_min_tokens = int(proc_min_tokens_raw)
        min_image_tokens = int(_get("min_image_tokens", proc_min_tokens))
        if min_image_tokens != proc_min_tokens:
            return None
        max_image_tokens_raw = _get("max_image_tokens", None)
        if max_image_tokens_raw is None:
            return None
        max_image_tokens = int(max_image_tokens_raw)
        raw_rescale_factor = _get("rescale_factor", 1.0 / 255.0)
        rescale_factor = float(raw_rescale_factor)
    except (TypeError, ValueError):
        return None

    if (
        patch_size <= 0
        or merge_size <= 0
        or temporal_patch_size <= 0
        or min_image_tokens < 0
        or max_image_tokens <= 0
        or not math.isfinite(rescale_factor)
    ):
        return None

    do_rescale = bool(_get("do_rescale", True))
    do_normalize = bool(_get("do_normalize", True))
    # HF Glm5NextVideoProcessor returns uint8 when both rescale and normalize are off,
    # or when rescale_factor is an integer/bool with do_normalize=False.
    if not do_rescale and not do_normalize:
        return None
    if do_rescale and not do_normalize and isinstance(raw_rescale_factor, int):
        return None
    raw_mean = _get("image_mean", None)
    raw_std = _get("image_std", None)
    image_mean = _parse_rgb_triplet(raw_mean, (0.48145466, 0.4578275, 0.40821073))
    image_std = _parse_rgb_triplet(raw_std, (0.26862954, 0.26130258, 0.27577711))
    if image_mean is None or image_std is None or any(s == 0.0 for s in image_std):
        return None

    # Catch @lru_cache-warmed HF processors whose cached fused mean/std tensors
    # were created under a non-float32 default dtype (e.g. bfloat16), probing
    # both raw (preserving scalar mean/std cache keys) and 3-tuple forms.
    fuse_fn = getattr(video_processor, "_fuse_mean_std_and_rescale_factor", None)
    if callable(fuse_fn) and do_rescale and do_normalize:
        probe_mean = tuple(raw_mean) if isinstance(raw_mean, list) else raw_mean
        probe_std = tuple(raw_std) if isinstance(raw_std, list) else raw_std
        mean_std_pairs = [(probe_mean, probe_std)]
        if (image_mean, image_std) != (probe_mean, probe_std):
            mean_std_pairs.append((image_mean, image_std))
        for p_mean, p_std in mean_std_pairs:
            for probe_device in (torch.device("cpu"), None):
                try:
                    fused = fuse_fn(
                        do_normalize=do_normalize,
                        image_mean=p_mean,
                        image_std=p_std,
                        do_rescale=do_rescale,
                        rescale_factor=rescale_factor,
                        device=probe_device,
                    )
                    if isinstance(fused, tuple) and any(
                        isinstance(x, torch.Tensor) and x.dtype != torch.float32
                        for x in fused
                    ):
                        return None
                except Exception:
                    pass

    return {
        "patch_size": patch_size,
        "merge_size": merge_size,
        "temporal_patch_size": temporal_patch_size,
        "patch_expand_factor": patch_expand_factor,
        "min_image_tokens": min_image_tokens,
        "max_image_tokens": max_image_tokens,
        "resize_mode": resize_mode,
        "do_resize": True,
        "do_rescale": do_rescale,
        "rescale_factor": rescale_factor,
        "do_normalize": do_normalize,
        "image_mean": image_mean,
        "image_std": image_std,
    }


def _as_contiguous_nhwc_u8(frames: Any) -> Optional[np.ndarray]:
    if isinstance(frames, torch.Tensor):
        if frames.device.type != "cpu" or frames.dtype != torch.uint8:
            return None
        arr = frames.numpy()
    elif isinstance(frames, np.ndarray):
        if frames.dtype != np.uint8:
            return None
        arr = frames
    else:
        return None
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[3] != 3:
        return None
    if arr.shape[1] in (1, 3):
        return None
    return np.ascontiguousarray(arr)


def _is_rust_glm5_next_resize_idempotent(
    rust_mod: Any,
    num_frames: int,
    height: int,
    width: int,
    rust_params: dict[str, Any],
) -> bool:
    """Ensure single-pass Rust `smart_resize` matches the presize -> HF double pass."""
    factor = (
        int(rust_params["patch_size"])
        * int(rust_params["merge_size"])
        * int(rust_params["patch_expand_factor"])
    )
    tps = int(rust_params["temporal_patch_size"])
    min_tok = int(rust_params["min_image_tokens"])
    max_tok = int(rust_params["max_image_tokens"])
    mode = str(rust_params["resize_mode"])
    ch1, cw1, _, _ = rust_mod.smart_resize_py(
        num_frames, height, width, tps, factor, min_tok, max_tok, mode
    )
    ch2, cw2, _, _ = rust_mod.smart_resize_py(
        num_frames, int(ch1), int(cw1), tps, factor, min_tok, max_tok, mode
    )
    return (int(ch2), int(cw2)) == (int(ch1), int(cw1))


def _run_rust_glm5_next_video(
    rust_mod: Any,
    frames: Any,
    rust_params: dict[str, Any],
    *,
    want_bf16: bool,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    try:
        frames_np = _as_contiguous_nhwc_u8(frames)
        if frames_np is None:
            return None
        if not _is_rust_glm5_next_resize_idempotent(
            rust_mod,
            int(frames_np.shape[0]),
            int(frames_np.shape[1]),
            int(frames_np.shape[2]),
            rust_params,
        ):
            return None
        patch_dim = (
            3
            * int(rust_params["temporal_patch_size"])
            * int(rust_params["patch_size"])
            * int(rust_params["patch_size"])
        )
        if want_bf16:
            bits, (gt, gh, gw) = rust_mod.preprocess_video_frames_bf16(
                frames_np, **rust_params
            )
            pixel_values = (
                torch.from_numpy(bits)
                .view(torch.bfloat16)
                .reshape(gt * gh * gw, patch_dim)
            )
        else:
            vals, (gt, gh, gw) = rust_mod.preprocess_video_frames_f32(
                frames_np, **rust_params
            )
            pixel_values = torch.from_numpy(vals).reshape(gt * gh * gw, patch_dim)
        video_grid_thw = torch.tensor([[gt, gh, gw]], dtype=torch.long)
        return pixel_values, video_grid_thw
    except Exception as exc:
        print_warning_once(
            f"GLM-5-Next Rust video postprocess failed ({exc}); falling back to Python."
        )
        return None


_RUST_GLM5_NEXT_UNSUPPORTED_INIT_KWARGS_KEYS = (
    _RUST_GLM5_NEXT_ALLOWED_VIDEO_KEYS
    | frozenset(
        {
            "resize_mode",
            "size",
            "do_convert_rgb",
            "do_center_crop",
            "crop_size",
            "data_format",
            "input_data_format",
            "return_tensors",
            "do_sample_frames",
            "fps",
            "num_frames",
            "pad_to_multiple_of",
            "max_length",
            "text_pair",
            "truncation",
            "padding",
            "return_overflowing_tokens",
        }
    )
)


def _has_unsupported_rust_processor_defaults(processor: Any) -> bool:
    """Decline Rust when tokenizer/processor init_kwargs alter HF merge defaults."""
    tokenizer = getattr(processor, "tokenizer", None)
    init_kwargs = getattr(tokenizer, "init_kwargs", None)
    if not isinstance(init_kwargs, dict) or not init_kwargs:
        return False

    merge_fn = getattr(processor, "_merge_kwargs", None)
    valid_kwargs = getattr(processor, "valid_processor_kwargs", None) or getattr(
        processor, "valid_kwargs", None
    )
    if callable(merge_fn) and valid_kwargs is not None:
        try:
            merged_with = merge_fn(valid_kwargs, tokenizer_init_kwargs=init_kwargs)
            merged_empty = merge_fn(valid_kwargs, tokenizer_init_kwargs={})
            all_buckets = set(merged_with) | set(merged_empty)
            missing = object()
            for bucket in all_buckets:
                if bucket == "audio_kwargs":
                    continue
                with_val = merged_with.get(bucket, missing)
                empty_val = merged_empty.get(bucket, missing)
                if isinstance(with_val, dict) and isinstance(empty_val, dict):
                    with_b = dict(with_val)
                    empty_b = dict(empty_val)
                    if bucket == "text_kwargs":
                        if (
                            with_b.get("padding") is False
                            and empty_b.get("padding", False) is False
                        ):
                            with_b.pop("padding", None)
                            empty_b.pop("padding", None)
                        if not with_b.get("padding") and not empty_b.get("padding"):
                            # Benign `padding_side` in tokenizer_config.json does not alter
                            # single-prompt unpadded tokenization when `padding` is inactive.
                            with_b.pop("padding_side", None)
                            empty_b.pop("padding_side", None)
                    if with_b != empty_b:
                        return True
                elif with_val != empty_val:
                    return True
            return False
        except Exception:
            return True

    # Fallback static key-presence check for lightweight test doubles without _merge_kwargs.
    return any(
        key in _RUST_GLM5_NEXT_UNSUPPORTED_INIT_KWARGS_KEYS for key in init_kwargs
    )


def _is_valid_rust_video_metadata(meta: Any) -> bool:
    if isinstance(meta, dict):
        raw_fps = meta.get("fps")
        fps = 24.0 if raw_fps is None else float(raw_fps)
        frames_indices = meta.get("frames_indices")
        return frames_indices is not None and math.isfinite(fps) and fps > 0.0
    return False


def _decode_and_run_rust_video_sync(
    decoder: Any,
    video_config: dict[str, Any],
    video_processor: Any,
    rust_params: dict[str, Any],
    *,
    want_bf16: bool,
    pixel_values_dtype: Optional[torch.dtype],
):
    """Decode and Rust-postprocess one video inside `io_executor` (off the event loop).

    Frees raw decoded frames immediately when Rust succeeds; on decline or error,
    restores presizing right inside the worker thread before returning to HF.
    """
    frames, meta = glm_sample_and_decode_sync(
        decoder,
        video_config,
        video_processor,
        skip_presize=True,
    )
    frame_count = (
        len(meta["frames_indices"])
        if isinstance(meta, dict) and meta.get("frames_indices") is not None
        else (frames.shape[0] if hasattr(frames, "shape") else len(frames))
    )
    effective_decode_cfg = _glm_video_config_for_decode(video_config, frame_count)
    rust_mod = _get_rust_glm5_next()
    if (
        rust_mod is not None
        and effective_decode_cfg.get("max_tokens_per_frame") is None
        and _is_valid_rust_video_metadata(meta)
    ):
        rust_out = _run_rust_glm5_next_video(
            rust_mod, frames, rust_params, want_bf16=want_bf16
        )
        if rust_out is not None:
            pixel_values, video_grid_thw = rust_out
            if not want_bf16 and pixel_values_dtype is not None:
                pixel_values = pixel_values.to(dtype=pixel_values_dtype).contiguous()
            del frames
            return _PrecomputedRustVideo(pixel_values, video_grid_thw), meta

    if (
        effective_decode_cfg.get("max_tokens_per_frame") is None
        and (budget := effective_decode_cfg.get("_presize_budget")) is not None
    ):
        # Keep Flag-ON fallback aligned with HF Glm5NextVideoProcessor padding
        # and torchvision v2 bicubic semantics so partial fallback within a
        # multi-video request matches Rust-processed sibling videos and direct HF.
        use_v2_resize = False
        if type(video_processor).__name__ == "Glm5NextVideoProcessor" and getattr(
            video_processor, "resize_mode", None
        ) in (None, "pad"):
            budget = {**budget, "resize_mode": "pad"}
            use_v2_resize = True
        frames = _pre_resize_frames_for_processor(
            frames, **budget, use_v2_resize=use_v2_resize
        )
    return frames, meta


def _build_glm5_next_video_compact_spec(
    resolved_processor: Any,
    video_grid_thw: torch.Tensor,
    meta: Any,
    *,
    merge_size: int,
) -> Optional[tuple[str, int, int]]:
    """Build compact 1-placeholder-per-frame video text matching HF `Glm5NextProcessor`."""
    replace_frame_token_id = getattr(resolved_processor, "replace_frame_token_id", None)
    if not callable(replace_frame_token_id):
        return None
    grid_row = video_grid_thw[0] if video_grid_thw.ndim == 2 else video_grid_thw
    grid_t = int(grid_row[0].item())
    grid_h = int(grid_row[1].item())
    grid_w = int(grid_row[2].item())
    merge_length = int(merge_size) ** 2
    if (
        grid_t <= 0
        or grid_h <= 0
        or grid_w <= 0
        or merge_length <= 0
        or (grid_h * grid_w) % merge_length != 0
    ):
        return None
    num_image_tokens = (grid_h * grid_w) // merge_length
    if num_image_tokens <= 0:
        return None

    if isinstance(meta, dict):
        raw_fps = meta.get("fps")
        fps = 24.0 if raw_fps is None else float(raw_fps)
        frames_indices = meta.get("frames_indices")
        if frames_indices is None or not math.isfinite(fps) or fps <= 0.0:
            return None
        timestamps = [int(idx) / fps for idx in frames_indices][::2]
    else:
        raw_fps = getattr(meta, "fps", None)
        fps = 24.0 if raw_fps is None else float(raw_fps)
        if not math.isfinite(fps) or fps <= 0.0:
            return None
        if raw_fps is None:
            frames_indices = getattr(meta, "frames_indices", None)
            if frames_indices is None:
                return None
            timestamps = [int(idx) / fps for idx in frames_indices][::2]
        else:
            try:
                timestamps = list(meta.timestamps)[::2]
            except Exception:
                return None

    if any(not math.isfinite(float(ts)) for ts in timestamps):
        return None

    selected_timestamps = list(timestamps[:grid_t])
    while len(selected_timestamps) < grid_t:
        selected_timestamps.append(
            selected_timestamps[-1] if selected_timestamps else 0
        )

    compact_text = "".join(
        replace_frame_token_id(ts, num_image_tokens=1) for ts in selected_timestamps
    )
    return compact_text, grid_t, num_image_tokens


def _glm_video_metadata(total_num_frames, fps, duration, frames_indices):
    return {
        "total_num_frames": int(total_num_frames),
        "fps": float(fps),
        "duration": float(duration),
        "video_backend": "sglang",
        "frames_indices": list(frames_indices),
    }


def _glm_item_config(item):
    config = dict(getattr(item, "preprocess_kwargs", None) or {})
    if isinstance(item, dict):
        config.update(item.get("preprocess_kwargs") or {})
        config.update(
            {
                key: item[key]
                for key in GLM_MEDIA_CONFIG_KEYS
                if item.get(key) is not None
            }
        )
    return {
        key: config[key] for key in GLM_MEDIA_CONFIG_KEYS if config.get(key) is not None
    }


def split_glm_video_items(mm_data):
    if mm_data is None:
        return None, []
    items = mm_data if isinstance(mm_data, (list, tuple)) else [mm_data]
    urls, configs = [], []
    for item in items:
        if isinstance(item, dict) and "format" not in item and "url" in item:
            urls.append(item["url"])
        elif hasattr(item, "url") and hasattr(item, "preprocess_kwargs"):
            urls.append(item.url)
        else:
            urls.append(item)
        configs.append(_glm_item_config(item))
    return urls, configs


def glm_budget_kwargs(processor, user_max_image_tokens=None, count=1, split=False):
    if processor is None:
        return None
    default_max = getattr(processor, "max_image_tokens", None)
    if not default_max:
        return None

    if user_max_image_tokens is not None:
        budget = int(user_max_image_tokens)
    elif split:
        budget = int(default_max)
    else:
        return None

    count = max(int(count or 1), 1)
    effective = max(1, budget // count if split and count > 1 else budget)
    if effective == default_max and user_max_image_tokens is None:
        return None
    return {"max_image_tokens": effective}


def glm_max_image_tokens_from_configs(configs):
    values = [
        int(config["max_image_tokens"])
        for config in configs or []
        if isinstance(config, dict) and config.get("max_image_tokens") is not None
    ]
    return min(values) if values else None


def glm_processor_video_config(processor):
    if processor is None:
        return {}
    config = {
        key: value
        for key in GLM_MEDIA_CONFIG_KEYS
        if (value := getattr(processor, key, None)) is not None
    }
    if (max_duration := getattr(processor, "max_duration", None) or 0) > 0:
        config["_max_duration"] = max_duration
    budget = _glm_processor_resize_budget(processor)
    if budget is not None:
        config["_presize_budget"] = budget
    return config


def _glm_processor_resize_budget(processor):
    """Use token limits because Glm5NextVideoProcessor.size.longest_edge is only a sentinel."""
    max_image_tokens = getattr(processor, "max_image_tokens", None)
    if not max_image_tokens:
        return None
    patch_size = getattr(processor, "patch_size", None) or GLM_VIDEO_PATCH_SIZE
    merge_size = getattr(processor, "merge_size", None) or GLM_VIDEO_MERGE_SIZE
    expand_factor = getattr(processor, "patch_expand_factor", None) or 1
    temporal_factor = getattr(processor, "temporal_patch_size", None) or 2
    pixels_per_token = int(temporal_factor * (patch_size * merge_size) ** 2)
    return {
        "factor": int(patch_size * merge_size * expand_factor),
        "temporal_factor": int(temporal_factor),
        "pixels_per_token": pixels_per_token,
        "min_pixels": int(getattr(processor, "min_image_tokens", None) or 0)
        * pixels_per_token,
        "max_pixels": int(max_image_tokens) * pixels_per_token,
        "resize_mode": getattr(processor, "resize_mode", None) or "resize",
    }


def _glm_effective_presize_budget(video_config, effective_max_image_tokens):
    budget = video_config.get("_presize_budget") if video_config else None
    if not budget or effective_max_image_tokens is None:
        return video_config
    config = dict(video_config)
    config["_presize_budget"] = {
        **budget,
        "max_pixels": int(effective_max_image_tokens) * budget["pixels_per_token"],
    }
    return config


def _glm_video_budget_ceiling(defaults, key):
    if defaults.get(key) is not None:
        return defaults[key]
    if key == "fps":
        return GLM_VIDEO_DEFAULT_FPS
    if key == "max_frames":
        # HF samplers without max_frames (GLM-4.1V/4.6V) stop at max_duration * fps.
        if max_duration := defaults.get("_max_duration"):
            return int(max_duration * defaults.get("fps", GLM_VIDEO_DEFAULT_FPS))
        return GLM_VIDEO_DEFAULT_MAX_FRAMES
    return None


def _clamp_glm_video_request_config(defaults, request):
    """Let request knobs lower the deployment budget, never raise it.

    Omitted keys stay unset so an injected max_frames does not bypass the HF sampler.
    """
    merged = {**defaults, **request}
    if defaults.get("max_tokens_per_frame") is not None:
        merged["_server_max_tokens_per_frame"] = True
    for key in GLM_MEDIA_CONFIG_KEYS:
        if key not in request:
            continue
        number = float if key == "fps" else int
        try:
            value = number(request[key])
            valid = value > 0 and (number is int or math.isfinite(value))
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"GLM video {key} must be a positive finite number")
        ceiling = _glm_video_budget_ceiling(defaults, key)
        if ceiling is not None and value > number(ceiling):
            print_warning_once(
                f"GLM video request {key} is clamped to the deployment limit "
                f"{ceiling}; raise it with --mm-process-config."
            )
            value = number(ceiling)
        merged[key] = value
    return merged


def _glm_video_config_for_decode(video_config, frame_count):
    """Drop a request per-frame cap whose total pixels exceed the shared presize budget.

    ``frame_count`` is the full clip, not a DP shard. A server-configured cap stays.
    """
    config = dict(video_config or {})
    cap = config.get("max_tokens_per_frame")
    budget = config.get("_presize_budget")
    if cap is None or not budget or config.get("_server_max_tokens_per_frame"):
        return config
    # Per-frame resize counts 28x28 px per token; presize max_pixels spans all frames.
    frame_pixels = int(cap) * GLM_VIDEO_FRAME_PIXELS_PER_TOKEN
    if frame_pixels * int(frame_count) > budget["max_pixels"]:
        config.pop("max_tokens_per_frame", None)
    return config


def _merge_glm_video_configs(default_config, item_configs):
    defaults = dict(default_config or {})
    return [
        _clamp_glm_video_request_config(defaults, dict(config or {}))
        for config in item_configs
    ]


def _hf_sample_frame_indices(
    video_processor, total_frames, fps, duration, video_config
):
    """Sample indices with the model's own HF processor so behavior tracks the pinned transformers."""
    if video_config.get("max_frames") is not None:
        return None
    sample_frames = getattr(video_processor, "sample_frames", None)
    if sample_frames is None:
        return None
    try:
        from transformers.video_utils import VideoMetadata
    except ImportError:
        return None
    metadata = VideoMetadata(
        total_num_frames=int(total_frames),
        fps=float(fps),
        duration=float(duration),
    )
    indices = sample_frames(metadata, fps=video_config.get("fps"))
    return [int(index) for index in indices]


def glm_sample_frame_indices(
    total_frames,
    fps,
    duration,
    *,
    target_fps=None,
    max_frame_count=None,
):
    """Fallback sampler for processors without sample_frames or when max_frames is requested."""
    if total_frames <= 0:
        return []
    target_fps = GLM_VIDEO_DEFAULT_FPS if target_fps is None else float(target_fps)
    max_frame_count = (
        GLM_VIDEO_DEFAULT_MAX_FRAMES
        if max_frame_count is None
        else int(max_frame_count)
    )
    if target_fps <= 0 or max_frame_count <= 0:
        return []

    max_frame_idx = total_frames - 1
    if not duration:
        duration = round(max_frame_idx / fps) + 1 if fps else 0
    extract_t = min(int(duration * target_fps), int(max_frame_count))
    extract_t = max(1, extract_t)

    if fps:
        duration_per_frame = 1 / fps
        timestamps = [index * duration_per_frame for index in range(total_frames)]
        max_second = int(duration)
        indices = []
        current_second = 0.0
        interval = 1 / target_fps
        for frame_index, timestamp in enumerate(timestamps):
            if timestamp >= current_second:
                current_second += interval
                indices.append(frame_index)
                if current_second >= max_second:
                    break
    else:
        indices = []

    if len(indices) < extract_t:
        start = indices[0] if indices else 0
        end = indices[-1] if indices else max(total_frames - 1, 0)
        indices = np.linspace(start, end, extract_t, dtype=int).tolist()
    elif len(indices) > extract_t:
        indices = np.linspace(0, total_frames - 1, extract_t, dtype=int).tolist()

    seen = set()
    unique_indices = []
    for index in indices:
        index = int(index)
        if index not in seen:
            seen.add(index)
            unique_indices.append(index)
    if len(unique_indices) & 1:
        unique_indices.append(unique_indices[-1])
    return unique_indices


def _resize_frames_to_max_tokens(frames, max_tokens_per_frame):
    import torchvision.transforms.functional as TF

    if not isinstance(frames, torch.Tensor):
        frames = torch.from_numpy(np.asarray(frames))
    nchw = frames.permute(0, 3, 1, 2)
    _, _, height, width = nchw.shape
    pixels_per_token = GLM_VIDEO_FRAME_PIXELS_PER_TOKEN
    factor = GLM_VIDEO_PATCH_SIZE * GLM_VIDEO_MERGE_SIZE * GLM_VIDEO_PATCH_EXPAND_FACTOR
    max_pixels = max(
        int(max_tokens_per_frame) * pixels_per_token,
        factor * factor,
    )
    resized_height = max(factor, round(height / factor) * factor)
    resized_width = max(factor, round(width / factor) * factor)
    if resized_height * resized_width > max_pixels:
        scale = math.sqrt((height * width) / max_pixels)
        resized_height = max(factor, math.floor(height / scale / factor) * factor)
        resized_width = max(factor, math.floor(width / scale / factor) * factor)
    if (resized_height, resized_width) != (height, width):
        nchw = TF.resize(
            nchw,
            [resized_height, resized_width],
            interpolation=TF.InterpolationMode.BICUBIC,
            antialias=True,
        )
    return nchw.permute(0, 2, 3, 1).contiguous()


def preprocess_video_frames_sync(frame_list: List[dict]):
    total_num_frames = len(frame_list)
    if total_num_frames == 0:
        raise ValueError("GLM video frame list must not be empty")
    duration = 0.0
    if frame_list[0].get("detail") is not None:
        details = json.loads(frame_list[0]["detail"])
        duration = float(details.get("video_duration", 0))
    if duration == 0:
        base_ts = float(frame_list[0].get("timestamp", 0) or 0)
        duration = float(frame_list[-1].get("timestamp", base_ts) or base_ts) - base_ts
    images = [frame["frame_image"] for frame in frame_list]
    if isinstance(images[0], torch.Tensor):
        images = torch.stack(images).permute(0, 2, 3, 1).contiguous()
    else:
        images = [np.asarray(image) for image in images]
    fps = total_num_frames / duration if duration else 0
    return images, _glm_video_metadata(
        total_num_frames, fps, duration, range(total_num_frames)
    )


GLM_VIDEO_PRE_RESIZE_CHUNK = 64


def _vendor_smart_resize_canvas(
    num_frames, height, width, *, temporal_factor, factor, min_pixels, max_pixels
):
    """Replica of the vendor Glm5Next smart_resize (align-ceil + budget search)."""

    def align(value):
        return math.ceil(value / factor) * factor

    def fit_within_budget(aligned_frames):
        low, high = 1, height
        best_height, best_width = factor, factor
        while low <= high:
            content_height = (low + high) // 2
            content_width = max(1, math.floor(width * content_height / height))
            candidate_height = align(content_height)
            candidate_width = align(content_width)
            if aligned_frames * candidate_height * candidate_width <= max_pixels:
                best_height, best_width = candidate_height, candidate_width
                low = content_height + 1
            else:
                high = content_height - 1
        return best_height, best_width

    aligned_frames = max(
        temporal_factor, round(num_frames / temporal_factor) * temporal_factor
    )
    canvas_height, canvas_width = align(height), align(width)
    if aligned_frames * canvas_height * canvas_width > max_pixels:
        canvas_height, canvas_width = fit_within_budget(aligned_frames)
    elif aligned_frames * canvas_height * canvas_width < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        canvas_height = align(max(1, math.ceil(height * scale)))
        canvas_width = align(max(1, math.ceil(width * scale)))
        if aligned_frames * canvas_height * canvas_width > max_pixels:
            canvas_height, canvas_width = fit_within_budget(aligned_frames)
    return canvas_height, canvas_width


def _pre_resize_frames_for_processor(
    frames,
    *,
    factor,
    temporal_factor,
    pixels_per_token,
    min_pixels,
    max_pixels,
    resize_mode,
    use_v2_resize=False,
):
    """Pre-resize in chunks to avoid HF's native-resolution float32 intermediate while preserving its output grid."""
    if use_v2_resize:
        import torchvision.transforms.v2.functional as TF
    else:
        import torchvision.transforms.functional as TF

    if not isinstance(frames, torch.Tensor):
        frames = torch.from_numpy(np.asarray(frames))
    nchw = frames.permute(0, 3, 1, 2)
    num_frames, _, height, width = nchw.shape
    canvas_height, canvas_width = _vendor_smart_resize_canvas(
        num_frames,
        height,
        width,
        temporal_factor=temporal_factor,
        factor=factor,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    if resize_mode == "resize":
        content_height, content_width = canvas_height, canvas_width
    else:
        scale = min(canvas_height / height, canvas_width / width)
        if num_frames * height * width >= min_pixels:
            scale = min(1.0, scale)
        content_height = max(1, min(canvas_height, math.floor(height * scale)))
        content_width = max(1, min(canvas_width, math.floor(width * scale)))
    if (content_height, content_width) != (height, width):
        nchw = torch.cat(
            [
                TF.resize(
                    chunk,
                    [content_height, content_width],
                    interpolation=TF.InterpolationMode.BICUBIC,
                    antialias=True,
                )
                for chunk in nchw.split(GLM_VIDEO_PRE_RESIZE_CHUNK)
            ]
        )
    if (content_height, content_width) != (canvas_height, canvas_width):
        nchw = torch.nn.functional.pad(
            nchw, (0, canvas_width - content_width, 0, canvas_height - content_height)
        )
    return nchw.permute(0, 2, 3, 1).contiguous()


def glm_decode_frames_at(
    vr, indices, video_config=None, budget_frame_count=None, *, skip_presize=False
):
    """Decode ``indices`` and resize under the shared token budget."""
    indices = list(indices)
    if not indices:
        return None
    if budget_frame_count is None:
        budget_frame_count = len(indices)
    video_config = _glm_video_config_for_decode(video_config, budget_frame_count)
    if hasattr(vr, "get_frames_as_tensor"):
        frames = vr.get_frames_as_tensor(indices)
    else:
        frames = vr.get_frames_at(indices)
    max_tokens_per_frame = video_config.get("max_tokens_per_frame")
    if max_tokens_per_frame is not None:
        frames = _resize_frames_to_max_tokens(frames, max_tokens_per_frame)
    elif not skip_presize and (budget := video_config.get("_presize_budget")):
        frames = _pre_resize_frames_for_processor(frames, **budget)
    return frames


def glm_sample_and_decode_sync(
    vr, video_config=None, video_processor=None, *, skip_presize=False
):
    video_config = video_config or {}
    fps = vr.avg_fps
    if not fps or fps <= 0:
        raise ValueError(f"Cannot determine video fps (avg_fps={fps!r})")
    duration = len(vr) / fps
    indices = _hf_sample_frame_indices(
        video_processor, len(vr), fps, duration, video_config
    )
    if indices is None:
        indices = glm_sample_frame_indices(
            len(vr),
            fps,
            duration,
            target_fps=video_config.get("fps"),
            max_frame_count=video_config.get("max_frames"),
        )
    if not indices:
        raise ValueError("Video frame sampling produced no frames")
    frames = glm_decode_frames_at(vr, indices, video_config, skip_presize=skip_presize)
    return frames, _glm_video_metadata(len(vr), fps, duration, indices)


def _passthrough_video_metadata(video, video_config):
    num_frames = video.shape[0] if hasattr(video, "shape") else len(video)
    fps = float(video_config.get("fps") or GLM_VIDEO_DEFAULT_FPS)
    return _glm_video_metadata(num_frames, fps, num_frames / fps, range(num_frames))


class Glm4vImageProcessor(SGLangBaseProcessor):
    pixel_values_in_model_dtype = True
    smart_rgb_conversion = True
    generates_input_ids_from_raw_prompt = True
    video_preprocessing_device = "cpu"
    models = [
        m
        for m in [
            Glm4vForConditionalGeneration,
            Glm4vMoeForConditionalGeneration,
            Glm5NextForConditionalGeneration,
            GlmOcrForConditionalGeneration,
        ]
        if m is not None
    ]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        if (
            _is_cuda
            and not self.disable_fast_image_processor
            and isinstance(_processor, ProcessorMixin)
        ):
            self._processor = with_exact_gpu_image_preprocess(_processor)
        # Image prompts are encoded in io threads, on a copy:
        # other threads change `_tokenizer`'s padding between their own calls.
        self._image_prompt_tokenizer = deepcopy(self._tokenizer)

        # GLM-V specific tokens
        self.IMAGE_TOKEN = "<|image|>"
        self.VIDEO_TOKEN = "<|video|>"

        # Token IDs
        self.IM_TOKEN_ID = hf_config.image_token_id
        self.VIDEO_TOKEN_ID = hf_config.video_token_id
        self.IMAGE_START_TOKEN_ID = hf_config.image_start_token_id
        self.IMAGE_END_TOKEN_ID = hf_config.image_end_token_id
        self.VIDEO_START_TOKEN_ID = hf_config.video_start_token_id
        self.VIDEO_END_TOKEN_ID = hf_config.video_end_token_id
        self.IM_START_TOKEN_ID = self.IMAGE_START_TOKEN_ID
        self.IM_END_TOKEN_ID = self.IMAGE_END_TOKEN_ID

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.IMAGE_TOKEN,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.VIDEO_TOKEN,
            # Note: For GLM4v videos, it uses the video token before tokenization but uses image token after tokenization
            video_token_id=self.IM_TOKEN_ID,
        ).build(_processor)

    def get_mm_item_offsets(
        self,
        input_ids: torch.Tensor,
        mm_tokens: MultimodalSpecialTokens,
        modality: Modality,
    ) -> List[Tuple[int, int]]:
        """Disambiguate image and video spans sharing ``IM_TOKEN_ID``."""
        if (
            modality not in (Modality.IMAGE, Modality.VIDEO)
            or mm_tokens.image_token_id != mm_tokens.video_token_id
        ):
            return super().get_mm_item_offsets(input_ids, mm_tokens, modality)

        all_offsets = self.get_mm_items_offset(input_ids, self.IM_TOKEN_ID)
        video_ranges = self.get_mm_items_offset_by_pair(
            input_ids,
            self.VIDEO_START_TOKEN_ID,
            self.VIDEO_END_TOKEN_ID,
        )

        def is_video_offset(offset: Tuple[int, int]) -> bool:
            start, end = offset
            return any(
                video_start <= start and end <= video_end
                for video_start, video_end in video_ranges
            )

        if modality == Modality.VIDEO:
            return [offset for offset in all_offsets if is_video_offset(offset)]
        return [offset for offset in all_offsets if not is_video_offset(offset)]

    def _encode_image_prompt(self, input_text: str) -> list[int]:
        return self._image_prompt_tokenizer.encode(
            input_text,
            add_special_tokens=not self._prompt_starts_with_added_bos(
                tokenizer=self._image_prompt_tokenizer, input_text=input_text
            ),
        )

    def preprocess_fingerprint_payload(self) -> dict[str, Any]:
        payload = dict(super().preprocess_fingerprint_payload())
        if envs.SGLANG_GLM_RUST_MM_POSTPROCESS.get():
            payload["rust_glm5_next_postprocess"] = True
        return payload

    def _call_processor_rust_glm5_next_videos(
        self, processor, input_text, kwargs, *, processor_device=None
    ) -> Optional[BatchFeature]:
        try:
            rust_mod = _get_rust_glm5_next()
            videos = kwargs.get("videos")
            has_precomputed = bool(
                videos and any(isinstance(v, _PrecomputedRustVideo) for v in videos)
            )
            if (rust_mod is None and not has_precomputed) or not isinstance(
                input_text, str
            ):
                return None
            images = kwargs.get("images")
            allowed_keys = (
                _RUST_GLM5_NEXT_ALLOWED_TOP_LEVEL_MIXED_CALL_KEYS
                if (images and has_precomputed)
                else _RUST_GLM5_NEXT_ALLOWED_TOP_LEVEL_VIDEO_CALL_KEYS
            )
            if any(key not in allowed_keys for key in kwargs):
                return None
            video_metadata = kwargs.get("video_metadata")
            if (
                not videos
                or not video_metadata
                or len(videos) != len(video_metadata)
                or kwargs.get("do_sample_frames") is not False
            ):
                return None
            videos_kwargs = dict(kwargs.get("videos_kwargs", {}))
            if "device" in kwargs and "device" in videos_kwargs:
                return None
            if (
                images
                and "device" in kwargs
                and "device" in kwargs.get("images_kwargs", {})
            ):
                return None
            if _has_unsupported_rust_processor_defaults(processor):
                return None
            video_processor = getattr(processor, "video_processor", None)
            rust_params = _extract_rust_glm5_next_video_params(
                video_processor, videos_kwargs
            )
            if rust_params is None:
                return None
            tokenizer = getattr(processor, "tokenizer", None)
            video_token = getattr(self, "VIDEO_TOKEN", None)
            if (
                tokenizer is None
                or not isinstance(video_token, str)
                or not video_token
                or input_text.count(video_token) != len(videos)
            ):
                return None
            target_id = int(self.IM_TOKEN_ID)
            im_token_str = getattr(self, "IMAGE_TOKEN", None) or (
                tokenizer.convert_ids_to_tokens(target_id)
                if hasattr(tokenizer, "convert_ids_to_tokens")
                else None
            )
            if not images:
                if (
                    isinstance(im_token_str, str)
                    and im_token_str
                    and im_token_str in input_text
                ):
                    return None
            else:
                if (
                    not isinstance(im_token_str, str)
                    or not im_token_str
                    or input_text.count(im_token_str) != len(images)
                ):
                    return None

            want_bf16 = getattr(self, "_pixel_values_dtype", None) == torch.bfloat16
            all_pixels: list[torch.Tensor] = []
            all_grids: list[torch.Tensor] = []
            compact_specs: list[tuple[str, int, int]] = []
            merge_size = int(rust_params["merge_size"])

            for frames, meta in zip(videos, video_metadata, strict=True):
                if isinstance(frames, _PrecomputedRustVideo):
                    pixel_values = frames.pixel_values
                    grid_1x3 = frames.video_grid_thw
                elif has_precomputed:
                    # This video already ran fallback presize inside `io_executor`;
                    # do not re-enter Rust on the event loop; delegate only this video to HF.
                    vid_kwargs = dict(videos_kwargs)
                    if "device" in kwargs:
                        vid_kwargs.setdefault("device", kwargs["device"])
                    with self._temporary_fast_processor_cuda_pool(processor_device):
                        hf_vid = processor.video_processor(
                            videos=[frames],
                            video_metadata=[meta],
                            do_sample_frames=False,
                            return_tensors="pt",
                            **vid_kwargs,
                        )
                    raw_px = hf_vid.get("pixel_values_videos")
                    if raw_px is None:
                        raw_px = hf_vid["pixel_values"]
                    pixel_values = (
                        self._cast_pixel_values(raw_px).to("cpu").contiguous()
                    )
                    grid_1x3 = torch.as_tensor(hf_vid["video_grid_thw"]).to("cpu")
                    if grid_1x3.ndim == 1:
                        grid_1x3 = grid_1x3.unsqueeze(0)
                else:
                    rust_out = (
                        _run_rust_glm5_next_video(
                            rust_mod, frames, rust_params, want_bf16=want_bf16
                        )
                        if rust_mod is not None
                        else None
                    )
                    if rust_out is None:
                        return None
                    pixel_values, grid_1x3 = rust_out
                spec = _build_glm5_next_video_compact_spec(
                    processor,
                    grid_1x3,
                    meta,
                    merge_size=merge_size,
                )
                if spec is None:
                    return None
                all_pixels.append(pixel_values)
                all_grids.append(grid_1x3)
                compact_specs.append(spec)

            # Delegate images in mixed requests directly to `processor.image_processor`
            # (preserving ExactGpuGlm5NextImageProcessor on CUDA and HF CPU path on CPU).
            image_out = None
            image_token_counts: list[int] = []
            if images:
                image_kwargs = dict(kwargs.get("images_kwargs", {}))
                if "device" in kwargs:
                    image_kwargs["device"] = kwargs["device"]
                with self._temporary_fast_processor_cuda_pool(processor_device):
                    image_out = processor.image_processor(
                        images=images, return_tensors="pt", **image_kwargs
                    )
                    self._move_processor_output_to_cpu(image_out)
                img_merge_area = int(processor.image_processor.merge_size) ** 2
                image_token_counts = [
                    int(x)
                    for x in (
                        image_out["image_grid_thw"].prod(-1) // img_merge_area
                    ).tolist()
                ]
                if len(image_token_counts) != len(images):
                    return None

            # Splice compact (1-placeholder-per-frame) replacements into the full
            # prompt in exact left-to-right order before tokenizing so non-special
            # BPE boundaries (e.g. `<|video|>and`) match HF bit-for-bit.
            slot_expansions: list[int] = []
            if not images:
                parts = input_text.split(video_token)
                if len(parts) != len(compact_specs) + 1:
                    return None
                compact_prompt_chunks: list[str] = [parts[0]]
                for (compact_text, grid_t, num_image_tokens), trailing in zip(
                    compact_specs, parts[1:], strict=True
                ):
                    compact_prompt_chunks.append(compact_text)
                    compact_prompt_chunks.append(trailing)
                    slot_expansions.extend([num_image_tokens] * grid_t)
                compact_prompt = "".join(compact_prompt_chunks)
            else:
                pattern = re.compile(
                    f"{re.escape(im_token_str)}|{re.escape(video_token)}"
                )
                compact_prompt_chunks = []
                last_end = 0
                img_i = 0
                vid_i = 0
                for match in pattern.finditer(input_text):
                    compact_prompt_chunks.append(input_text[last_end : match.start()])
                    tok_str = match.group(0)
                    if tok_str == im_token_str:
                        compact_prompt_chunks.append(im_token_str)
                        slot_expansions.append(image_token_counts[img_i])
                        img_i += 1
                    else:
                        compact_text, grid_t, num_image_tokens = compact_specs[vid_i]
                        compact_prompt_chunks.append(compact_text)
                        slot_expansions.extend([num_image_tokens] * grid_t)
                        vid_i += 1
                    last_end = match.end()
                compact_prompt_chunks.append(input_text[last_end:])
                if img_i != len(image_token_counts) or vid_i != len(compact_specs):
                    return None
                compact_prompt = "".join(compact_prompt_chunks)

            add_special_tokens = kwargs.get("add_special_tokens", True)
            compact_ids = tokenizer.encode(
                compact_prompt, add_special_tokens=bool(add_special_tokens)
            )
            if compact_ids.count(target_id) != len(slot_expansions):
                return None

            out_ids: list[int] = []
            slot_idx = 0
            for tok in compact_ids:
                tok_int = int(tok)
                if tok_int == target_id:
                    out_ids.extend([target_id] * slot_expansions[slot_idx])
                    slot_idx += 1
                else:
                    out_ids.append(tok_int)

            expected_total_tokens = sum(slot_expansions)
            if (
                slot_idx != len(slot_expansions)
                or out_ids.count(target_id) != expected_total_tokens
            ):
                return None

            pixel_values_videos = (
                all_pixels[0] if len(all_pixels) == 1 else torch.cat(all_pixels, dim=0)
            )
            video_grid_thw = torch.cat(all_grids, dim=0)
            input_ids_tensor = torch.tensor([out_ids], dtype=torch.long)
            # Emit image keys before video keys to match HF Glm5NextProcessor ordering.
            data: dict[str, Any] = {}
            if image_out is not None:
                data["pixel_values"] = image_out["pixel_values"]
                data["image_grid_thw"] = image_out["image_grid_thw"]
            data["pixel_values_videos"] = pixel_values_videos
            data["video_grid_thw"] = video_grid_thw
            data["input_ids"] = input_ids_tensor
            data["attention_mask"] = torch.ones_like(input_ids_tensor)
            result = BatchFeature(data=data, tensor_type=None)
            self._move_processor_output_to_cpu(result)
            return result
        except Exception as exc:
            if has_precomputed:
                raise
            print_warning_once(
                f"GLM-5-Next Rust video processor failed ({exc}); falling back to Python."
            )
            return None

    def _call_processor(self, processor, input_text, processor_device, kwargs) -> dict:
        kwargs = dict(kwargs)
        prompt_ids_future: Optional[Future] = kwargs.pop("prompt_ids_future", None)
        bypass_rust = bool(kwargs.pop("_bypass_rust_glm5_next", False))
        videos_arg = kwargs.get("videos")
        has_precomputed_rust_videos = isinstance(videos_arg, (list, tuple)) and any(
            isinstance(v, _PrecomputedRustVideo) for v in videos_arg
        )
        if has_precomputed_rust_videos or (
            not bypass_rust
            and _get_rust_glm5_next() is not None
            and isinstance(videos_arg, (list, tuple))
            and "images" not in kwargs
            and "audios" not in kwargs
            and kwargs.get("do_sample_frames") is False
        ):
            rust_video_result = self._call_processor_rust_glm5_next_videos(
                processor, input_text, kwargs, processor_device=processor_device
            )
            if rust_video_result is not None:
                return rust_video_result
            if has_precomputed_rust_videos:
                raise RuntimeError(
                    "GLM-5-Next precomputed Rust video result could not be assembled into prompt tokens"
                )

        if prompt_ids_future is None or "images" not in kwargs or "videos" in kwargs:
            return super()._call_processor(
                processor, input_text, processor_device, kwargs
            )
        image_kwargs = dict(kwargs.get("images_kwargs", {}))
        if "device" in kwargs:
            image_kwargs["device"] = kwargs["device"]
        with self._temporary_fast_processor_cuda_pool(processor_device):
            result = processor.image_processor(
                images=kwargs["images"], return_tensors="pt", **image_kwargs
            )
            self._move_processor_output_to_cpu(result)
        # HF tokenizes the text with the image token repeated once per merged patch;
        # it is a special token, so repeating it in the prompt's ids gives equal ids.
        merge_length = processor.image_processor.merge_size**2
        counts = (result["image_grid_thw"].prod(-1) // merge_length).tolist()
        try:
            input_ids = self._expand_input_ids(
                original_ids=prompt_ids_future.result(),
                counts=counts,
                placeholder_token_id=self.mm_tokens.image_token_id,
            )
        except ValueError:
            return super()._call_processor(
                processor, input_text, processor_device, kwargs
            )
        result["input_ids"] = torch.tensor([input_ids], dtype=torch.long)
        result["attention_mask"] = torch.ones_like(result["input_ids"])
        return result

    def compute_mrope_positions(self, input_ids, mm_items):
        if not _glm4v_uses_mrope(self.hf_config):
            return None, None

        image_grid_thw = None
        video_grid_thw = None
        for item in mm_items:
            if "image_grid_thw" in item.model_specific_data:
                image_grid_thw = item.model_specific_data["image_grid_thw"]
            if "video_grid_thw" in item.model_specific_data:
                video_grid_thw = item.model_specific_data["video_grid_thw"]

        import torch

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids_tensor)
        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index_glm4v(
            input_ids=input_ids_tensor,
            hf_config=self.hf_config,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return mrope_positions.squeeze(1), mrope_position_delta

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        # Bare base64 video must use SGLang's decoder because HF treats it as a path-like string.
        video_urls, video_configs = split_glm_video_items(request_obj.video_data)
        video_processor = getattr(self._processor, "video_processor", None)
        default_video_config = glm_processor_video_config(video_processor)
        default_video_config.update(self.video_config)
        video_configs = _merge_glm_video_configs(default_video_config, video_configs)

        # A multi-turn prompt takes tens of milliseconds to tokenize;
        # do it in a thread while the images are loaded and preprocessed.
        prompt_ids_future = None
        if (
            image_data
            and not video_urls
            and isinstance(input_text, str)
            and not any(self._is_preprocessed_input(item) for item in image_data)
        ):
            with cpu_only_media_tasks():
                prompt_ids_future = self.io_executor.submit(
                    self._encode_image_prompt, input_text
                )
        try:
            base_output = await self.load_mm_data(
                prompt=input_text,
                image_data=image_data,
                video_data=video_urls,
                multimodal_tokens=self.mm_tokens,
            )
            num_images = sum(item is not None for item in image_data or [])
            if num_images and not base_output.images:
                raise ValueError(
                    f"Received {num_images} image(s), but the prompt has no "
                    f"{self.IMAGE_TOKEN} placeholder. Check the chat template or "
                    "input token IDs."
                )
        except BaseException:
            # A failed or cancelled request must not keep its tokenization queued.
            if prompt_ids_future is not None:
                prompt_ids_future.cancel()
            raise

        video_metadata = None
        videos_kwargs = None
        worker_attempted_rust_videos = False
        if base_output.videos and not isinstance(base_output.videos[0], dict):
            videos_kwargs = glm_budget_kwargs(
                video_processor,
                user_max_image_tokens=glm_max_image_tokens_from_configs(video_configs),
                count=len(base_output.videos),
                split=True,
            )
            effective_max_image_tokens = (videos_kwargs or {}).get("max_image_tokens")
            loop = asyncio.get_running_loop()
            rust_params_uncached = None
            if _get_rust_glm5_next() is not None:
                preview_proc_video_cfg = {
                    key: value
                    for key, value in self.video_config.items()
                    if key not in {"fps", "max_frames", "max_tokens_per_frame"}
                }
                if videos_kwargs is not None:
                    preview_proc_video_cfg.update(videos_kwargs)
                uncached_text = getattr(base_output, "input_text", None)
                if (
                    not getattr(request_obj, "audio_data", None)
                    and not getattr(base_output, "audios", None)
                    and "device" not in preview_proc_video_cfg
                    and not (
                        base_output.images and "device" in (self.image_config or {})
                    )
                    and not _has_unsupported_rust_processor_defaults(self._processor)
                    and all(
                        isinstance(v, VideoDecoderWrapper) for v in base_output.videos
                    )
                    and all(
                        not isinstance(img, dict) for img in (base_output.images or ())
                    )
                    and getattr(self._processor, "tokenizer", None) is not None
                    and callable(
                        getattr(self._processor, "replace_frame_token_id", None)
                    )
                    and isinstance(uncached_text, str)
                    and uncached_text.count(self.VIDEO_TOKEN) == len(base_output.videos)
                    and (
                        (
                            not base_output.images
                            and self.IMAGE_TOKEN not in uncached_text
                        )
                        or (
                            bool(base_output.images)
                            and uncached_text.count(self.IMAGE_TOKEN)
                            == len(base_output.images)
                        )
                    )
                ):
                    rust_params_uncached = _extract_rust_glm5_next_video_params(
                        video_processor, preview_proc_video_cfg
                    )
            worker_attempted_rust_videos = rust_params_uncached is not None
            pixel_values_dtype = getattr(self, "_pixel_values_dtype", None)
            want_bf16 = pixel_values_dtype == torch.bfloat16

            decode_tasks = []
            for index, video in enumerate(base_output.videos):
                video_config = _glm_effective_presize_budget(
                    video_configs[index] if index < len(video_configs) else {},
                    effective_max_image_tokens,
                )
                if isinstance(video, VideoDecoderWrapper):
                    if rust_params_uncached is not None:
                        decode_fn = functools.partial(
                            _decode_and_run_rust_video_sync,
                            rust_params=rust_params_uncached,
                            want_bf16=want_bf16,
                            pixel_values_dtype=pixel_values_dtype,
                        )
                    else:
                        decode_fn = glm_sample_and_decode_sync
                    decode_tasks.append(
                        loop.run_in_executor(
                            self.io_executor,
                            decode_fn,
                            video,
                            video_config,
                            video_processor,
                        )
                    )
                elif isinstance(video, list) and (
                    not video or isinstance(video[0], dict)
                ):
                    decode_tasks.append(
                        loop.run_in_executor(
                            self.io_executor, preprocess_video_frames_sync, video
                        )
                    )
                else:
                    decode_tasks.append(
                        asyncio.sleep(
                            0,
                            result=(
                                video,
                                _passthrough_video_metadata(video, video_config),
                            ),
                        )
                    )

            try:
                videos_processed = await asyncio.gather(*decode_tasks)
            finally:
                for video in base_output.videos:
                    close = getattr(video, "close", None)
                    if callable(close):
                        close()
            base_output.videos, metadata = map(list, zip(*videos_processed))
            if metadata and all(item is not None for item in metadata):
                video_metadata = metadata

        combine_kwargs = {}
        if video_metadata is not None:
            # Skip HF resampling because these frames already carry their original indices.
            combine_kwargs["video_metadata"] = video_metadata
            combine_kwargs["do_sample_frames"] = False
            processor_video_config = {
                key: value
                for key, value in self.video_config.items()
                if key not in {"fps", "max_frames", "max_tokens_per_frame"}
            }
            if videos_kwargs is not None:
                processor_video_config.update(videos_kwargs)
            combine_kwargs["processor_video_config"] = processor_video_config
            if (
                base_output.videos
                and (worker_attempted_rust_videos or _get_rust_glm5_next() is not None)
                and not any(
                    isinstance(v, _PrecomputedRustVideo) for v in base_output.videos
                )
            ):
                # Do not run Rust synchronously on the event loop when videos
                # either all fell back in `io_executor` or were not eligible for
                # worker-thread Rust preprocessing.
                combine_kwargs["_bypass_rust_glm5_next"] = True
        if prompt_ids_future is not None:
            combine_kwargs["prompt_ids_future"] = prompt_ids_future

        mm_items, input_ids, ret = await self.process_and_combine_mm_data_async(
            base_output, self.mm_tokens, **combine_kwargs
        )

        input_ids = input_ids.flatten()
        if _glm4v_uses_mrope(self.hf_config):
            mrope_positions, mrope_position_delta = (
                MRotaryEmbedding.get_rope_index_glm4v(
                    input_ids=input_ids.unsqueeze(0),
                    hf_config=self.hf_config,
                    image_grid_thw=getattr(ret, "image_grid_thw", None),
                    video_grid_thw=getattr(ret, "video_grid_thw", None),
                    attention_mask=getattr(ret, "attention_mask", None),
                )
            )
            mrope_positions = mrope_positions.squeeze(1)
        else:
            mrope_positions = None
            mrope_position_delta = None

        return MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )

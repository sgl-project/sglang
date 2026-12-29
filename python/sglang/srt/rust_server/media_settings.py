"""What this server runs for each modality beyond the checkpoint's own processor."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

from sglang.api.v1 import api_types as api
from sglang.srt.hf_transformers.common import (
    _cached_file_exists,
    _resolve_local_or_cached_file,
    resolve_runai_obj_uri,
)
from sglang.srt.runtime_context import get_mm, get_model, get_serving
from sglang.srt.rust_server.multimodal import RustMmModelSpec, RustMmSpec

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

# By name, so that a processor module that failed to import is never imported here.
_QWEN_VL_PROCESSOR = "sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor"
_QWEN_TOKEN_SPACE_STRATEGY = "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl.QwenTokenSpaceProcessStrategy"
_GLM_PROCESSOR = "sglang.srt.multimodal.processors.glm4v.Glm4vImageProcessor"
_NEMOTRON_VL_PROCESSOR = (
    "sglang.srt.multimodal.processors.nano_nemotron_vl.NanoNemotronVLImageProcessor"
)

_INEXACT = api.ModalitySettings(inexact=True)


def resolve_media_settings(
    *, model_config: ModelConfig, processor: Any, mm_spec: Optional[RustMmModelSpec]
) -> Optional[str]:
    """``MediaSettings`` as JSON, or ``None`` for a model without a media processor."""
    from sglang.srt.managers.multimodal_processor import get_mm_processor_cls
    from sglang.srt.managers.tokenizer_manager import get_processor_wrapper
    from sglang.srt.multimodal.token_space_mm_process import serving_processor

    hf_config = model_config.hf_config
    processor_cls = get_mm_processor_cls(hf_config, model_config=model_config)
    if processor_cls is None:
        return None
    if issubclass(processor_cls, serving_processor.TokenSpaceSGLangProcessor):
        processor_cls = processor_cls._strategy_class
    name = f"{processor_cls.__module__}.{processor_cls.__qualname__}"
    # --skip-tokenizer-init leaves the scheduler without a processor.
    processor = processor or get_processor_wrapper()
    mm_config = get_mm().mm_process_config or {}
    image_config = mm_config.get("image", {})
    video_config = mm_config.get("video", {})
    image = video = _INEXACT
    if name in (_QWEN_VL_PROCESSOR, _QWEN_TOKEN_SPACE_STRATEGY):
        # HF merges media options in tokenizer_config.json into only some calls.
        options = {"fps", "min_pixels", "max_pixels"}
        merged = processor.tokenizer.init_kwargs.keys() & options
        if not merged and _sets_only(image_config, "min_pixels", "max_pixels"):
            size = _loaded_size(
                model_type=hf_config.model_type, processor=processor.image_processor
            )
            image = _patched(modality="image", config={**size, **image_config})
        # A Rust pipeline without a video spec refuses video.
        refused = isinstance(mm_spec, RustMmSpec) and mm_spec.video is None
        if not merged and not refused:
            video = _qwen_video(
                model_type=hf_config.model_type,
                video_processor=processor.video_processor,
                video_config=video_config,
                token_space=name == _QWEN_TOKEN_SPACE_STRATEGY,
            )
    elif name == _GLM_PROCESSOR:
        if not image_config:
            image = api.ModalitySettings()
        video = _glm_video(
            video_processor=processor.video_processor, video_config=video_config
        )
    elif name == _NEMOTRON_VL_PROCESSOR:
        # sample_video_frames caps the rate at the source fps, which no rule here states.
        rate = hf_config.video_pruning_rate
        evs = api.MediaStage(kind="reduce", rule="token_pruning", params={"rate": rate})
        video = api.ModalitySettings(stages=[evs] if rate > 0 else [], inexact=True)
    settings = api.MediaSettings(image=image, video=video, audio=_INEXACT)
    return json.dumps(settings.to_json_value())


def _sets_only(config: Dict[str, Any], *keys: str) -> bool:
    """Whether ``config`` holds only ``keys``, as whole numbers or a decimal ``fps``."""
    # JSON readers keep a number exact up to 2**53; an infinity is above it.
    return config.keys() <= set(keys) and all(
        type(value) in (int, float if key == "fps" else int) and abs(value) < 2**53
        for key, value in config.items()
    )


def _loaded_size(*, model_type: str, processor: Any) -> Dict[str, Any]:
    if model_type != "qwen2_vl":
        return {}
    # get_processor replaces the size. The file's min_pixels and max_pixels would win.
    return {"min_pixels": None, "max_pixels": None, "size": dict(processor.size)}


def _patched(
    *, modality: str, config: Dict[str, Any], stages: Sequence[api.MediaStage] = ()
) -> api.ModalitySettings:
    """Settings with ``config`` as a patch on the file that transformers loads it from."""
    if not config:
        return api.ModalitySettings(stages=stages)
    path = resolve_runai_obj_uri(get_serving().tokenizer_path)
    revision = get_model().revision
    file = "video_preprocessor_config.json"
    if modality != "video" or not _cached_file_exists(path, file, revision):
        file = "preprocessor_config.json"
    if _cached_file_exists(path, "processor_config.json", revision):
        nested = _resolve_local_or_cached_file(path, "processor_config.json", revision)
        section = f"{modality}_processor"
        with open(nested, "rb") as f:
            if json.load(f).get(section) is not None:
                file, config = "processor_config.json", {section: config}
    return api.ModalitySettings(config_patches={file: config}, stages=stages)


def _qwen_video(
    *,
    model_type: str,
    video_processor: Any,
    video_config: Dict[str, Any],
    token_space: bool,
) -> api.ModalitySettings:
    from sglang.srt.multimodal import qwen_vl_media_processing as media

    factor = media.IMAGE_FACTOR
    limits = {
        "min_pixels": media.VIDEO_MIN_PIXELS,
        "max_pixels": media.VIDEO_MAX_PIXELS,
        "total_pixels": media.VIDEO_TOTAL_PIXELS,
    }
    if not _sets_only(video_config, "fps", "min_frames", "max_frames", *limits):
        return _INEXACT
    config = _loaded_size(model_type=model_type, processor=video_processor)
    is_qwen3 = model_type not in media.PRE_QWEN3_VL_MODEL_TYPES
    qwen3_token_space = token_space and is_qwen3
    if qwen3_token_space:
        # The engine turns off the HF processor's own resize.
        config["do_resize"] = False
        factor = video_processor.patch_size * video_processor.merge_size
        limits = media.qwen3_vl_video_pixel_limits(factor)
    budget = {key: video_config.get(key, value) for key, value in limits.items()}
    # The engine keeps its own limit at least this far above min_pixels.
    limit = max(limits["max_pixels"], int(budget["min_pixels"] * 1.05))
    max_pixels = video_config.get("max_pixels", limit)
    budget["max_pixels"] = min(max_pixels, limit) if qwen3_token_space else max_pixels
    budget |= {"factor": factor, "frame_factor": media.FRAME_FACTOR}
    sampling = {
        "fps": video_config.get("fps", media.FPS),
        "min_frames": video_config.get("min_frames", media.FPS_MIN_FRAMES),
        "max_frames": video_config.get("max_frames", media.FPS_MAX_FRAMES),
        "count": {"floor_to_factor": media.FRAME_FACTOR},
        "rounding": "round_f32" if qwen3_token_space else "trunc_f64_unique",
    }
    select = api.MediaStage(kind="select", rule="uniform", params=sampling)
    fit = api.MediaStage(kind="fit", rule="clip_pixel_budget", params=budget)
    return _patched(modality="video", config=config, stages=[select, fit])


def _glm_video(
    *, video_processor: Any, video_config: Dict[str, Any]
) -> api.ModalitySettings:
    from sglang.srt.multimodal.processors import glm4v

    checkpoint = glm4v.glm_processor_video_config(video_processor)
    # Bounds per-request options only.
    checkpoint.pop("_max_duration", None)
    merged = {"fps": glm4v.GLM_VIDEO_DEFAULT_FPS, **checkpoint, **video_config}
    # Any other key can resize the frames before the HF processor.
    if not _sets_only(merged, "fps", "max_frames"):
        return _INEXACT
    if "max_frames" not in merged:
        # The engine calls the checkpoint's sample_frames for every video.
        sampling = {"do_sample_frames": True, **video_config}
        return _patched(modality="video", config=sampling)
    # glm_sample_frame_indices has no keep-every-frame branch for a short clip.
    params = {**merged, "step_divisor": 1, "sparse_clip": "walk"}
    walk = api.MediaStage(kind="select", rule="rate_walk", params=params)
    return api.ModalitySettings(stages=[walk])

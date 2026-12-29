"""``GetModelInfoResponse.media_settings``: what this server runs for each
modality beyond the checkpoint's processor files."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Dict, Optional

import msgspec

from sglang.api.v1 import api_types as api
from sglang.srt.hf_transformers.common import (
    _cached_file_exists,
    _resolve_local_or_cached_file,
)
from sglang.srt.runtime_context import get_mm
from sglang.srt.rust_server.multimodal import RustMmModelSpec, RustMmSpec

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

# By name, so that a module that failed to import is never imported here.
_QWEN_VL_PROCESSOR = "sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor"
_QWEN_TOKEN_SPACE_STRATEGY = "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl.QwenTokenSpaceProcessStrategy"
_GLM_PROCESSOR = "sglang.srt.multimodal.processors.glm4v.Glm4vImageProcessor"
_NEMOTRON_VL_PROCESSOR = (
    "sglang.srt.multimodal.processors.nano_nemotron_vl.NanoNemotronVLImageProcessor"
)

# A modality whose host steps no rule here states.
_INEXACT = api.ModalitySettings(inexact=True)


def resolve_media_settings(
    *,
    model_config: ModelConfig,
    processor: Any,
    mm_spec: Optional[RustMmModelSpec],
) -> Optional[str]:
    """The ``sglang.api.v1`` JSON of ``MediaSettings``, or ``None`` for a
    model without a media processor."""
    from sglang.srt.managers.multimodal_processor import get_mm_processor_cls
    from sglang.srt.multimodal.token_space_mm_process.serving_processor import (
        TokenSpaceSGLangProcessor,
    )

    processor_cls = get_mm_processor_cls(
        model_config.hf_config, model_config=model_config
    )
    if processor_cls is None:
        return None
    if issubclass(processor_cls, TokenSpaceSGLangProcessor):
        processor_cls = processor_cls._strategy_class
    name = f"{processor_cls.__module__}.{processor_cls.__qualname__}"
    mm_config = get_mm().mm_process_config or {}
    video_config = mm_config.get("video", {})
    image = api.ModalitySettings(
        config_patches=_config_patches(
            model_config=model_config,
            modality="image",
            config=mm_config.get("image", {}),
        )
    )
    if isinstance(mm_spec, RustMmSpec) and mm_spec.video is None:
        # This Rust pipeline refuses video.
        video = _INEXACT
    elif name in (_QWEN_VL_PROCESSOR, _QWEN_TOKEN_SPACE_STRATEGY):
        video = _qwen_video(
            model_config=model_config,
            processor=processor,
            video_config=video_config,
            token_space=name == _QWEN_TOKEN_SPACE_STRATEGY,
        )
    elif name == _GLM_PROCESSOR:
        video = _glm_video(
            model_config=model_config, processor=processor, video_config=video_config
        )
    elif name == _NEMOTRON_VL_PROCESSOR:
        video = _nemotron_video(rate=model_config.hf_config.video_pruning_rate)
    else:
        image = video = _INEXACT
    image, video, audio = (
        msgspec.structs.replace(modality, spec_patch={})
        for modality in (image, video, _INEXACT)
    )
    settings = api.MediaSettings(image=image, video=video, audio=audio)
    return json.dumps(settings.to_json_value())


def _config_patches(
    *, model_config: ModelConfig, modality: str, config: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """``config`` as a merge patch on the checkpoint file that transformers
    loads the modality's processor config from."""
    if not config:
        return None
    path, revision = model_config.model_path, model_config.revision
    section = f"{modality}_processor"
    if _cached_file_exists(path, "processor_config.json", revision):
        with open(
            _resolve_local_or_cached_file(path, "processor_config.json", revision)
        ) as f:
            if section in json.load(f):
                return {"processor_config.json": {section: config}}
    if modality == "video" and _cached_file_exists(
        path, "video_preprocessor_config.json", revision
    ):
        return {"video_preprocessor_config.json": config}
    return {"preprocessor_config.json": config}


def _qwen_video(
    *,
    model_config: ModelConfig,
    processor: Any,
    video_config: Dict[str, Any],
    token_space: bool,
) -> api.ModalitySettings:
    from sglang.srt.multimodal import qwen_vl_media_processing as media
    from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
        PRE_QWEN3_VL_MODEL_TYPES,
    )

    # A fixed frame count or frame size takes a path that no rule here states.
    if video_config.keys() & {"nframes", "resized_height", "resized_width"}:
        return _INEXACT
    if (
        token_space
        and model_config.hf_config.model_type not in PRE_QWEN3_VL_MODEL_TYPES
    ):
        rounding = "round_f32"
        factor = (
            processor.video_processor.patch_size * processor.video_processor.merge_size
        )
        limits = media.qwen3_vl_video_pixel_limits(factor)
    else:
        rounding = "trunc_f64_unique"
        factor = media.IMAGE_FACTOR
        limits = {
            "min_pixels": media.VIDEO_MIN_PIXELS,
            "max_pixels": media.VIDEO_MAX_PIXELS,
            "total_pixels": media.VIDEO_TOTAL_PIXELS,
        }
    rates = {
        "fps": media.FPS,
        "min_frames": media.FPS_MIN_FRAMES,
        "max_frames": media.FPS_MAX_FRAMES,
    }
    select = api.MediaStage(
        kind="select",
        rule="uniform",
        params={
            **{key: video_config.get(key, value) for key, value in rates.items()},
            "count": {"floor_to_factor": media.FRAME_FACTOR},
            "rounding": rounding,
        },
    )
    fit = api.MediaStage(
        kind="fit",
        rule="clip_pixel_budget",
        params={
            **{key: video_config.get(key, value) for key, value in limits.items()},
            "factor": factor,
            "frame_factor": media.FRAME_FACTOR,
        },
    )
    return api.ModalitySettings(
        config_patches=_config_patches(
            model_config=model_config,
            modality="video",
            config={
                key: value
                for key, value in video_config.items()
                if key not in media.QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
            },
        ),
        stages=[select, fit],
    )


def _glm_video(
    *, model_config: ModelConfig, processor: Any, video_config: Dict[str, Any]
) -> api.ModalitySettings:
    from sglang.srt.multimodal.processors.glm4v import (
        GLM_VIDEO_DEFAULT_FPS,
        glm_processor_video_config,
    )

    defaults = glm_processor_video_config(getattr(processor, "video_processor", None))
    merged = {**defaults, **video_config}
    # The other keys change the per-frame token budget, and a checkpoint token cap
    # resizes each frame before the HF processor; no rule here states either.
    if video_config.keys() - {"fps", "max_frames"} or "_presize_budget" in merged:
        return _INEXACT
    if merged.get("max_frames") is None:
        # The checkpoint's own sample_frames, at the configured rate.
        return api.ModalitySettings(
            config_patches=_config_patches(
                model_config=model_config, modality="video", config=video_config
            )
        )
    walk = api.MediaStage(
        kind="select",
        rule="rate_walk",
        params={
            "fps": merged.get("fps", GLM_VIDEO_DEFAULT_FPS),
            "max_frames": merged["max_frames"],
            "step_divisor": 1,
            # glm_sample_frame_indices has no keep-every-frame branch for a short clip.
            "sparse_clip": "walk",
        },
    )
    return api.ModalitySettings(stages=[walk])


def _nemotron_video(*, rate: float) -> api.ModalitySettings:
    # sample_video_frames caps the rate at the source fps, which no rule here states.
    if rate <= 0:
        return _INEXACT
    pruning = api.MediaStage(kind="reduce", rule="token_pruning", params={"rate": rate})
    return api.ModalitySettings(stages=[pruning], inexact=True)

"""``GetModelInfoResponse.media_settings``: what this server runs for each
modality beyond the checkpoint's processor files, so that a router counts media
tokens as this server does."""

from __future__ import annotations

import json
import math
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

# The Python processors whose host media steps this module states, by name so
# that a module that failed to import is never imported here.
_QWEN_VL_PROCESSOR = "sglang.srt.multimodal.processors.qwen_vl.QwenVLImageProcessor"
_QWEN_TOKEN_SPACE_STRATEGY = "sglang.srt.multimodal.token_space_mm_process.models.qwen_vl.QwenTokenSpaceProcessStrategy"
_GLM_PROCESSOR = "sglang.srt.multimodal.processors.glm4v.Glm4vImageProcessor"
_NEMOTRON_VL_PROCESSOR = (
    "sglang.srt.multimodal.processors.nano_nemotron_vl.NanoNemotronVLImageProcessor"
)

# Each modality's section of processor_config.json, then the files that hold
# its config without one, as transformers v5 loads them.
_CONFIG_FILES = {
    "image": ("image_processor", ("preprocessor_config.json",)),
    "video": (
        "video_processor",
        ("video_preprocessor_config.json", "preprocessor_config.json"),
    ),
    "audio": ("feature_extractor", ("preprocessor_config.json",)),
}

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
    image = _patched(
        model_config=model_config, modality="image", config=mm_config.get("image", {})
    )
    video = _INEXACT
    if name in (_QWEN_VL_PROCESSOR, _QWEN_TOKEN_SPACE_STRATEGY):
        # The Rust pipeline refuses video when its spec takes none.
        if not isinstance(mm_spec, RustMmSpec) or mm_spec.video is not None:
            video = _qwen_video(
                model_config=model_config,
                video_config=video_config,
                qwen3_factor=_qwen3_factor(
                    model_config=model_config,
                    processor=processor,
                    token_space=name == _QWEN_TOKEN_SPACE_STRATEGY,
                ),
            )
    elif name == _GLM_PROCESSOR:
        video = _glm_video(
            model_config=model_config,
            video_processor=getattr(processor, "video_processor", None),
            video_config=video_config,
        )
    elif name == _NEMOTRON_VL_PROCESSOR:
        video = _nemotron_video(model_config=model_config)
    else:
        image = _INEXACT
    image, video, audio = (
        msgspec.structs.replace(modality, spec_patch={})
        for modality in (image, video, _INEXACT)
    )
    settings = api.MediaSettings(image=image, video=video, audio=audio)
    return json.dumps(settings.to_json_value())


def _config_patches(
    *, model_config: ModelConfig, modality: str, config: Dict[str, Any]
) -> Optional[Dict[str, Any]]:
    """``config`` as a merge patch on the checkpoint file that holds the
    modality's processor config, or ``None`` for an empty ``config``."""
    if not config:
        return None
    path, revision = model_config.model_path, model_config.revision
    section, names = _CONFIG_FILES[modality]
    if _cached_file_exists(path, "processor_config.json", revision):
        with open(
            _resolve_local_or_cached_file(path, "processor_config.json", revision)
        ) as f:
            if section in json.load(f):
                return {"processor_config.json": {section: config}}
    name = next((n for n in names if _cached_file_exists(path, n, revision)), names[-1])
    return {name: config}


def _patched(
    *, model_config: ModelConfig, modality: str, config: Dict[str, Any]
) -> api.ModalitySettings:
    return api.ModalitySettings(
        config_patches=_config_patches(
            model_config=model_config, modality=modality, config=config
        )
    )


def _qwen3_factor(
    *, model_config: ModelConfig, processor: Any, token_space: bool
) -> Optional[int]:
    from sglang.srt.multimodal.token_space_mm_process.models.qwen_vl import (
        PRE_QWEN3_VL_MODEL_TYPES,
    )

    if not token_space or model_config.hf_config.model_type in PRE_QWEN3_VL_MODEL_TYPES:
        return None
    return processor.video_processor.patch_size * processor.video_processor.merge_size


def _qwen_video(
    *,
    model_config: ModelConfig,
    video_config: Dict[str, Any],
    qwen3_factor: Optional[int],
) -> api.ModalitySettings:
    """SGLang samples and resizes the frames as qwen-vl-utils' fetch_video does,
    ahead of the HF video processor. ``qwen3_factor``: the patch grid of the
    Qwen3-VL route, or ``None`` on the route that truncates its linspace."""
    from sglang.srt.multimodal import qwen_vl_media_processing as media

    patches = _config_patches(
        model_config=model_config,
        modality="video",
        config={
            key: value
            for key, value in video_config.items()
            if key not in media.QWEN_VIDEO_PREPROCESS_CONFIG_KEYS
        },
    )
    # A fixed frame count or frame size takes a path that no rule here states.
    if video_config.keys() & {"nframes", "resized_height", "resized_width"}:
        return api.ModalitySettings(config_patches=patches, inexact=True)
    if qwen3_factor is None:
        pixels = {
            "factor": media.IMAGE_FACTOR,
            "min_pixels": media.VIDEO_MIN_PIXELS,
            "max_pixels": media.VIDEO_MAX_PIXELS,
            "total_pixels": media.VIDEO_TOTAL_PIXELS,
        }
    else:
        pixels = {
            "factor": qwen3_factor,
            **media.qwen3_vl_video_pixel_limits(qwen3_factor),
        }
    select = api.MediaStage(
        kind="select",
        rule="uniform",
        params={
            "fps": float(video_config.get("fps", media.FPS)),
            # Exact: smart_nframes rounds both bounds to the factor anyway.
            "min_frames": math.ceil(
                video_config.get("min_frames", media.FPS_MIN_FRAMES)
            ),
            "max_frames": math.floor(
                video_config.get("max_frames", media.FPS_MAX_FRAMES)
            ),
            "count": {"floor_to_factor": media.FRAME_FACTOR},
            "rounding": "trunc_f64_unique" if qwen3_factor is None else "round_f32",
        },
    )
    fit = api.MediaStage(
        kind="fit",
        rule="clip_pixel_budget",
        params={
            **pixels,
            **{
                key: video_config[key]
                for key in ("min_pixels", "max_pixels", "total_pixels")
                if key in video_config
            },
            "frame_factor": media.FRAME_FACTOR,
        },
    )
    return api.ModalitySettings(config_patches=patches, stages=[select, fit])


def _glm_video(
    *,
    model_config: ModelConfig,
    video_processor: Any,
    video_config: Dict[str, Any],
) -> api.ModalitySettings:
    from sglang.srt.multimodal.processors.glm4v import (
        GLM_VIDEO_DEFAULT_FPS,
        glm_processor_video_config,
    )

    merged = {**glm_processor_video_config(video_processor), **video_config}
    # The other keys change the per-frame token budget, and a checkpoint token cap
    # resizes each frame before the HF processor; no rule here states either.
    if video_config.keys() - {"fps", "max_frames"} or "_presize_budget" in merged:
        return _INEXACT
    if merged.get("max_frames") is not None:
        # glm_sample_frame_indices: no keep-every-frame branch for a short clip.
        fps = merged.get("fps")
        walk = api.MediaStage(
            kind="select",
            rule="rate_walk",
            params={
                "fps": GLM_VIDEO_DEFAULT_FPS if fps is None else float(fps),
                "max_frames": int(merged["max_frames"]),
                "step_divisor": 1,
                "sparse_clip": "walk",
            },
        )
        return api.ModalitySettings(stages=[walk])
    # The checkpoint's own sample_frames, at the configured rate.
    return _patched(model_config=model_config, modality="video", config=video_config)


def _nemotron_video(*, model_config: ModelConfig) -> api.ModalitySettings:
    # sample_video_frames caps the rate at the source fps, which no rule here states.
    rate = model_config.hf_config.video_pruning_rate
    if rate <= 0:
        return _INEXACT
    pruning = api.MediaStage(
        kind="reduce", rule="token_pruning", params={"rate": float(rate)}
    )
    return api.ModalitySettings(stages=[pruning], inexact=True)

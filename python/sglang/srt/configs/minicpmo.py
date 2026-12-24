# Copyright 2026 The SGLang team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Sglang-side ``PretrainedConfig`` for MiniCPM-o checkpoints.

MiniCPM-o checkpoints keep every backbone field at the config root. 2.6/4.5 are
dense Qwen2/Qwen3 models, while the MiniCPM-o 5.5 hybrid checkpoint (``text_model_type
= qwen3_5_moe_text``) is a Qwen3.5 MoE/Gated DeltaNet backbone with canvas
M-RoPE. This module normalizes both shapes so downstream code sees the
sub-configs it expects (``text_config`` / ``vision_config``) while legacy flat
attributes (``query_num``, ``audio_config``, ``slice_config``) stay reachable.
"""

from typing import Any, Dict, Optional, Sequence, Tuple

from transformers import PretrainedConfig, Qwen2Config, Qwen3Config
from transformers.models.whisper.configuration_whisper import WhisperConfig

from sglang.srt.configs.minicpmv4_6 import MiniCPMV4_6VisionConfig
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig

HYBRID_TEXT_MODEL_TYPE = "qwen3_5_moe_text"
_FULL_ATTENTION = "full_attention"
_LINEAR_ATTENTION = "linear_attention"

# Config-root keys that describe the omni wrapper rather than the text backbone.
_OMNI_ONLY_KEYS = (
    "vision_config",
    "audio_config",
    "tts_config",
    "slice_config",
    "auto_map",
    "version",
    "text_model_type",
    "vision_model_type",
    "query_num",
    "image_size",
    "drop_vision_last_layer",
    "batch_vision_input",
    "use_image_id",
    "vision_batch_size",
    "audio_pool_step",
    "audio_chunk_length",
    "stream_input",
    "listen_speak_type",
    "init_vision",
    "init_audio",
    "init_tts",
    "insert_layer_id",
    "downsample_mode",
    "mrope_mode",
    "merge_kernel_size",
    "merger_times",
    "slice_mode",
)

_TEXT_CONFIG_CLASSES = {
    "qwen3_5_moe_text": Qwen3_5MoeTextConfig,
    "qwen3": Qwen3Config,
    "qwen2": Qwen2Config,
}


class MiniCPMVSliceConfig(PretrainedConfig):
    model_type = "minicpmv"

    def __init__(
        self,
        patch_size: int = 14,
        max_slice_nums: int = 9,
        scale_resolution: int = 448,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.patch_size = patch_size
        self.max_slice_nums = max_slice_nums
        self.scale_resolution = scale_resolution


def is_minicpm_o_hybrid_config(config: PretrainedConfig) -> bool:
    """Whether the checkpoint runs the Qwen3.5 hybrid (GDN + MoE) backbone."""
    return getattr(config, "text_model_type", None) == HYBRID_TEXT_MODEL_TYPE


def _parse_version(version: Any) -> Optional[Tuple[int, ...]]:
    if version is None:
        return None
    try:
        return tuple(int(part) for part in str(version).split("."))
    except ValueError:
        return None


def _text_model_kind(
    version: Optional[Tuple[int, ...]], text_model_type: Optional[str]
) -> str:
    if text_model_type == HYBRID_TEXT_MODEL_TYPE:
        return HYBRID_TEXT_MODEL_TYPE
    if version is not None and version >= (4, 5):
        return "qwen3"
    return "qwen2"


def _derive_full_attention_interval(layer_types: Sequence[str]) -> int:
    """Infer the period ``Qwen3NextConfig.layers_block_type`` expands.

    That property marks layer ``i`` as full attention iff
    ``(i + 1) % full_attention_interval == 0``. Checkpoints that ship only
    ``layer_types`` therefore encode the same information, and a pattern that
    does not match any period is rejected rather than silently misread. Only
    ``full_attention`` and ``linear_attention`` are valid layer types.
    """
    interval = 0
    for position, layer_type in enumerate(layer_types, start=1):
        if layer_type == _FULL_ATTENTION:
            is_full = True
        elif layer_type == _LINEAR_ATTENTION:
            is_full = False
        else:
            raise ValueError(
                "Cannot derive full_attention_interval from layer_types: "
                f"layer {position - 1} has unknown layer_type {layer_type!r}; "
                f"expected {_FULL_ATTENTION!r} or {_LINEAR_ATTENTION!r}"
            )
        if is_full and interval == 0:
            interval = position
        expected_full = interval != 0 and position % interval == 0
        if is_full != expected_full:
            raise ValueError(
                "Cannot derive full_attention_interval from layer_types: "
                f"layer {position - 1} is {layer_type!r}, expected "
                f"{(_FULL_ATTENTION if expected_full else _LINEAR_ATTENTION)!r}"
            )
    return interval or len(layer_types) + 1


def _sub_config(
    value: Any,
    config_class: type,
    drop_keys: Tuple[str, ...],
) -> PretrainedConfig:
    if isinstance(value, config_class):
        return value
    if value is None:
        return config_class()
    if isinstance(value, dict):
        fields = {k: v for k, v in value.items() if k not in drop_keys}
        return config_class(**fields)
    if isinstance(value, PretrainedConfig):
        return config_class(**value.to_dict())
    raise TypeError(f"Unsupported config value: {type(value)}")


class MiniCPMOConfig(PretrainedConfig):
    model_type = "minicpmo"

    def __init__(
        self,
        text_config: Optional[Any] = None,
        vision_config: Optional[Any] = None,
        audio_config: Optional[Any] = None,
        tts_config: Optional[Any] = None,
        slice_config: Optional[Any] = None,
        version: Optional[str] = None,
        text_model_type: Optional[str] = None,
        vision_model_type: Optional[str] = None,
        query_num: int = 64,
        image_size: int = 448,
        drop_vision_last_layer: bool = True,
        batch_vision_input: bool = True,
        use_image_id: bool = True,
        vision_batch_size: int = 16,
        audio_pool_step: int = 5,
        audio_chunk_length: float = 1.0,
        stream_input: bool = False,
        listen_speak_type: str = "asr",
        init_vision: bool = True,
        init_audio: bool = True,
        init_tts: bool = True,
        insert_layer_id: int = 6,
        downsample_mode: str = "16x",
        mrope_mode: str = "disabled",
        merge_kernel_size: Tuple[int, int] = (2, 2),
        merger_times: int = 1,
        slice_mode: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        self.version = version
        self.text_model_type = text_model_type
        self.vision_model_type = vision_model_type
        self.query_num = query_num
        self.image_size = image_size
        self.drop_vision_last_layer = drop_vision_last_layer
        self.batch_vision_input = batch_vision_input
        self.use_image_id = use_image_id
        self.vision_batch_size = vision_batch_size
        self.audio_pool_step = audio_pool_step
        self.audio_chunk_length = audio_chunk_length
        self.stream_input = stream_input
        self.listen_speak_type = listen_speak_type
        self.init_vision = init_vision
        self.init_audio = init_audio
        self.init_tts = init_tts
        self.insert_layer_id = insert_layer_id
        self.downsample_mode = downsample_mode
        self.mrope_mode = mrope_mode
        self.merge_kernel_size = tuple(merge_kernel_size)
        self.merger_times = merger_times
        self.slice_mode = slice_mode

        text_fields = {
            key: value
            for key, value in self.to_dict().items()
            if key not in _OMNI_ONLY_KEYS and key != "model_type"
        }
        self.text_config = self._build_text_config(
            text_fields, text_config, version, text_model_type
        )

        self.vision_config = _sub_config(
            vision_config,
            MiniCPMV4_6VisionConfig,
            drop_keys=("model_type", "_attn_implementation_autoset"),
        )
        self.vision_config.insert_layer_id = insert_layer_id
        self.vision_config._attn_implementation = self._attn_implementation or "eager"
        self.patch_size = self.vision_config.patch_size

        # Legacy 2.6/4.5 checkpoints load these modules; MiniCPM-o 5.5 skips audio/TTS.
        self.audio_config = _sub_config(
            audio_config,
            WhisperConfig,
            drop_keys=("_attn_implementation_autoset",),
        )
        self.tts_config = _sub_config(tts_config, PretrainedConfig, drop_keys=())
        self.slice_config = (
            MiniCPMVSliceConfig(max_slice_nums=1)
            if slice_config is None
            else _sub_config(
                slice_config,
                MiniCPMVSliceConfig,
                drop_keys=("model_type",),
            )
        )

    def _build_text_config(
        self,
        text_fields: Dict[str, Any],
        text_config: Optional[Any],
        version: Optional[str],
        text_model_type: Optional[str],
    ) -> PretrainedConfig:
        kind = _text_model_kind(_parse_version(version), text_model_type)
        config_class = _TEXT_CONFIG_CLASSES[kind]
        if isinstance(text_config, config_class):
            return text_config
        fields = dict(text_fields)
        if isinstance(text_config, PretrainedConfig):
            fields.update(text_config.to_dict())
        elif isinstance(text_config, dict):
            fields.update(text_config)
        elif text_config is not None:
            raise TypeError(f"Unsupported text_config type: {type(text_config)}")
        if fields.get("full_attention_interval") is None and fields.get("layer_types"):
            fields["full_attention_interval"] = _derive_full_attention_interval(
                fields["layer_types"]
            )
        fields["model_type"] = config_class.model_type
        fields["architectures"] = [config_class.__name__]
        return config_class(**fields)


__all__ = [
    "MiniCPMOConfig",
    "MiniCPMVSliceConfig",
    "is_minicpm_o_hybrid_config",
]

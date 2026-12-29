# SPDX-License-Identifier: Apache-2.0
# Adapted from sensenova/SenseNova-Decision-4B (Apache-2.0):
# https://huggingface.co/sensenova/SenseNova-Decision-4B
"""Configuration, native processor discovery, and layout helpers for SenseNova-Decision."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

from transformers.utils import cached_file

from sglang.srt.configs.qwen3_5 import (
    Qwen3_5Config,
    Qwen3_5TextConfig,
    Qwen3_5VisionConfig,
)

SENSENOVA_DECISION_MODEL_TYPE = "sensenova_decision"
SENSENOVA_DECISION_ARCH = "SenseNovaDecisionModel"
SENSENOVA_DECISION_SIDECAR = "sensenova_decision/config.json"
SENSENOVA_NATIVE_SUBDIR = "native"

_NATIVE_REQUIRED_FILES = ("tokenizer_config.json", "tokenizer.json")
_NATIVE_OPTIONAL_FILES = (
    "config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)

LAYOUT_MODE_CLASSIFICATION = 0
LAYOUT_MODE_BBOX = 1
LAYOUT_MODE_TEMPORAL = 2

_DEFAULT_TASKS = ("choice", "noul", "score", "bbox", "temporal_grounding")
_DEFAULT_READOUT_TOKEN_ID = 248062


class SenseNovaDecisionConfig(Qwen3_5Config):
    """Hugging Face config for SenseNova-Decision checkpoints backed by Qwen3.5."""

    model_type = SENSENOVA_DECISION_MODEL_TYPE
    sub_configs = {
        "vision_config": Qwen3_5VisionConfig,
        "text_config": Qwen3_5TextConfig,
    }

    def __init__(
        self,
        backbone_config: Optional[dict[str, Any]] = None,
        text_config: Any = None,
        vision_config: Any = None,
        num_classes: int = 255,
        readout_token_id: int = _DEFAULT_READOUT_TOKEN_ID,
        tasks: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ):
        merged_kwargs = dict(kwargs)
        if backbone_config is not None:
            backbone = (
                copy.deepcopy(backbone_config)
                if isinstance(backbone_config, dict)
                else backbone_config.to_dict()
            )
            if text_config is None:
                text_config = backbone.pop("text_config", None)
            else:
                backbone.pop("text_config", None)
            if vision_config is None:
                vision_config = backbone.pop("vision_config", None)
            else:
                backbone.pop("vision_config", None)
            backbone.pop("model_type", None)
            backbone.pop("architectures", None)
            for key, value in backbone.items():
                merged_kwargs.setdefault(key, value)

        if isinstance(text_config, dict):
            text_config = dict(text_config)
            text_config["is_causal"] = False
        elif text_config is not None:
            text_config.is_causal = False

        if isinstance(vision_config, dict):
            vision_config = dict(vision_config)

        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            **merged_kwargs,
        )
        # Full-attention layers read each complete question prompt bidirectionally
        # while linear-attention Gated DeltaNet layers stay causal.
        self.text_config.is_causal = False
        self.num_classes = int(num_classes)
        self.readout_token_id = int(readout_token_id)
        self.tasks = list(tasks) if tasks is not None else list(_DEFAULT_TASKS)
        self.backbone_config = (
            copy.deepcopy(backbone_config)
            if isinstance(backbone_config, dict)
            else backbone_config
        )


def is_sensenova_decision(hf_config: Any) -> bool:
    """Return True when ``hf_config`` identifies a SenseNova-Decision checkpoint."""
    if isinstance(hf_config, SenseNovaDecisionConfig):
        return True
    if hf_config is None:
        return False
    if hf_config.model_type == SENSENOVA_DECISION_MODEL_TYPE:
        return True
    architectures = hf_config.architectures or ()
    return SENSENOVA_DECISION_ARCH in architectures


def _validate_marker_group(group: Any, *, name: str, expected_len: int) -> None:
    if not isinstance(group, dict):
        raise ValueError(f"SenseNova-Decision sidecar head.{name} must be an object")
    markers = group.get("markers")
    marker_ids = group.get("marker_token_ids")
    if (
        not isinstance(markers, list)
        or len(markers) != expected_len
        or not all(isinstance(item, str) and item for item in markers)
    ):
        raise ValueError(
            f"SenseNova-Decision sidecar head.{name}.markers must list {expected_len} tokens"
        )
    if (
        not isinstance(marker_ids, list)
        or len(marker_ids) != expected_len
        or not all(
            isinstance(item, int) and not isinstance(item, bool) and item >= 0
            for item in marker_ids
        )
    ):
        raise ValueError(
            f"SenseNova-Decision sidecar head.{name}.marker_token_ids must list {expected_len} token IDs"
        )
    for width_key in ("intermediate_size", "confidence_size"):
        width = group.get(width_key)
        if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
            raise ValueError(
                f"SenseNova-Decision sidecar head.{name}.{width_key} must be a positive integer"
            )


def _validate_sidecar_config(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("SenseNova-Decision sidecar config must be a JSON object")
    settings = raw.get("settings")
    codes = raw.get("codes")
    head = raw.get("head")
    if not isinstance(settings, dict) or not isinstance(head, dict):
        raise ValueError(
            "SenseNova-Decision sidecar config requires 'settings' and 'head' objects"
        )
    num_classes = head.get("num_classes")
    if (
        not isinstance(num_classes, int)
        or isinstance(num_classes, bool)
        or num_classes <= 0
    ):
        raise ValueError(
            "SenseNova-Decision sidecar head.num_classes must be a positive integer"
        )
    if (
        not isinstance(codes, list)
        or len(codes) < num_classes
        or not all(isinstance(code, str) and code for code in codes)
    ):
        raise ValueError(
            "SenseNova-Decision sidecar codes must cover head.num_classes entries"
        )
    for key in ("text_max_tokens", "image_min_tokens"):
        val = settings.get(key)
        if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
            raise ValueError(
                f"SenseNova-Decision sidecar settings.{key} must be a positive integer"
            )
    image_max_pixels = head.get("image_max_pixels")
    if (
        not isinstance(image_max_pixels, int)
        or isinstance(image_max_pixels, bool)
        or image_max_pixels <= 0
    ):
        raise ValueError(
            "SenseNova-Decision sidecar head.image_max_pixels must be a positive integer"
        )
    _validate_marker_group(head.get("bbox"), name="bbox", expected_len=4)
    _validate_marker_group(head.get("temporal"), name="temporal", expected_len=2)
    video_config = head["temporal"].get("video_config")
    if not isinstance(video_config, dict):
        raise ValueError(
            "SenseNova-Decision sidecar head.temporal.video_config must be an object"
        )
    return raw


def load_sensenova_decision_config(
    model_path: str, revision: Optional[str] = None
) -> dict[str, Any]:
    """Load and validate ``sensenova_decision/config.json`` from a checkpoint."""
    local_sidecar = Path(model_path) / SENSENOVA_DECISION_SIDECAR
    if local_sidecar.is_file():
        path = str(local_sidecar)
    else:
        path = cached_file(
            model_path,
            SENSENOVA_DECISION_SIDECAR,
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
    if path is None:
        raise ValueError(
            f"SenseNova-Decision checkpoint '{model_path}' is missing "
            f"'{SENSENOVA_DECISION_SIDECAR}'"
        )
    with open(path, encoding="utf-8") as handle:
        return _validate_sidecar_config(json.load(handle))


def resolve_sensenova_native_dir(
    model_path: str, revision: Optional[str] = None
) -> Optional[str]:
    """Resolve the checkpoint's ``native/`` tokenizer and processor directory."""
    if os.path.isdir(model_path):
        local_native = Path(model_path) / SENSENOVA_NATIVE_SUBDIR
        if (local_native / "tokenizer_config.json").is_file():
            return str(local_native)
        return None

    resolved_parent: Optional[Path] = None
    for filename in _NATIVE_REQUIRED_FILES:
        file_path = cached_file(
            model_path,
            f"{SENSENOVA_NATIVE_SUBDIR}/{filename}",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
        if file_path is None:
            return None
        resolved_parent = Path(file_path).parent

    for filename in _NATIVE_OPTIONAL_FILES:
        cached_file(
            model_path,
            f"{SENSENOVA_NATIVE_SUBDIR}/{filename}",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
        )
    return str(resolved_parent) if resolved_parent is not None else None


def pack_sensenova_decision_layout(
    mode: int,
    *,
    num_keys: Optional[int] = None,
    positions: Optional[Sequence[int]] = None,
) -> list[int]:
    """Pack a SenseNova-Decision readout instruction into ``decision_layout``."""
    if mode == LAYOUT_MODE_CLASSIFICATION:
        if num_keys is None or num_keys <= 0:
            raise ValueError("classification layout requires a positive num_keys")
        return [LAYOUT_MODE_CLASSIFICATION, int(num_keys)]
    if mode == LAYOUT_MODE_BBOX:
        if positions is None or len(positions) != 4:
            raise ValueError("bbox layout requires 4 marker positions")
        return [LAYOUT_MODE_BBOX, *(int(pos) for pos in positions)]
    if mode == LAYOUT_MODE_TEMPORAL:
        if positions is None or len(positions) != 2:
            raise ValueError("temporal layout requires 2 marker positions")
        return [LAYOUT_MODE_TEMPORAL, *(int(pos) for pos in positions)]
    raise ValueError(f"unsupported SenseNova-Decision layout mode: {mode}")


def _is_plain_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_sensenova_decision_layout(
    layout: Any,
    prompt_len: int,
    *,
    num_classes: int,
    input_ids: Optional[Sequence[int]] = None,
    readout_token_id: Optional[int] = None,
    bbox_marker_ids: Optional[Sequence[int]] = None,
    temporal_marker_ids: Optional[Sequence[int]] = None,
) -> Tuple[int, Tuple[int, ...]]:
    """Validate and unpack a SenseNova-Decision ``decision_layout``."""
    if (
        not isinstance(layout, list)
        or len(layout) < 2
        or not all(_is_plain_int(item) for item in layout)
    ):
        raise ValueError("SenseNova-Decision decision_layout must be a list of ints")
    if prompt_len <= 0:
        raise ValueError("SenseNova-Decision prompt must be non-empty")

    mode = layout[0]
    if mode == LAYOUT_MODE_CLASSIFICATION:
        if len(layout) != 2:
            raise ValueError("classification decision_layout expects 2 elements")
        num_keys = layout[1]
        if num_keys < 1 or num_keys > num_classes:
            raise ValueError(
                f"classification num_keys ({num_keys}) must lie in [1, {num_classes}]"
            )
        if (
            input_ids is not None
            and readout_token_id is not None
            and int(input_ids[prompt_len - 1]) != readout_token_id
        ):
            raise ValueError(
                "classification prompt must end with the SenseNova readout token"
            )
        return mode, (num_keys,)

    if mode in (LAYOUT_MODE_BBOX, LAYOUT_MODE_TEMPORAL):
        expected_slots = 4 if mode == LAYOUT_MODE_BBOX else 2
        if len(layout) != expected_slots + 1:
            raise ValueError(
                f"localization decision_layout expects {expected_slots + 1} elements"
            )
        positions = tuple(layout[1:])
        if positions[0] < 0 or positions[-1] != prompt_len - 1:
            raise ValueError(
                "localization marker positions must lie in bounds and end at the last token"
            )
        for prev, curr in zip(positions, positions[1:]):
            if curr <= prev:
                raise ValueError(
                    "localization marker positions must be strictly increasing"
                )
        expected_ids = (
            bbox_marker_ids if mode == LAYOUT_MODE_BBOX else temporal_marker_ids
        )
        if input_ids is not None and expected_ids is not None:
            actual_ids = [int(input_ids[pos]) for pos in positions]
            if actual_ids != [int(tok) for tok in expected_ids]:
                raise ValueError(
                    "localization marker token IDs do not match the checkpoint schema"
                )
        return mode, positions

    raise ValueError(f"unsupported SenseNova-Decision layout mode: {mode}")

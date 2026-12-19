# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Checkpoint metadata for Nemotron Decision's bidirectional reads."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from transformers import PretrainedConfig
from transformers.utils import cached_file

from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_flashinfer_available

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.io_struct import GenerateReqInput

PACKED_ATTENTION_LAYOUT = "state_sees_no_questions"
PACKED_DECISION_CUDA_ERROR = "Packed decision reads require CUDA and FlashInfer"


def resolved_architecture(architectures) -> str | None:
    if not architectures:
        return None
    if isinstance(architectures, str):
        return architectures
    from sglang.srt.models.registry import ModelRegistry

    supported = ModelRegistry.get_supported_archs()
    for arch in architectures:
        if arch in supported:
            return arch
    return architectures[0]


def is_nemotron_decision(config: PretrainedConfig) -> bool:
    architectures = config.architectures or []
    if "NemotronForDecision" not in architectures:
        return False
    return resolved_architecture(architectures) == "NemotronForDecision"


def nemotron_decision_state_end_token_id(config: PretrainedConfig) -> int | None:
    token_id = vars(config).get("state_end_token_id")
    if token_id is not None and (type(token_id) is not int or token_id < 0):
        raise ValueError("state_end_token_id must be a nonnegative integer")
    return token_id


def nemotron_decision_attention_layout(config: PretrainedConfig) -> str:
    layout = vars(config).get("decision_attention_layout", "state_sees_own_question")
    if layout not in ("state_sees_own_question", PACKED_ATTENTION_LAYOUT):
        raise ValueError(
            "Nemotron Decision decision_attention_layout must be "
            "'state_sees_own_question' or 'state_sees_no_questions', "
            f"got {layout!r}"
        )
    state_end = nemotron_decision_state_end_token_id(config)
    if layout == PACKED_ATTENTION_LAYOUT and state_end is None:
        raise ValueError("state_sees_no_questions requires state_end_token_id")
    return layout


def nemotron_decision_packing_error(
    config: PretrainedConfig, dtype: torch.dtype, device: str
) -> str | None:
    if nemotron_decision_state_end_token_id(config) is None:
        return "Packed reads require state_end_token_id in the checkpoint"
    if dtype not in (torch.float16, torch.bfloat16):
        return "Packed decision reads require float16 or bfloat16 activations"
    if not supports_packed_decision_device(device):
        return PACKED_DECISION_CUDA_ERROR
    return None


def supports_packed_decision_device(device: str) -> bool:
    return device == "cuda" and get_platform().is_cuda and is_flashinfer_available()


def load_nemotron_decision_config(model_path: str, revision: str | None) -> dict:
    config_path = cached_file(model_path, "decision.json", revision=revision)
    template_path = cached_file(
        model_path, "decision_template.jinja", revision=revision
    )
    config = json.loads(Path(config_path).read_text())
    config["chat_template"] = Path(template_path).read_text()
    if config.get("noul_options", ["false", "true"]) != ["false", "true"]:
        raise ValueError("Nemotron Decision requires noul_options in false, true order")
    for name in ("max_questions", "max_input_tokens"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"decision.json {name} must be a positive integer")
    if (
        type(config["max_candidates_per_read"]) is not int
        or config["max_candidates_per_read"] < 2
    ):
        raise ValueError(
            "decision.json max_candidates_per_read must be an integer >= 2"
        )
    for kind in ("choice", "score", "noul"):
        labels = config["labels"][kind]
        if (
            not isinstance(labels, list)
            or len(labels) < 2
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError(
                f"decision.json requires distinct nonempty labels for {kind}"
            )
        temperature = config.get("temperature", {}).get(kind, 1.0)
        if (
            not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("decision.json temperatures must be finite and positive")
    if len(config["labels"]["noul"]) != 2:
        raise ValueError("Nemotron Decision requires two noul labels")
    return config


def validate_packed_decision_layout(
    layout, input_ids, mask_token_id, max_questions, state_end_token_id
):
    if (
        not isinstance(layout, list)
        or len(layout) < 2
        or len(layout) > max_questions + 1
        or any(type(length) is not int or length < 1 for length in layout)
        or sum(layout) != len(input_ids)
    ):
        raise ValueError(
            "decision_layout needs a positive shared length and valid question lengths covering the prompt"
        )
    if (
        input_ids[layout[0] - 1] != state_end_token_id
        or input_ids.count(state_end_token_id) != 1
    ):
        raise ValueError(
            "packed Decision shared state must end at its only state-end token"
        )
    slots, end = [], layout[0]
    for length in layout[1:]:
        end += length
        slots.append(end - 1)
    if [i for i, token in enumerate(input_ids) if token == mask_token_id] != slots:
        raise ValueError("each packed question must end with its only mask token")
    return slots


def validate_packed_decision_request(
    request: GenerateReqInput,
    input_ids: list[int] | None,
    model_config: ModelConfig,
    *,
    is_single_token_read: bool,
    packing_error: str | None,
) -> None:
    if not is_single_token_read:
        raise ValueError("generation decision_layout requires Nemotron Decision")
    if packing_error is not None:
        raise ValueError(
            f"This server does not support packed decision_layout: {packing_error}"
        )
    if input_ids is None:
        raise ValueError("packed decision_layout requires input token IDs")
    slots = validate_packed_decision_layout(
        request.decision_layout,
        input_ids,
        model_config.hf_config.mask_token_id,
        model_config.nemotron_decision_config["max_questions"],
        model_config.hf_config.state_end_token_id,
    )
    if (
        not request.return_logprob
        or request.logprob_start_len != 0
        or request.token_indices_to_pool != slots
        or not request.token_ids_logprob
        or request.multi_item_delimiter_indices is not None
        or request.session_id is not None
        or request.session_params is not None
    ):
        raise ValueError(
            "packed Decision reads require prefill-only logprobs at every question mask and no session"
        )

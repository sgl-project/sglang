# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0
# ==============================================================================
"""SANA-Video breakable CUDA graph (BCG) prompt handling."""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.pipeline_configs.sana_video import (
    SANA_VIDEO_COMPACT_PROMPT_LENGTH,
    SANA_VIDEO_DEFAULT_PROMPT_LENGTH,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)


def is_sana_video_transformer(current_model: Any, call_kwargs: dict) -> bool:
    encoder_hidden_states = bcg_utils.first_tensor(
        call_kwargs.get("encoder_hidden_states")
    )
    return (
        bcg_utils.transformer_class_name_matches(current_model, "sanavideo")
        and torch.is_tensor(encoder_hidden_states)
        and encoder_hidden_states.dim() >= 2
        and encoder_hidden_states.shape[1]
        in (SANA_VIDEO_COMPACT_PROMPT_LENGTH, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
    )


def keep_sana_video_prompt_shape(
    call_kwargs: dict, _current_model: Any, _buckets: tuple[int, ...]
) -> dict:
    """Preserve SANA's supported 64/300 widths, including explicit width 64."""
    return call_kwargs


def _resize_sana_video_prompt_kwargs(
    call_kwargs: dict, source: int, target: int
) -> dict | None:
    keys = (
        "encoder_hidden_states",
        "encoder_attention_mask",
        "encoder_hidden_states_mask",
    )
    values = {key: call_kwargs.get(key) for key in keys}
    tensors = {}
    for key, value in values.items():
        if torch.is_tensor(value):
            tensor = value
        elif (
            isinstance(value, (list, tuple))
            and len(value) == 1
            and torch.is_tensor(value[0])
        ):
            tensor = value[0]
        else:
            return None
        tensors[key] = tensor

    embeddings = tensors["encoder_hidden_states"]
    if embeddings.ndim != 3 or embeddings.shape[1] != source:
        return None

    for key in keys[1:]:
        tensor = tensors[key]
        if tensor.ndim != 2 or tensor.shape != embeddings.shape[:2]:
            return None

    out = dict(call_kwargs)
    for key, value in values.items():
        if target > source:
            out[key] = bcg_utils.pad_nested_dim(
                value,
                dim=1,
                source=source,
                target=target,
                value=0,
            )
        else:
            resized_tensor = tensors[key][:, :target]
            if torch.is_tensor(value):
                out[key] = resized_tensor
            elif isinstance(value, list):
                out[key] = [resized_tensor]
            else:
                out[key] = (resized_tensor,)
    return out


def pad_sana_video_prompt_to_default_width(call_kwargs: dict) -> dict:
    """Normalize width-64 SANA conditioning for single-entry BCG execution."""
    resized = _resize_sana_video_prompt_kwargs(
        call_kwargs,
        SANA_VIDEO_COMPACT_PROMPT_LENGTH,
        SANA_VIDEO_DEFAULT_PROMPT_LENGTH,
    )
    return call_kwargs if resized is None else resized


def sana_video_warmup_kwargs(call_kwargs: dict, _current_model: Any) -> dict | None:
    """Return capture kwargs for the SANA width not present in this warmup."""
    embeddings = bcg_utils.first_tensor(call_kwargs.get("encoder_hidden_states"))
    if not torch.is_tensor(embeddings) or embeddings.ndim != 3:
        return None
    if envs.SGLANG_DIFFUSION_BCG_MAX_ENTRIES == 1:
        return None
    source = embeddings.shape[1]
    if source == SANA_VIDEO_COMPACT_PROMPT_LENGTH:
        target = SANA_VIDEO_DEFAULT_PROMPT_LENGTH
    elif source == SANA_VIDEO_DEFAULT_PROMPT_LENGTH:
        target = SANA_VIDEO_COMPACT_PROMPT_LENGTH
    else:
        return None

    return _resize_sana_video_prompt_kwargs(call_kwargs, source, target)


bcg_utils.register_prompt_padder(
    is_sana_video_transformer,
    keep_sana_video_prompt_shape,
    warmup_kwargs_provider=sana_video_warmup_kwargs,
)

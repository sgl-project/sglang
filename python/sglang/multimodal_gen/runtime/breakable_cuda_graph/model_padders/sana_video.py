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
    if not bcg_utils.transformer_class_name_matches(current_model, "sanavideo"):
        return False
    embeddings = bcg_utils.first_tensor(call_kwargs.get("encoder_hidden_states"))
    return (
        embeddings is not None
        and embeddings.ndim >= 2
        and embeddings.shape[1]
        in (SANA_VIDEO_COMPACT_PROMPT_LENGTH, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
    )


def _resize_sana_video_prompt_kwargs(
    call_kwargs: dict, source: int, target: int
) -> dict | None:
    keys = (
        "encoder_hidden_states",
        "encoder_attention_mask",
        "encoder_hidden_states_mask",
    )
    tensors = {}
    for key in keys:
        tensor = call_kwargs.get(key)
        if isinstance(tensor, (list, tuple)) and len(tensor) == 1:
            tensor = tensor[0]
        if not torch.is_tensor(tensor):
            return None
        tensors[key] = tensor

    embeddings = tensors["encoder_hidden_states"]
    if embeddings.ndim != 3 or embeddings.shape[1] != source:
        return None

    if any(tensors[key].shape != embeddings.shape[:2] for key in keys[1:]):
        return None

    out = dict(call_kwargs)
    for key, tensor in tensors.items():
        resized = (
            bcg_utils.pad_tensor_dim(tensor, 1, target)
            if target > source
            else tensor[:, :target]
        )
        if isinstance(call_kwargs[key], list):
            out[key] = [resized]
        elif isinstance(call_kwargs[key], tuple):
            out[key] = (resized,)
        else:
            out[key] = resized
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
    if embeddings is None or embeddings.ndim != 3:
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
    bcg_utils.keep_prompt_shape,
    warmup_kwargs_provider=sana_video_warmup_kwargs,
)

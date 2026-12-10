# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0
# ==============================================================================
"""SANA-Video breakable CUDA graph (BCG) prompt handling."""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)

_DEFAULT_PROMPT_LENGTH = 300
_COMPACT_PROMPT_LENGTH = 64


def is_sana_video_transformer(current_model: Any, call_kwargs: dict) -> bool:
    encoder_hidden_states = bcg_utils.first_tensor(
        call_kwargs.get("encoder_hidden_states")
    )
    return (
        bcg_utils.transformer_class_name_matches(current_model, "sanavideo")
        and torch.is_tensor(encoder_hidden_states)
        and encoder_hidden_states.dim() >= 2
        and encoder_hidden_states.shape[1]
        in (_COMPACT_PROMPT_LENGTH, _DEFAULT_PROMPT_LENGTH)
    )


def keep_sana_video_prompt_shape(
    call_kwargs: dict, _current_model: Any, _buckets: tuple[int, ...]
) -> dict:
    """Keep both SANA widths, except use width 300 for one-entry caches.

    Generic buckets add cross-attention work and signatures the text stage does
    not use. The one-entry cache can retain only the shared width-300 graph.
    """
    embeddings = bcg_utils.first_tensor(call_kwargs.get("encoder_hidden_states"))
    if (
        envs.SGLANG_DIFFUSION_BCG_MAX_ENTRIES == 1
        and torch.is_tensor(embeddings)
        and embeddings.ndim == 3
        and embeddings.shape[1] == _COMPACT_PROMPT_LENGTH
    ):
        resized = _resize_sana_video_prompt_kwargs(
            call_kwargs, _COMPACT_PROMPT_LENGTH, _DEFAULT_PROMPT_LENGTH
        )
        return call_kwargs if resized is None else resized
    return call_kwargs


def _resize_nested_prompt_dim(value: Any, source: int, target: int) -> Any:
    if torch.is_tensor(value):
        if value.ndim > 1 and value.shape[1] == source:
            if target > source:
                return bcg_utils.pad_tensor_dim(value, 1, target, value=0)
            return value[:, :target]
        return value
    if isinstance(value, list):
        return [_resize_nested_prompt_dim(item, source, target) for item in value]
    if isinstance(value, tuple):
        return tuple(_resize_nested_prompt_dim(item, source, target) for item in value)
    return value


def _resize_sana_video_prompt_kwargs(
    call_kwargs: dict, source: int, target: int
) -> dict | None:
    embeddings = bcg_utils.first_tensor(call_kwargs.get("encoder_hidden_states"))
    if (
        not torch.is_tensor(embeddings)
        or embeddings.ndim != 3
        or embeddings.shape[1] != source
    ):
        return None

    out = dict(call_kwargs)
    for key, ndim in (
        ("encoder_hidden_states", 3),
        ("encoder_attention_mask", 2),
        ("encoder_hidden_states_mask", 2),
    ):
        value = call_kwargs.get(key)
        tensor = bcg_utils.first_tensor(value)
        if (
            not torch.is_tensor(tensor)
            or tensor.ndim != ndim
            or tensor.shape[:2] != embeddings.shape[:2]
        ):
            return None
        out[key] = _resize_nested_prompt_dim(value, source, target)
    return out


def sana_video_warmup_kwargs(call_kwargs: dict, _current_model: Any) -> dict | None:
    """Return capture kwargs for the SANA width not present in this warmup."""
    embeddings = bcg_utils.first_tensor(call_kwargs.get("encoder_hidden_states"))
    if not torch.is_tensor(embeddings) or embeddings.ndim != 3:
        return None
    if envs.SGLANG_DIFFUSION_BCG_MAX_ENTRIES == 1:
        return None
    source = embeddings.shape[1]
    if source == _COMPACT_PROMPT_LENGTH:
        target = _DEFAULT_PROMPT_LENGTH
    elif source == _DEFAULT_PROMPT_LENGTH:
        target = _COMPACT_PROMPT_LENGTH
    else:
        return None

    return _resize_sana_video_prompt_kwargs(call_kwargs, source, target)


bcg_utils.register_prompt_padder(
    is_sana_video_transformer,
    keep_sana_video_prompt_shape,
    warmup_kwargs_provider=sana_video_warmup_kwargs,
)

# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Image breakable CUDA graph (BCG) prompt padding."""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen.configs.models.dits.llada_image import SEQUENCE_MULTIPLE
from sglang.multimodal_gen.runtime.breakable_cuda_graph import (
    prompt_padding as bcg_utils,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import in_warmup_forward


def is_llada_image_transformer(current_model: Any, call_kwargs: dict) -> bool:
    return (
        bcg_utils.transformer_class_name_matches(current_model, "lladaimage")
        and "encoder_hidden_states" in call_kwargs
        and call_kwargs.get("source_latents") is None
    )


def _align_to_sequence_multiple(length: int) -> int:
    return ((length + SEQUENCE_MULTIPLE - 1) // SEQUENCE_MULTIPLE) * SEQUENCE_MULTIPLE


def _pad_caption_list(
    caps: list[torch.Tensor], target: int
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    padded_caps: list[torch.Tensor] = []
    padded_masks: list[torch.Tensor] = []
    for cap in caps:
        seq = int(cap.shape[0])
        if seq < target:
            padded = bcg_utils.pad_tensor_dim(cap, 0, target, value=0.0)
        else:
            padded = cap
        mask = torch.zeros(target, dtype=torch.bool, device=cap.device)
        mask[: min(seq, target)] = True
        padded_caps.append(padded)
        padded_masks.append(mask)
    return padded_caps, padded_masks


def _build_padded_kwargs(call_kwargs: dict, target: int) -> dict:
    ehs = call_kwargs.get("encoder_hidden_states")
    if (
        not isinstance(ehs, list)
        or not ehs
        or not all(torch.is_tensor(item) and item.ndim == 2 for item in ehs)
    ):
        return call_kwargs

    padded_caps, padded_masks = _pad_caption_list(ehs, target)
    out = dict(call_kwargs)
    out["encoder_hidden_states"] = padded_caps
    out["encoder_hidden_states_mask"] = padded_masks
    if "encoder_attention_mask" in out:
        out["encoder_attention_mask"] = padded_masks
    out["_llada_bcg_padded_cap"] = True
    return out


def pad_llada_image_prompt_kwargs(
    call_kwargs: dict, current_model: Any, buckets: tuple[int, ...]
) -> dict:
    del current_model
    ehs = call_kwargs.get("encoder_hidden_states")
    if (
        not isinstance(ehs, list)
        or not ehs
        or not all(torch.is_tensor(item) and item.ndim == 2 for item in ehs)
    ):
        return call_kwargs

    max_seq = max(int(item.shape[0]) for item in ehs)
    native_bucket = _align_to_sequence_multiple(max_seq)

    # LLaDA-Image attends its padded caption slots unmasked (after internally
    # padding to SEQUENCE_MULTIPLE=32 with learned cap_pad_token). During
    # serving, always bucket to the exact native 32-aligned length so every
    # prompt in (bucket-32, bucket] shares one CUDA graph bit-for-bit identically
    # to eager without adding extra fake tokens. During warmup, honor explicit
    # force_buckets >= native_bucket so longer prompts also hit captured graphs.
    if in_warmup_forward() and len(buckets) == 1 and buckets[0] >= native_bucket:
        target = _align_to_sequence_multiple(int(buckets[0]))
    else:
        target = native_bucket

    return _build_padded_kwargs(call_kwargs, target)


def llada_image_warmup_kwargs_provider(
    call_kwargs: dict, current_model: Any
) -> dict | None:
    """Also pre-capture native_bucket + 32 so prompts with 33..64 text tokens hit BCG."""
    del current_model
    ehs = call_kwargs.get("encoder_hidden_states")
    if (
        not isinstance(ehs, list)
        or not ehs
        or not all(torch.is_tensor(item) and item.ndim == 2 for item in ehs)
    ):
        return None
    max_seq = max(int(item.shape[0]) for item in ehs)
    target = _align_to_sequence_multiple(max_seq) + SEQUENCE_MULTIPLE
    return _build_padded_kwargs(call_kwargs, target)


bcg_utils.register_prompt_padder(
    is_llada_image_transformer,
    pad_llada_image_prompt_kwargs,
    warmup_kwargs_provider=llada_image_warmup_kwargs_provider,
)

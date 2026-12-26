# SPDX-License-Identifier: Apache-2.0
"""Greedy FineART-VLA subtask decoding on the resident Pi0.5 backbone."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.vlas.pi05_core import (
    make_att_2d_masks,
    trim_trailing_padding_tokens,
)
from sglang.multimodal_gen.runtime.vla.prefix_cache import PrefixContext


@dataclass
class SubtaskPrediction:
    token_ids: list[int]
    # Only for joint-sequence recipes where the action expert conditions on
    # this exact prompt followed by the generated causal span (including EOS).
    joint_prefix: PrefixContext


def _next_token(logits: torch.Tensor, fast_skip_tokens: int) -> int:
    # Match LeRobot select_message: reserve 1024 FAST codes below the skip.
    first = logits.shape[-1] - fast_skip_tokens - 1024
    if 0 < first < 256000:
        logits[..., first:256000] = -torch.inf
    return int(logits.argmax(-1).item())


@torch.inference_mode()
def decode_subtask(
    core,
    lm_head: nn.Module,
    images: list[torch.Tensor],
    image_masks: list[torch.Tensor],
    tokens: torch.Tensor,
    token_masks: torch.Tensor,
    *,
    eos_token_id: int,
    max_new_tokens: int = 128,
    fast_skip_tokens: int = 128,
) -> SubtaskPrediction:
    """Decode a single observation, committing the last token to the action KV."""
    if tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.shape != token_masks.shape:
        raise ValueError("FineART requires a single token sequence and matching mask")
    if not 1 <= max_new_tokens <= 128 or fast_skip_tokens < 0:
        raise ValueError("Invalid FineART generation limits")
    if not token_masks.any():
        raise ValueError("FineART requires a nonempty prompt")
    tokens, token_masks = trim_trailing_padding_tokens(tokens, token_masks)
    embeddings, pad, marks, camera_counts = core.embed_prefix(
        images, image_masks, tokens, token_masks
    )
    positions = (pad.long().cumsum(1) - 1).clamp_min_(0)
    full = bool(pad.all())
    mask = (
        None
        if full
        else core.prepare_attention_masks_4d(
            make_att_2d_masks(pad, marks), full_attention=False
        )
    )
    backbone = core.paligemma_with_expert
    generated = []
    with set_forward_context(current_timestep=0, attn_metadata=None):
        (hidden, _), cache = backbone(
            attention_mask=mask,
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        for i in range(max_new_tokens):
            logits = lm_head(hidden[:, -1].to(lm_head.weight.dtype))
            token = _next_token(logits, fast_skip_tokens)
            generated.append(token)
            last = token == eos_token_id or i + 1 == max_new_tokens
            ids = tokens.new_full((1, 1), token)
            step = backbone.embed_language_tokens(ids)
            step = step * math.sqrt(step.shape[-1])
            pad = torch.cat((pad, pad.new_ones((1, 1))), dim=1)
            positions = positions[:, -1:] + 1
            mask = (
                None
                if full
                else core.prepare_attention_masks_4d(
                    pad[:, None, :], full_attention=False
                )
            )
            (hidden, _), cache = backbone(
                attention_mask=mask,
                position_ids=positions,
                past_key_values=cache,
                inputs_embeds=[step, None],
                use_cache=True,
                prefix_kv_cache_only=last,
            )
            if last:
                break
    return SubtaskPrediction(
        generated,
        PrefixContext(
            past_key_values=cache,
            prefix_pad_masks=pad,
            prefix_len=pad.shape[1],
            layout={"full_attention": full, "camera_token_counts": camera_counts},
        ),
    )

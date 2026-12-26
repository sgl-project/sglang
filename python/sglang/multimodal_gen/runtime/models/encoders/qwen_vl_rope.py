# SPDX-License-Identifier: Apache-2.0
"""Shared SRT rotary embedding adapter for Qwen-VL text encoders."""

import logging
from typing import Any

import torch

from sglang.kernels.ops.diffusion import (
    BitExactFusionGate,
    can_use_fused_qwen_vl_mrope,
    fused_qwen_vl_mrope,
)
from sglang.srt.hf_transformers.common import get_rope_config
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding

logger = logging.getLogger(__name__)

_MROPE_GATE = BitExactFusionGate("Qwen-VL encoder M-RoPE", per_signature=True)


def build_qwen_vl_text_rope(
    config: Any, *, mrope_interleaved: bool = False
) -> RotaryEmbedding:
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    rope_theta, rope_scaling = get_rope_config(config)
    rope_scaling = dict(rope_scaling or {})
    rope_scaling["mrope_interleaved"] = mrope_interleaved
    return get_rope(
        head_size=head_dim,
        rotary_dim=head_dim,
        max_position=config.max_position_embeddings,
        base=rope_theta,
        is_neox_style=True,
        rope_scaling=rope_scaling,
    )


def _outputs_bit_equal(
    left: tuple[torch.Tensor, torch.Tensor],
    right: tuple[torch.Tensor, torch.Tensor],
) -> bool:
    return all(
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.view(torch.int16), b.view(torch.int16))
        for a, b in zip(left, right, strict=True)
    )


def _apply_qwen_vl_text_rope_native(
    rotary_emb: RotaryEmbedding,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_query_heads, sequence_length, head_dim = query.shape
    num_key_value_heads = key.shape[1]
    query = query.transpose(1, 2).reshape(-1, num_query_heads * head_dim)
    key = key.transpose(1, 2).reshape(-1, num_key_value_heads * head_dim)
    # Preserve HF's bf16 arithmetic order; fused MRoPE changes generated images.
    query, key = rotary_emb.forward_native(positions, query, key)
    query = query.view(batch_size, sequence_length, num_query_heads, head_dim)
    key = key.view(batch_size, sequence_length, num_key_value_heads, head_dim)
    return query.transpose(1, 2), key.transpose(1, 2)


def apply_qwen_vl_text_rope(
    rotary_emb: RotaryEmbedding,
    position_ids: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply three-axis MRoPE to batched attention tensors."""
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError(
            "Qwen-VL query and key must have shape [batch, heads, sequence, head_dim]"
        )
    if position_ids.ndim != 3 or position_ids.shape[0] != 3:
        raise ValueError(
            "Qwen-VL text position_ids must have shape [3, batch, sequence]"
        )
    batch_size, num_query_heads, sequence_length, head_dim = query.shape
    key_batch_size, num_key_value_heads, key_sequence_length, key_head_dim = key.shape
    if (key_batch_size, key_sequence_length, key_head_dim) != (
        batch_size,
        sequence_length,
        head_dim,
    ):
        raise ValueError("Qwen-VL query and key shapes are incompatible")
    if tuple(position_ids.shape[1:]) != (batch_size, sequence_length):
        raise ValueError("Qwen-VL position_ids do not match the attention input")

    positions = position_ids.reshape(3, -1)
    if not can_use_fused_qwen_vl_mrope(rotary_emb, positions, query, key):
        return _apply_qwen_vl_text_rope_native(rotary_emb, positions, query, key)

    rotary_dim = rotary_emb.rotary_dim

    def fused() -> tuple[torch.Tensor, torch.Tensor]:
        out_query, out_key = fused_qwen_vl_mrope(
            query,
            key,
            rotary_emb.cos_sin_cache,
            positions,
            rotary_emb.axis_map,
            rotary_dim,
        )
        return (
            out_query.view(
                batch_size, sequence_length, num_query_heads, head_dim
            ).transpose(1, 2),
            out_key.view(
                batch_size, sequence_length, num_key_value_heads, head_dim
            ).transpose(1, 2),
        )

    sig = (
        batch_size,
        sequence_length,
        num_query_heads,
        num_key_value_heads,
        head_dim,
        rotary_dim,
        query.stride(),
        key.stride(),
        query.dtype,
        query.device,
    )
    return _MROPE_GATE.run(
        fused,
        lambda: _apply_qwen_vl_text_rope_native(rotary_emb, positions, query, key),
        sig=sig,
        equal=_outputs_bit_equal,
        logger=logger,
    )

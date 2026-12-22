"""Chunked math SDPA for large single-head VAE attention on ROCm.

Diffusers' ``AttnProcessor2_0`` calls ``F.scaled_dot_product_attention``. On
ROCm, the flash/mem-efficient backends only cover head_dim <= 256, so a VAE
attention with head_dim=512 (e.g. Flux mid-block attention at 128x128 latent
resolution, 16384 tokens) falls back to the math backend, which materializes
the full S x S score matrix. Chunking the query dimension keeps the same math
while keeping each score tile cache-sized; the BF16 output is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import AttnProcessor2_0
from diffusers.utils import deprecate

CHUNK_SIZE = 1024
MIN_SEQ_LEN = 4096
# ROCm flash/mem-efficient SDPA covers head_dim <= 256; above that PyTorch
# falls back to math SDPA and materializes the full S x S score matrix.
MAX_FLASH_HEAD_DIM = 256


def _should_chunk_sdpa(q, attn_mask, dropout_p, is_causal) -> bool:
    return (
        attn_mask is None
        and dropout_p == 0.0
        and not is_causal
        and q.dim() == 4
        and q.shape[-2] >= MIN_SEQ_LEN
        and q.shape[-1] > MAX_FLASH_HEAD_DIM
        and q.dtype in (torch.bfloat16, torch.float16)
    )


def chunked_attention(q, k, v, scale=None, chunk_size=CHUNK_SIZE):
    seq_len = q.shape[-2]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    outs = []
    for start in range(0, seq_len, chunk_size):
        qi = q[:, :, start : start + chunk_size]
        scores = torch.matmul(qi, k.transpose(-2, -1)) * scale
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        outs.append(torch.matmul(probs, v))
    return torch.cat(outs, dim=-2)


class ChunkedAttnProcessor2_0(AttnProcessor2_0):
    """``AttnProcessor2_0`` with a chunked path for large math-fallback shapes."""

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        temb=None,
        *args,
        **kwargs,
    ):
        if len(args) > 0 or kwargs.get("scale", None) is not None:
            deprecate(
                "scale",
                "1.0.0",
                "The `scale` argument is deprecated and will be ignored. "
                "Please remove it, as passing it will raise an error in the "
                "future. `scale` should directly be passed while calling the "
                "underlying pipeline component i.e., via cross_attention_kwargs.",
            )

        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(
                batch_size, channel, height * width
            ).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(
                1, 2
            )

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(
                encoder_hidden_states
            )

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if _should_chunk_sdpa(query, attention_mask, 0.0, False):
            hidden_states = chunked_attention(query, key, value)
        else:
            hidden_states = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )

        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        )
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def install_chunked_attention(module: torch.nn.Module) -> int:
    """Replace standard diffusers attention processors with the chunked variant."""
    count = 0
    for child in module.modules():
        if getattr(child, "_sgl_chunked_attn", False):
            continue
        processor = getattr(child, "processor", None)
        if type(processor) is not AttnProcessor2_0:
            continue
        if not all(
            getattr(child, name, None) is not None for name in ("to_q", "to_k", "to_v")
        ):
            continue
        if hasattr(child, "set_processor"):
            child.set_processor(ChunkedAttnProcessor2_0())
        else:
            child.processor = ChunkedAttnProcessor2_0()
        child._sgl_chunked_attn = True
        count += 1
    return count

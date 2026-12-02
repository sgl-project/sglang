# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.kernels.ops.diffusion.norm.gated_residual_layernorm_modulate_triton import (
    can_use_gated_residual_layernorm_modulate,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_jit import (
    apply_convrot_int8_shared_input,
    convrot_int8_shares_input,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    request_allows_lossless,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_is_rocm = current_platform.is_rocm()


def rocm_lossless() -> bool:
    # The ROCm Triton fast paths are not bit-exact (LayerNorm reduction order), so they need the lossless tier.
    return _is_rocm and not torch.compiler.is_compiling() and request_allows_lossless()


def rocm_gated_residual_operands_ok(
    residual: torch.Tensor, update: torch.Tensor, *per_batch: torch.Tensor
) -> bool:
    return (
        update.shape == residual.shape
        and update.dtype == residual.dtype
        and update.is_contiguous()
        and can_use_gated_residual_layernorm_modulate(residual, *per_batch)
    )


def modulate(
    x: torch.Tensor,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Modulate by shift and scale."""
    if scale is None and shift is None:
        return x
    if shift is None:
        return x * (1 + scale.unsqueeze(1))  # type: ignore[union-attr]
    if scale is None:
        return x + shift.unsqueeze(1)  # type: ignore[union-attr]
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def layernorm_modulate_bitexact(
    gate: BitExactFusionGate,
    norm: nn.Module,
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    reference: Callable[[], torch.Tensor],
    *,
    sig: Any = None,
) -> torch.Tensor:
    """Single-kernel ``LN(x) * (1 + scale) + shift`` for an affine-free LayerNorm.

    ``scale`` / ``shift`` are the ``(B, D)`` modulation rows and ``reference``
    is the model's eager chain. The kernel replicates the BF16 aten LayerNorm
    reduction, so ``gate`` verifies it against ``reference`` per its mode.
    """
    if not (
        x.is_cuda
        and diffusion_ops.is_plain_layer_norm(norm, x.shape[-1])
        and diffusion_ops.can_use_fused_layernorm_modulate(x.dtype, x.shape[-1])
    ):
        return reference()
    # The raw launch skips the custom-op dispatch, which compile tracing needs.
    kernel = (
        diffusion_ops.fused_layernorm_modulate
        if torch.compiler.is_compiling()
        else diffusion_ops.fused_layernorm_modulate_raw
    )
    return gate.run(
        lambda: kernel(x, scale, shift, norm.eps), reference, sig=sig, logger=logger
    )


def _project_shared_input(
    x: torch.Tensor, layers: Sequence[torch.nn.Module]
) -> list[torch.Tensor]:
    if convrot_int8_shares_input(layers):
        return apply_convrot_int8_shared_input(x=x, layers=layers)
    return [layer(x)[0] for layer in layers]


def get_qkv_projections(
    attn: Any,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor | None = None,
    *,
    make_contiguous: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Shared fused/unfused QKV (+ optional added-KV) projection helper.

    Used by FLUX / FLUX.2 / Qwen-Image attention blocks that expose the same
    ``to_qkv`` / ``to_added_qkv`` packing flags. ``use_fused_qkv`` is always
    set by those blocks' constructors, and ``use_fused_added_qkv`` whenever
    ``added_kv_proj_dim`` is not ``None`` — direct attribute access so a
    renamed flag fails loudly instead of silently unfusing.

    ``make_contiguous=False`` preserves zero-copy views for a caller that can
    consume packed projection output strides directly.
    """
    if attn.use_fused_qkv:
        qkv, _ = attn.to_qkv(hidden_states)
        query, key, value = qkv.chunk(3, dim=-1)
        if make_contiguous:
            query, key, value = [t.contiguous() for t in (query, key, value)]
    else:
        query, key, value = _project_shared_input(
            x=hidden_states, layers=(attn.to_q, attn.to_k, attn.to_v)
        )

    encoder_query = encoder_key = encoder_value = None
    if encoder_hidden_states is not None and attn.added_kv_proj_dim is not None:
        if attn.use_fused_added_qkv:
            added_qkv, _ = attn.to_added_qkv(encoder_hidden_states)
            encoder_query, encoder_key, encoder_value = added_qkv.chunk(3, dim=-1)
            if make_contiguous:
                encoder_query, encoder_key, encoder_value = [
                    t.contiguous() for t in (encoder_query, encoder_key, encoder_value)
                ]
        else:
            encoder_query, encoder_key, encoder_value = _project_shared_input(
                x=encoder_hidden_states,
                layers=(attn.add_q_proj, attn.add_k_proj, attn.add_v_proj),
            )

    return query, key, value, encoder_query, encoder_key, encoder_value

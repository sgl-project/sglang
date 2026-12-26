# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn

from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.kernels.ops.diffusion.layout.head_group_copy_triton import (
    contiguous_strided_rows,
)
from sglang.multimodal_gen.runtime.distributed import get_world_size
from sglang.multimodal_gen.runtime.layers.quantization.convrot.jit import (
    apply_convrot_int8_shared_input,
    convrot_int8_shares_input,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def dense_cudnn_capture_mode(capability, quant_config, *, supported_sms):
    """Opt in to USP's per-call cuDNN checks only for resident single-GPU DiTs."""
    if (
        quant_config is not None
        or capability is None
        or (capability.major, capability.minor) not in supported_sms
        or get_world_size() != 1
    ):
        return False
    try:
        args = get_global_server_args()
    except ValueError:
        return False
    if (
        args.enable_breakable_cuda_graph
        and args.lora_path is None
        and not args.dit_cpu_offload
        and not args.dit_layerwise_offload
    ):
        return "cudnn"
    return False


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
            query, key, value = [
                contiguous_strided_rows(t) for t in (query, key, value)
            ]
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
                    contiguous_strided_rows(t)
                    for t in (encoder_query, encoder_key, encoder_value)
                ]
        else:
            encoder_query, encoder_key, encoder_value = _project_shared_input(
                x=encoder_hidden_states,
                layers=(attn.add_q_proj, attn.add_k_proj, attn.add_v_proj),
            )

    return query, key, value, encoder_query, encoder_key, encoder_value

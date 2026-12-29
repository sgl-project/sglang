# SPDX-License-Identifier: Apache-2.0
"""Qwen-VL vision attention for multimodal generation, built on SRT VisionAttention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

from sglang.multimodal_gen.configs.attention_roles import AttentionRole
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    get_attn_backend,
    get_component_attn_backend_context,
    get_component_forced_attn_backend,
    get_component_forced_attn_backend_for_role,
    get_global_forced_attn_backend,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.distributed.utils import divide
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionBackend,
    VisionAttentionMetadata,
)
from sglang.srt.runtime_context import get_parallel

logger = init_logger(__name__)


@dataclass
class PackedSequenceMetadata(VisionAttentionMetadata):
    """The `forward_metadata` the backends below read, and SRT's vision kernels
    too; bounds go to the host once."""

    cu_seqlens_host: tuple[int, ...] = ()

    @classmethod
    def from_bounds(
        cls, bounds: list[int], device: torch.device
    ) -> PackedSequenceMetadata:
        cu_seqlens = torch.tensor(bounds, dtype=torch.int32).to(
            device, non_blocking=True
        )
        return cls._from_bounds(cu_seqlens, tuple(bounds))

    @classmethod
    def for_layout(
        cls,
        cu_seqlens: torch.Tensor,
        *,
        max_seqlen: int,
        host_ends: Optional[list[int]],
    ) -> PackedSequenceMetadata:
        bounds = tuple(cu_seqlens.tolist()) if host_ends is None else (0, *host_ends)
        return cls._from_bounds(cu_seqlens, bounds)

    @classmethod
    def _from_bounds(
        cls, cu_seqlens: torch.Tensor, bounds: tuple[int, ...]
    ) -> PackedSequenceMetadata:
        return cls(
            cu_seqlens=cu_seqlens,
            seq_lens=cu_seqlens[1:] - cu_seqlens[:-1],
            max_seqlen=max(
                stop - start for start, stop in zip(bounds[:-1], bounds[1:])
            ),
            actual_seq_lengths_cpu=list(bounds[1:]),
            cu_seqlens_host=bounds,
        )


def _measures_vision_backends() -> bool:
    """`--enable-attention-backend-autotune` times the vision tower's kernels as
    well, unless a backend was named."""
    context = get_component_attn_backend_context()
    if context is not None and context.require_backend_selection:
        return False
    if get_global_forced_attn_backend() is not None:
        return False
    try:
        server_args = get_global_server_args()
    except ValueError:  # no ServerArgs (unit tests, tooling)
        return False
    return (
        server_args.enable_attention_backend_autotune
        and not server_args.is_arg_explicitly_set("attention_backend")
    )


class _PackedVarlenAttention(VisionAttentionBackend):
    """Runs the diffusion attention selector's packed varlen kernel for SRT
    VisionAttention, so the tower keeps the kernel diffusion picks per platform."""

    # forward_varlen takes q/k/v views whose only requirement is a unit last-dim stride
    accepts_strided_qkv = True

    def __init__(self, impl: Any) -> None:
        super().__init__()
        self.impl = impl

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_metadata: Optional[PackedSequenceMetadata] = None,
    ) -> torch.Tensor:
        return self.impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=forward_metadata.cu_seqlens,
            cu_seqlens_host=forward_metadata.cu_seqlens_host,
            max_seqlen=forward_metadata.max_seqlen,
        )


class _StridedSdpaAttention(VisionAttentionBackend):
    """Torch SDPA per segment, for a selected kernel without a packed varlen path."""

    # SDPA reads q/k/v through strides
    accepts_strided_qkv = True

    def __init__(self, softmax_scale: float) -> None:
        super().__init__()
        self.softmax_scale = softmax_scale

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_metadata: Optional[PackedSequenceMetadata] = None,
    ) -> torch.Tensor:
        bounds = forward_metadata.cu_seqlens_host
        output = torch.empty_like(q)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            segment = F.scaled_dot_product_attention(
                q[start:stop].transpose(0, 1).unsqueeze(0),
                k[start:stop].transpose(0, 1).unsqueeze(0),
                v[start:stop].transpose(0, 1).unsqueeze(0),
                dropout_p=0.0,
                is_causal=False,
                scale=self.softmax_scale,
            )
            output[start:stop] = segment.squeeze(0).transpose(0, 1)
        return output


def _attn_backend_requested() -> bool:
    """True when the user or a test forced a diffusion attention backend here."""
    return (
        get_global_forced_attn_backend() is not None
        or get_component_forced_attn_backend_for_role(AttentionRole.SELF) is not None
        or get_component_forced_attn_backend() is not None
        or get_global_server_args().attention_backend is not None
    )


def _vision_qkv_backend(
    *,
    allow_fa3: bool,
    head_dim: int,
    local_heads: int,
    softmax_scale: float,
    prefix: str,
    model_name: str,
) -> str | VisionAttentionBackend:
    dtype = torch.get_default_dtype()
    if (
        allow_fa3
        and dtype in (torch.float16, torch.bfloat16)
        and current_platform.is_hopper()
        and not _attn_backend_requested()
    ):
        # H200: FA3 is 1.2-1.9x faster on whole images of 2352-23808 tokens (6 us slower
        # at 784); FA2 varlen is 1.5-1.8x faster on Qwen2.5-VL windows, which stay below.
        return "fa3"
    backend = get_attn_backend(head_dim, dtype)
    if backend.supports_packed_varlen():
        return _PackedVarlenAttention(
            backend.get_impl_cls()(
                num_heads=local_heads,
                head_size=head_dim,
                num_kv_heads=local_heads,
                softmax_scale=softmax_scale,
                causal=False,
                prefix=prefix,
            )
        )
    logger.warning_once(
        f"{model_name} vision attention uses torch SDPA because "
        f"{backend.get_enum().name.lower()} does not support packed sequences"
    )
    return _StridedSdpaAttention(softmax_scale)


def qwen_vl_vision_attention(
    config: Any,
    *,
    prefix: str,
    model_name: str,
    allow_fa3: bool = False,
    allow_autotune: bool = True,
    quant_config: Any = None,
    replicated: bool = False,
) -> VisionAttention:
    head_dim = config.hidden_size // config.num_heads
    softmax_scale = head_dim**-0.5
    local_heads = divide(
        config.num_heads, 1 if replicated else get_parallel().attn_tp_size
    )
    return VisionAttention(
        embed_dim=config.hidden_size,
        num_heads=config.num_heads,
        head_dim=head_dim,
        projection_size=config.hidden_size,
        use_qkv_parallel=True,
        qkv_backend=_vision_qkv_backend(
            allow_fa3=allow_fa3,
            head_dim=head_dim,
            local_heads=local_heads,
            softmax_scale=softmax_scale,
            prefix=prefix,
            model_name=model_name,
        ),
        quant_config=quant_config,
        softmax_scale=softmax_scale,
        flatten_batch=True,
        prefix=prefix,
        use_data_parallel=replicated,
        eager_rotary=True,
        # transformers' eager rotary arithmetic, fused and gate-verified
        bit_exact_rotary=True,
        packed_input=True,
        measure_backends=allow_autotune and _measures_vision_backends(),
    )

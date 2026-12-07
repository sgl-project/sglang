# SPDX-License-Identifier: Apache-2.0
"""Qwen-VL vision attention for multimodal generation, built on SRT VisionAttention."""

from __future__ import annotations

from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.attention.selector import get_attn_backend
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.distributed.utils import divide
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionBackend,
    VisionAttentionMetadata,
    VisionSdpaAttention,
    prepare_vision_attention_metadata,
)
from sglang.srt.runtime_context import get_parallel

logger = init_logger(__name__)


def packed_attention_metadata(
    bounds: list[int], device: torch.device
) -> VisionAttentionMetadata:
    """Metadata shared by every layer, from the host segment bounds (cu_seqlens)."""
    return prepare_vision_attention_metadata(
        torch.tensor(bounds, dtype=torch.int32),
        device=device,
        max_seqlen=max(stop - start for start, stop in zip(bounds[:-1], bounds[1:])),
        actual_seq_lengths_cpu=bounds[1:],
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
        *,
        forward_metadata: VisionAttentionMetadata,
        **kwargs: Any,
    ) -> torch.Tensor:
        return self.impl.forward_varlen(
            q,
            k,
            v,
            cu_seqlens=forward_metadata.cu_seqlens,
            cu_seqlens_host=(0, *forward_metadata.actual_seq_lengths_cpu),
            max_seqlen=forward_metadata.max_seqlen,
        )


class _StridedSdpaAttention(VisionAttentionBackend):
    """SRT's SDPA backend, for a selected kernel without a packed varlen path."""

    # diffusion turns cuDNN SDPA off at import; the remaining SDPA kernels read q/k/v
    # through strides, so the dense copies VisionAttention makes for "sdpa" are not needed
    accepts_strided_qkv = True

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()
        self.impl = VisionSdpaAttention(**kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return self.impl(*args, **kwargs)


def qwen_vl_vision_attention(
    config: Any,
    *,
    prefix: str,
    model_name: str,
    quant_config: Any = None,
    replicated: bool = False,
) -> VisionAttention:
    head_dim = config.hidden_size // config.num_heads
    softmax_scale = head_dim**-0.5
    local_heads = divide(
        config.num_heads, 1 if replicated else get_parallel().attn_tp_size
    )
    backend = get_attn_backend(head_dim, torch.get_default_dtype())
    if backend.supports_packed_varlen():
        qkv_backend = _PackedVarlenAttention(
            backend.get_impl_cls()(
                num_heads=local_heads,
                head_size=head_dim,
                num_kv_heads=local_heads,
                softmax_scale=softmax_scale,
                causal=False,
                prefix=prefix,
            )
        )
    else:
        logger.warning_once(
            f"{model_name} vision attention uses torch SDPA because "
            f"{backend.get_enum().name.lower()} does not support packed sequences"
        )
        qkv_backend = _StridedSdpaAttention(
            head_dim=head_dim,
            num_heads=local_heads,
            num_kv_heads=local_heads,
            flatten_batch=True,
            softmax_scale=softmax_scale,
        )
    return VisionAttention(
        embed_dim=config.hidden_size,
        num_heads=config.num_heads,
        head_dim=head_dim,
        projection_size=config.hidden_size,
        use_qkv_parallel=True,
        qkv_backend=qkv_backend,
        quant_config=quant_config,
        softmax_scale=softmax_scale,
        flatten_batch=True,
        prefix=prefix,
        use_data_parallel=replicated,
        eager_rotary=True,
    )

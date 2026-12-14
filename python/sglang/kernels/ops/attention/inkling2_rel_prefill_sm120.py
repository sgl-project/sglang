# Copyright (c) 2026, SGLang Team.
"""Paged Inkling-2 global prefill with a finite relative-bias window."""

import torch
from sgl_kernel import merge_state_v2

from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
    flash_attn_with_kvcache,
)


def split_rel_prefill(
    q,
    k_cache,
    v_cache,
    rel_bias,
    *,
    page_table,
    cache_seqlens,
    cu_seqlens_q,
    max_seqlen_q,
    softmax_scale,
):
    """Return FP32 output and token-major LSE for the subsequent gate/sink."""
    extent = rel_bias.shape[-1]
    shared = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        causal=True,
        softmax_scale=softmax_scale,
        return_softmax_lse=True,
        pack_gqa=False,
        num_splits=1,
    )
    near, near_lse, *_ = flash_attn_with_kvcache(
        **shared,
        cache_seqlens=cache_seqlens,
        window_size=(extent - 1, 0),
        rel_bias=rel_bias,
        out=torch.empty_like(q, dtype=torch.float32),
    )
    # Bottom-right causal alignment moves the last visible key for query i
    # from L - T + i to L - T + i - extent. No KV pages need to move.
    far, far_lse, *_ = flash_attn_with_kvcache(
        **shared,
        cache_seqlens=(cache_seqlens - extent).clamp_min_(0),
        out=torch.empty_like(q, dtype=torch.float32),
    )
    return merge_state_v2(near, near_lse.T.contiguous(), far, far_lse.T.contiguous())

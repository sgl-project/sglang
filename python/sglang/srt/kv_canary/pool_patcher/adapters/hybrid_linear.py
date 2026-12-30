from __future__ import annotations

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup
from sglang.srt.kv_canary.pool_patcher.adapters.mha import make_mha_canary_group
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool


def attach_hybrid_linear(
    *,
    pool: HybridLinearKVPool,
    device: torch.device,
    read_bytes: int,
    kv_token_id_vs_position_offset: int,
) -> tuple[CanaryBufferGroup, ...]:
    """Attach canaries to token slots in the full-attention pool.

    Linear-attention state is allocated per request and uses a separate pool.
    """
    sub_pool = pool.full_kv_pool
    if pool.use_mla or not isinstance(sub_pool, MHATokenToKVPool):
        raise ValueError(
            "kv-canary: HybridLinearKVPool requires an MHA full-attention pool, "
            f"got {type(sub_pool).__name__}"
        )
    if not len(sub_pool.k_buffer) or not len(sub_pool.v_buffer):
        raise ValueError(
            "kv-canary: HybridLinearKVPool has no full-attention layers on this rank"
        )

    k_buffer = sub_pool.k_buffer[0]
    v_buffer = sub_pool.v_buffer[0]
    # Some platform pools inherit the NHD label but store paged tensors.
    if (
        sub_pool.kv_cache_layout != "nhd"
        or k_buffer.ndim != 3
        or v_buffer.ndim != 3
        or k_buffer.shape[0] != v_buffer.shape[0]
    ):
        raise ValueError(
            "kv-canary: HybridLinearKVPool requires NHD full-attention buffers "
            f"with matching token capacity, got layout={sub_pool.kv_cache_layout!r}, "
            f"K shape={tuple(k_buffer.shape)}, V shape={tuple(v_buffer.shape)}"
        )

    return (
        make_mha_canary_group(
            k_buffer=k_buffer,
            v_buffer=v_buffer,
            device=device,
            read_bytes=read_bytes,
            kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
        ),
    )

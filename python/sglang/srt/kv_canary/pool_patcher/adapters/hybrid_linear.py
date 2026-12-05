from __future__ import annotations

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.pool_patcher.buf_info_splice import (
    patch_buf_info_method,
    patch_kv_layer_ids_method,
)
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_row_source,
)


def attach_hybrid_linear(
    *,
    pool: object,
    device: torch.device,
    read_bytes: int,
    kv_token_id_vs_position_offset: int,
) -> tuple[CanaryBufferGroup, ...]:
    """Attach canary buffers to the full-attention sub-pool of a HybridLinearKVPool.

    Linear/Mamba state buffers in ``pool.mamba_pool`` are per-request recurrent states
    rather than per-token KV slots, so only ``pool.full_kv_pool`` is protected by
    canary buffers and ``get_state_buf_infos`` is left untouched.
    """
    sub_pool = pool.full_kv_pool
    if (
        getattr(pool, "use_mla", False)
        or not hasattr(sub_pool, "k_buffer")
        or not hasattr(sub_pool, "v_buffer")
    ):
        raise NotImplementedError(
            "kv-canary: HybridLinearKVPool with "
            f"full_kv_pool={type(sub_pool).__name__} is not supported; "
            "only MHA full_kv_pool is supported"
        )
    layout = getattr(sub_pool, "kv_cache_layout", "nhd")
    if layout != "nhd":
        raise NotImplementedError(
            "kv-canary: HybridLinearKVPool with "
            f"kv_cache_layout={layout!r} is not supported; "
            "only 'nhd' layout is supported"
        )
    if len(sub_pool.k_buffer) == 0 or len(sub_pool.v_buffer) == 0:
        raise NotImplementedError(
            "kv-canary: HybridLinearKVPool has no full-attention layers on this rank"
        )

    num_slots = int(sub_pool.k_buffer[0].shape[0])
    k_head = alloc_canary_buf(num_slots=num_slots, device=device)
    k_tail = alloc_canary_buf(num_slots=num_slots, device=device)
    v_head = alloc_canary_buf(num_slots=num_slots, device=device)
    v_tail = alloc_canary_buf(num_slots=num_slots, device=device)

    group = CanaryBufferGroup(
        kind=PoolKind.FULL,
        k_head=k_head,
        k_tail=k_tail,
        v_head=v_head,
        v_tail=v_tail,
        real_kv_sources_k=make_row_source(
            layer_buffer=sub_pool.k_buffer[0], read_bytes=read_bytes
        ),
        real_kv_sources_v=make_row_source(
            layer_buffer=sub_pool.v_buffer[0], read_bytes=read_bytes
        ),
        swa_index_lut=None,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    patch_buf_info_method(
        pool,
        method_name="get_contiguous_buf_infos",
        group=group,
        has_v_half=True,
        page_size=pool.page_size,
    )
    if hasattr(pool, "get_kv_layer_ids"):
        patch_kv_layer_ids_method(
            pool,
            method_name="get_kv_layer_ids",
            has_v_half=True,
        )
    return (group,)

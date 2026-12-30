from __future__ import annotations

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.pool_patcher.buf_info_splice import patch_buf_info_method
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_row_source,
)


def make_mha_canary_group(
    *,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    device: torch.device,
    read_bytes: int,
    kv_token_id_vs_position_offset: int,
) -> CanaryBufferGroup:
    num_slots = int(k_buffer.shape[0])
    return CanaryBufferGroup(
        kind=PoolKind.FULL,
        k_head=alloc_canary_buf(num_slots=num_slots, device=device),
        k_tail=alloc_canary_buf(num_slots=num_slots, device=device),
        v_head=alloc_canary_buf(num_slots=num_slots, device=device),
        v_tail=alloc_canary_buf(num_slots=num_slots, device=device),
        real_kv_sources_k=make_row_source(layer_buffer=k_buffer, read_bytes=read_bytes),
        real_kv_sources_v=make_row_source(layer_buffer=v_buffer, read_bytes=read_bytes),
        swa_index_lut=None,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )


def attach_mha(
    *,
    pool: object,
    device: torch.device,
    read_bytes: int,
    kv_token_id_vs_position_offset: int,
) -> tuple[CanaryBufferGroup, ...]:
    group = make_mha_canary_group(
        k_buffer=pool.k_buffer[0],
        v_buffer=pool.v_buffer[0],
        device=device,
        read_bytes=read_bytes,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    patch_buf_info_method(
        pool,
        method_name="get_contiguous_buf_infos",
        group=group,
        has_v_half=True,
        page_size=pool.page_size,
    )
    return (group,)

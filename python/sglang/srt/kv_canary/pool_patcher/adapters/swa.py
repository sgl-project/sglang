from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_kv_row_sources,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import patch_cpu_copy_methods


def attach_swa(
    *,
    pool: object,
    device: torch.device,
    read_bytes: int,
    fold_v: bool,
    kv_token_id_vs_position_offset: int,
) -> tuple[CanaryBufferGroup, ...]:
    full_group = _build_subpool_group(
        sub_pool=pool.full_kv_pool,
        kind=PoolKind.FULL,
        device=device,
        read_bytes=read_bytes,
        fold_v=fold_v,
        swa_lut=None,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    swa_group = _build_subpool_group(
        sub_pool=pool.swa_kv_pool,
        kind=PoolKind.SWA,
        device=device,
        read_bytes=read_bytes,
        fold_v=fold_v,
        swa_lut=pool.full_to_swa_index_mapping,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )

    # Per sub-pool: the window's copy is indexed and masked in window slots.
    patch_cpu_copy_methods(pool.full_kv_pool, group=full_group)
    patch_cpu_copy_methods(pool.swa_kv_pool, group=swa_group)
    return (full_group, swa_group)


def _build_subpool_group(
    *,
    sub_pool: object,
    kind: PoolKind,
    device: torch.device,
    read_bytes: int,
    fold_v: bool,
    swa_lut: Optional[torch.Tensor],
    kv_token_id_vs_position_offset: int,
) -> CanaryBufferGroup:
    return CanaryBufferGroup(
        kind=kind,
        labels=alloc_canary_buf(
            num_slots=int(sub_pool.k_buffer[0].shape[0]), device=device
        ),
        real_kv_sources=make_kv_row_sources(
            k_buffer=sub_pool.k_buffer[0],
            v_buffer=sub_pool.v_buffer[0],
            read_bytes=read_bytes,
            fold_v=fold_v,
        ),
        swa_index_lut=swa_lut,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )

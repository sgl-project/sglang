from __future__ import annotations

import torch

from sglang.srt.kv_canary.buffer_group import CanaryBufferGroup, PoolKind
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import (
    alloc_canary_buf,
    make_kv_row_sources,
)
from sglang.srt.kv_canary.pool_patcher.cpu_copy import patch_cpu_copy_methods


def attach_mha(
    *,
    pool: object,
    device: torch.device,
    read_bytes: int,
    fold_v: bool,
    kv_token_id_vs_position_offset: int,
) -> tuple[CanaryBufferGroup, ...]:
    group = CanaryBufferGroup(
        kind=PoolKind.FULL,
        labels=alloc_canary_buf(
            num_slots=int(pool.k_buffer[0].shape[0]), device=device
        ),
        real_kv_sources=make_kv_row_sources(
            k_buffer=pool.k_buffer[0],
            v_buffer=pool.v_buffer[0],
            read_bytes=read_bytes,
            fold_v=fold_v,
        ),
        swa_index_lut=None,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    patch_cpu_copy_methods(pool, group=group)
    return (group,)

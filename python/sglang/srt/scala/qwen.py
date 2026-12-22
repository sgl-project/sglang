# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen3 dense MHA: the one-state-family SCALA configuration.

All layers share one paged K/V family: every layer's K and V rows live in two
alternating arenas (layer parity), append rows are written back exactly, and
the canonical copy of each layer is a pinned host tensor with the device pool's
row geometry.
"""

from __future__ import annotations

from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.families import (
    Ownership,
    StateFamily,
    TensorGeometry,
    Writeback,
)

QWEN3_MODEL_TYPE = "qwen3"


def is_qwen3_dense_architecture(config) -> bool:
    return config.model_type == QWEN3_MODEL_TYPE


def build_qwen_family(
    *,
    pool: ScalaDenseMHATokenToKVPool,
    layer_ids: tuple[int, ...] | None = None,
    slot_base: int = 0,
    name: str = "kv",
) -> StateFamily:
    """One paged K/V family covering every dense layer.

    The tensor list is derived from whatever buffers the pool bound, so a
    quantized recipe's scale buffers join the family automatically and no dtype
    is named anywhere in this file.
    """
    layer_ids = tuple(range(pool.layer_num)) if layer_ids is None else layer_ids
    if len(layer_ids) != pool.layer_num:
        raise ValueError("SCALA paged K/V topology does not match its logical pool")
    arenas = pool.scala_storage.arenas
    canonical = pool.scala_storage.canonical
    if not arenas:
        raise RuntimeError("SCALA dense pool exposed no arenas")
    tensors = tuple(
        TensorGeometry.from_layers(
            host_layers=canonical[name].layers, arena_layers=arenas[name]
        )
        for name in pool.scala_buffer_names()
    )
    return StateFamily(
        name=name,
        layer_ids=layer_ids,
        ownership=Ownership.TOKEN_PAGES,
        writeback=Writeback.APPEND_ROWS,
        slot_base=slot_base,
        arena_count=pool.arena_count,
        page_size=pool.page_size,
        tensors=tensors,
    )

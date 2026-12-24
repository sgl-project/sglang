# SPDX-License-Identifier: Apache-2.0
"""INT8 Top-K over paged index keys on Ascend A3."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from sgl_kernel_npu.operators import indexer as indexer_ops
from sgl_kernel_npu.operators import quant as quant_ops

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import A3_INT8_IMPL

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
        DSV4NPUTokenToKVPool,
    )


def _visible_topk(
    indices: torch.Tensor, positions: torch.Tensor, ratio: int, capacity: int
) -> torch.Tensor:
    # The reader stops at the first -1. Sort live positions ahead of all padding.
    visible = (positions.reshape(-1, 1) + 1) // ratio
    valid = (indices >= 0) & (indices < visible)
    # A3 sorts int32 on AiCPU. FP32 preserves every integer up to 2**24.
    if capacity <= 1 << 24:
        indices = indices.float()
        pad = torch.finfo(torch.float32).max
    else:
        pad = torch.iinfo(torch.int32).max
    ordered = indices.masked_fill(~valid, pad).sort(dim=-1).values
    return ordered.masked_fill(ordered == pad, -1).int()


class A3Int8Indexer:
    def __init__(
        self, *, pool: DSV4NPUTokenToKVPool, num_heads: int, head_dim: int, topk: int
    ):
        self.pool = pool
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.topk = topk

    @staticmethod
    def quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # One FP16 dequantization scale per K row or per (query, head).
        data, scale = quant_ops.dynamic_quant(x.contiguous(), dst_type=torch.int8)
        return data, scale.half()

    def select(
        self,
        *,
        layer,
        query,
        hidden_states,
        positions,
        block_table,
        candidates: tuple[torch.Tensor, torch.Tensor] | None = None,
        **index_args,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        indexer = layer.indexer
        q, q_scale = self.quantize(query)
        k = self.pool.get_index_k(layer.layer_id)
        k_scale = self.pool.get_index_scale(layer.layer_id).squeeze(-1)
        weights = (
            indexer.head_weights_raw(hidden_states).float() * indexer.head_weight_scale
        )
        inputs = (q, k, weights.half(), q_scale, k_scale, self.topk, 2)
        schedule = (self.num_heads, 1, self.head_dim, self.topk, 2)
        args = dict(impl=A3_INT8_IMPL, **index_args)
        batch_size = args["seqused_k"].shape[0]
        published = None
        if candidates is not None:
            # The source produces device lengths inside the graph. The consumer
            # schedule must read them again on each replay.
            blocks, lengths = candidates
            args.update(
                candidate_block_length=lengths,
                candidate_block_size=indexer.candidate_block_size,
            )
            metadata = indexer_ops.quant_sparse_lightning_indexer_metadata(
                *schedule, batch_size=batch_size, **args
            )
            indices, _ = indexer_ops.quant_sparse_lightning_indexer(
                *inputs,
                metadata=metadata,
                block_table=block_table,
                candidate_block_indices=blocks,
                **args,
            )
        else:
            if indexer.is_candidate_source:
                args.update(
                    candidate_topk_blocks=indexer.candidate_topk_blocks,
                    candidate_block_size=indexer.candidate_block_size,
                )
            metadata = indexer_ops.quant_lightning_indexer_metadata(
                *schedule, batch_size=batch_size, **args
            )
            result = indexer_ops.quant_lightning_indexer(
                *inputs, metadata=metadata, block_table=block_table, **args
            )
            indices = result[0]
            if indexer.is_candidate_source:
                published = result[2:]
        topk = _visible_topk(
            indices.view(query.shape[0], self.topk),
            positions,
            layer.compress_ratio,
            k.shape[0] * k.shape[1],
        )
        return topk, published

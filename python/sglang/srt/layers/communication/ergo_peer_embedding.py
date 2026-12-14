# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo extend embedding without the fp32 all-reduce (SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2).

`VocabParallelEmbedding` looks every token up in this rank's vocab shard (zero rows for
the others' tokens) and all-reduces the fp32 [tokens, hidden] result: 512 MB at a 16K
extend of Ergo-1 (hidden 8192), ~2 ms of NCCL ring per pass on VR TP8. Here each rank's
vocab shard lives in a symmetric allocation of the TP group, and a rank reads the rows
it needs (its sequence-parallel rows, or every row of a replicated extend) straight from
the owning rank's shard over NVLink. Every value is a copy of one table entry, as the
all-reduce of one nonzero term and zeros is: bit-identical.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.distributed as dist
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 2048


@triton.jit
def _peer_embedding_rows_kernel(
    out_ptr,
    ids_ptr,
    shard_ptrs_ptr,
    first_row,
    num_valid_rows,
    rows_per_shard,
    vocab_size,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = c < hidden
    out = out_ptr + r * hidden + c
    if r < num_valid_rows:
        token = tl.load(ids_ptr + first_row + r).to(tl.int64)
        if (token >= 0) & (token < vocab_size):
            owner = token // rows_per_shard
            local = token - owner * rows_per_shard
            shard = tl.load(shard_ptrs_ptr + owner).to(tl.pointer_type(tl.float32))
            tl.store(out, tl.load(shard + local * hidden + c, mask=mask), mask=mask)
        else:
            tl.store(out, tl.zeros([BLOCK], tl.float32), mask=mask)
    else:
        tl.store(out, tl.zeros([BLOCK], tl.float32), mask=mask)


class PeerEmbedding:
    """The TP group's fp32 vocab shards in one symmetric allocation; `rows` reads any
    token's row from its owner."""

    def __init__(self, embedding, coordinator) -> None:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            SymmetricBuffer,
        )

        weight = embedding.weight
        self.world_size = coordinator.world_size
        self.rank = coordinator.rank_in_group
        self.rows_per_shard, self.hidden = weight.shape
        self.vocab_size = int(embedding.org_vocab_size)
        symmetric = SymmetricBuffer(
            coordinator.cpu_group, coordinator.device, weight.numel() * 4
        )
        local = (
            symmetric.slabs[self.rank]
            .view(torch.float32)
            .view(self.rows_per_shard, self.hidden)
        )
        local.copy_(weight.data)
        # The module (and the draft that shares it) now reads the symmetric copy; the
        # old storage is freed with its last reference.
        weight.data = local
        self.shard_ptrs = torch.tensor(
            [slab.data_ptr() for slab in symmetric.slabs],
            dtype=torch.int64,
            device=coordinator.device,
        )
        self._owner = symmetric
        torch.cuda.synchronize(coordinator.device)
        dist.barrier(group=coordinator.cpu_group)

    @staticmethod
    def supported(embedding, coordinator) -> Optional[str]:
        """Why this embedding cannot be served, or None."""
        if coordinator.world_size != embedding.tp_size or embedding.tp_size == 1:
            return "the TP group is not the embedding's"
        if embedding.weight.dtype != torch.float32 or embedding.weight.dim() != 2:
            return "the table is not an fp32 matrix"
        if getattr(embedding, "use_attn_tp_group", False):
            return "the embedding uses the attention TP group"
        indices = embedding.shard_indices
        per_shard = embedding.num_embeddings_per_partition
        if (
            indices.num_added_elements != 0
            or embedding.org_vocab_size != per_shard * embedding.tp_size
            or indices.org_vocab_start_index != coordinator.rank_in_group * per_shard
            or indices.org_vocab_end_index
            != (coordinator.rank_in_group + 1) * per_shard
        ):
            return "the vocab shards are not even, unpadded slices"
        return None

    def rows(
        self, input_ids: torch.Tensor, first_row: int, num_rows: int, out_rows: int
    ) -> torch.Tensor:
        """fp32 embeddings of `input_ids[first_row : first_row + num_rows]` in
        [out_rows, hidden], rows past num_rows zero."""
        out = torch.empty(
            (out_rows, self.hidden), dtype=torch.float32, device=input_ids.device
        )
        if out_rows == 0:
            return out
        _peer_embedding_rows_kernel[(out_rows, triton.cdiv(self.hidden, _BLOCK))](
            out,
            input_ids.contiguous(),
            self.shard_ptrs,
            first_row,
            num_rows,
            self.rows_per_shard,
            self.vocab_size,
            hidden=self.hidden,
            BLOCK=_BLOCK,
            num_warps=4,
        )
        return out

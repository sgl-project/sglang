# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Query-row sharding planner and gather helper for DeepSeek-V4.1 NPU A2/A3
eager prefill indexers (LightningIndexerV2 and SparseLightningIndexer).

Partitions packed TND query rows contiguously across the attention-TP group:
- Every rank keeps the full history + current-chunk index K and only projects
  and scores its local slice of query rows.
- Only active requests with at least one local query token are passed to CANN
  kernels, avoiding zero-length request entries.
- Under right-aligned causal masking (``mask_mode=3``), each active request's
  effective local KV length is derived on device by subtracting the trailing
  query rows owned by higher ranks (works for ratio=1 and ratio=2 without D2H
  synchronization).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Union

import torch

from sglang.srt.layers.dp_attention import attn_tp_all_gather_into_tensor


@dataclass(frozen=True)
class Dsv41IndexerRowShardPlan:
    """Host-side integer metadata for one attention-TP rank's query-row shard."""

    total_rows: int
    rows_per_rank: int
    local_start: int
    local_end: int
    # Request indices that own at least one query token on this rank.
    active_req_ids: tuple[int, ...]
    # Local cumulative query lengths with leading 0; last entry equals num_real.
    local_cu_seqlens_q: tuple[int, ...]
    # Trailing query tokens of each active request owned by later ranks,
    # subtracted from full_seq_lens to align mask_mode=3 causal visibility.
    local_tail_trim: tuple[int, ...]
    world: int
    rank: int

    @property
    def num_real(self) -> int:
        return self.local_end - self.local_start

    @property
    def local_slice(self) -> slice:
        return slice(self.local_start, self.local_end)


def plan_dsv41_indexer_row_shard(
    cu_seqlens_q: Sequence[int], tp_size: int, tp_rank: int
) -> Dsv41IndexerRowShardPlan:
    """Build the query-row shard plan for ``tp_rank`` from global ``cu_seqlens_q``."""
    assert tp_size >= 1, f"tp_size must be positive, got {tp_size}"
    assert 0 <= tp_rank < tp_size, f"tp_rank {tp_rank} outside [0, {tp_size})"
    assert len(cu_seqlens_q) >= 1 and int(cu_seqlens_q[0]) == 0, (
        "cu_seqlens_q must start with leading 0"
    )

    total_rows = int(cu_seqlens_q[-1])
    rows_per_rank = (total_rows + tp_size - 1) // tp_size if total_rows > 0 else 0
    local_start = min(tp_rank * rows_per_rank, total_rows)
    local_end = min(local_start + rows_per_rank, total_rows)

    active_req_ids: list[int] = []
    local_cu: list[int] = [0]
    local_tail_trim: list[int] = []
    running = 0
    for req_idx in range(len(cu_seqlens_q) - 1):
        req_start = int(cu_seqlens_q[req_idx])
        req_end = int(cu_seqlens_q[req_idx + 1])
        assert req_end >= req_start, (
            f"cu_seqlens_q must be non-decreasing: {req_start} > {req_end}"
        )
        seg_start = max(req_start, local_start)
        seg_end = min(req_end, local_end)
        q_len = seg_end - seg_start
        if q_len > 0:
            active_req_ids.append(req_idx)
            running += q_len
            local_cu.append(running)
            local_tail_trim.append(req_end - seg_end)

    assert running == local_end - local_start
    return Dsv41IndexerRowShardPlan(
        total_rows=total_rows,
        rows_per_rank=rows_per_rank,
        local_start=local_start,
        local_end=local_end,
        active_req_ids=tuple(active_req_ids),
        local_cu_seqlens_q=tuple(local_cu),
        local_tail_trim=tuple(local_tail_trim),
        world=tp_size,
        rank=tp_rank,
    )


@dataclass(frozen=True)
class Dsv41IndexerRowShard:
    """Device-bound shard handle reused across all low-ratio indexer layers in one forward."""

    plan: Dsv41IndexerRowShardPlan
    req_selector: Union[slice, torch.Tensor]
    local_cu_seqlens_q: torch.Tensor
    local_tail_trim: torch.Tensor

    @classmethod
    def from_plan(
        cls, plan: Dsv41IndexerRowShardPlan, device: torch.device
    ) -> Dsv41IndexerRowShard:
        active = plan.active_req_ids
        if not active:
            req_selector: Union[slice, torch.Tensor] = slice(0, 0)
        elif active[-1] - active[0] + 1 == len(active):
            # Contiguous active requests are the common case; slicing avoids
            # index_select copies.
            req_selector = slice(active[0], active[-1] + 1)
        else:
            req_selector = torch.tensor(active, dtype=torch.int64, device=device)
        return cls(
            plan=plan,
            req_selector=req_selector,
            local_cu_seqlens_q=torch.tensor(
                plan.local_cu_seqlens_q, dtype=torch.int32, device=device
            ),
            local_tail_trim=torch.tensor(
                plan.local_tail_trim, dtype=torch.int32, device=device
            ),
        )

    @property
    def total_rows(self) -> int:
        return self.plan.total_rows

    @property
    def rows_per_rank(self) -> int:
        return self.plan.rows_per_rank

    @property
    def num_real(self) -> int:
        return self.plan.num_real

    @property
    def local_slice(self) -> slice:
        return self.plan.local_slice

    def local_seq_lens(self, full_seq_lens: torch.Tensor) -> torch.Tensor:
        """Compute each active request's visible KV length at its last local query row."""
        return (full_seq_lens[self.req_selector] - self.local_tail_trim).to(torch.int32)

    def select_block_table(self, block_table: torch.Tensor) -> torch.Tensor:
        return block_table[self.req_selector].to(torch.int32).contiguous()

    def gather(self, local_topk: torch.Tensor) -> torch.Tensor:
        """All-gather local top-k selections across attention-TP and trim padding rows."""
        assert local_topk.shape[0] == self.num_real, (
            f"local_topk rows {local_topk.shape[0]} != expected {self.num_real}"
        )
        local_topk = local_topk.to(torch.int32)
        if local_topk.shape[0] < self.rows_per_rank:
            # Pad tail or empty ranks to uniform shard height before all-gather.
            padded = local_topk.new_full((self.rows_per_rank, local_topk.shape[1]), -1)
            if local_topk.shape[0] > 0:
                padded[: local_topk.shape[0]].copy_(local_topk)
            local_topk = padded
        gathered = local_topk.new_empty(
            (self.plan.world * self.rows_per_rank, local_topk.shape[1])
        )
        attn_tp_all_gather_into_tensor(gathered, local_topk.contiguous())
        return gathered[: self.total_rows]

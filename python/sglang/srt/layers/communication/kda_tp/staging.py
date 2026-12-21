# SPDX-License-Identifier: Apache-2.0
"""KDA TP state on the PD decode worker: full-width staging slots, imports, and state-slot ops."""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Tuple

import torch

from sglang.srt.layers.communication.kda_tp import (
    all_gather_padded,
    group,
    lazy_mamba_slot,
    local_rank,
    local_values,
    width,
)
from sglang.srt.utils.device import create_device_event

logger = logging.getLogger(__name__)


class KdaTpStaging:
    """PD-received full-width KDA state slots and their all-to-all into each rank's head shard."""

    def __init__(self, pool, cache_params, num_slots: int, device):
        from sglang.srt.configs.mamba_utils import KimiLinearStateShape

        shape = cache_params.shape
        if not isinstance(shape, KimiLinearStateShape):
            raise TypeError(
                f"KDA TP staging needs Kimi linear state, got {type(shape)}"
            )
        if num_slots < 1:
            raise ValueError(f"KDA TP staging needs at least one slot, got {num_slots}")
        full = KimiLinearStateShape.create(
            tp_world_size=1,
            num_heads=shape.num_heads,
            head_dim=shape.head_dim,
            num_k_heads=shape.num_k_heads,
            head_k_dim=shape.head_k_dim,
            conv_kernel_size=shape.conv_kernel,
        )
        W = width()
        if full.temporal[0] % W:
            raise ValueError(
                f"KDA TP: {full.temporal[0]} heads do not split over {W} ranks"
            )
        self.layer_ids = list(pool.mamba_layer_ids)
        L = len(self.layer_ids)
        with pool.state_allocation_region():
            self.conv = [
                torch.zeros(
                    (L, num_slots) + tuple(c),
                    dtype=cache_params.dtype.conv,
                    device=device,
                )
                for c in full.conv
            ]
            self.temporal = torch.zeros(
                (L, num_slots) + tuple(full.temporal),
                dtype=cache_params.dtype.temporal,
                device=device,
            )
        self.conv_slice_axis = full.conv_slice_axis
        # Conv channels reordered rank-major so rank r's block is its local layout.
        groups = full.conv_shard_groups
        cols, off = [[] for _ in range(W)], 0
        for g in groups:
            if g % W:
                raise ValueError(
                    f"KDA TP: conv group {g} does not split over {W} ranks"
                )
            for r in range(W):
                cols[r].extend(range(off + r * g // W, off + (r + 1) * g // W))
            off += g
        self._conv_rank_major = torch.tensor(
            [c for r in cols for c in r], dtype=torch.int64, device=device
        )
        self._free: List[int] = list(range(num_slots))
        self._pending: Dict[int, Any] = {}  # stage -> admitted request
        self._draining: List[
            Tuple[Any, List[int]]
        ] = []  # (event, stages) being imported
        nbytes = sum(t.nbytes for t in self.conv) + self.temporal.nbytes
        logger.info(
            "KDA TP PD decode: %d staging slots for prefill state (%.2f GB)",
            num_slots,
            nbytes / 1e9,
        )

    # Transfer registration, in MambaPool._iter_transfer_state_entries order and format.
    def iter_transfer_state_entries(self):
        for conv in self.conv:
            for i, layer_id in enumerate(self.layer_ids):
                yield "conv", conv[i], self.conv_slice_axis, layer_id
        for i, layer_id in enumerate(self.layer_ids):
            yield "temporal", self.temporal[i], 0, layer_id

    def _rank_major(self, t: torch.Tensor, kind: str) -> torch.Tensor:
        # Sizes are explicit: a rank with nothing to send has c == 0.
        W = width()
        Lc, c = t.shape[:2]
        per = math.prod(t.shape[2:]) // W
        if kind == "temporal":
            t = t.reshape(Lc, c, W, per)
            return t.permute(2, 1, 0, 3).contiguous()
        # conv: [Lc, c, K-1, D] (channels last) -> [Lc, c, K-1, W, D/W]
        k1, d = t.shape[2], t.shape[3]
        t = t.index_select(3, self._conv_rank_major).reshape(Lc, c, k1, W, d // W)
        return t.permute(3, 1, 0, 2, 4).reshape(W, c, Lc, per).contiguous()

    def _state_pairs(self, mamba_pool):
        cache = mamba_pool.mamba_cache
        pairs = [(stage, shard, "conv") for stage, shard in zip(self.conv, cache.conv)]
        pairs.append((self.temporal, cache.temporal, "temporal"))
        return pairs

    # Bounds the all-to-all buffers of one chunk of layers.
    chunk_bytes = 256 << 20

    def _layer_chunk(self, L: int, nbytes_per_layer: int) -> int:
        # Every rank must derive it from the same global sizes.
        return max(1, min(L, self.chunk_bytes // max(1, nbytes_per_layer)))

    def scatter(
        self, mamba_pool, stages: List[int], counts: List[int], dst: torch.Tensor
    ) -> None:
        # Collective over the TP group; every rank passes the same ``counts``.
        g = group()
        W = g.world_size
        dev = self.temporal.device
        n_max, n_total = max(counts), sum(counts)
        c = len(stages)
        stage_idx = torch.tensor(stages, dtype=torch.int64, device=dev)
        L = len(self.layer_ids)
        for src, dst_t, kind in self._state_pairs(mamba_pool):
            Lc = self._layer_chunk(L, n_max * src[0, 0].nbytes)
            for l0 in range(0, L, Lc):
                l1 = min(L, l0 + Lc)
                send = self._rank_major(src[l0:l1].index_select(1, stage_idx), kind)
                per = send.shape[-1]
                recv = torch.empty((n_total, l1 - l0, per), dtype=src.dtype, device=dev)
                torch.distributed.all_to_all_single(
                    recv.view(-1),
                    send.view(-1),
                    output_split_sizes=[n * (l1 - l0) * per for n in counts],
                    input_split_sizes=[c * (l1 - l0) * per] * W,
                    group=g.device_group,
                )
                slot_shape = dst_t.shape[2:]
                dst_t[l0:l1, dst] = recv.view(n_total, l1 - l0, *slot_shape).transpose(
                    0, 1
                )

    def _reclaim(self) -> None:
        still = []
        for event, stages in self._draining:
            if event is None or event.query():
                self._free.extend(stages)
            else:
                still.append((event, stages))
        self._draining = still

    def has_room(self) -> bool:
        self._reclaim()
        return bool(self._free)

    def reserve_for(self, req) -> None:
        # Publishing, re-publishing and checksum verification all use this row.
        req.kda_tp_stage = self._free.pop()

    def release_request(self, req) -> None:
        # Cancellation before the forward imports this request.
        stage = getattr(req, "kda_tp_stage", None)
        if stage is not None:
            self._pending.pop(stage, None)
            self._free.append(stage)
            req.kda_tp_stage = None

    def queue_imports(self, reqs) -> None:
        for req in reqs:
            stage = getattr(req, "kda_tp_stage", None)
            if stage is not None:
                self._pending[stage] = req

    def take_pending(self) -> List[Tuple[int, int]]:
        # Transfer ownership to the forward until its device event completes.
        pairs = []
        for stage, req in self._pending.items():
            pairs.append((stage, int(req.kv.mamba_pool_idx)))
            req.kda_tp_stage = None
        self._pending.clear()
        return pairs

    def import_states(
        self, mamba_pool, local: List[Tuple[int, int]], counts: List[int]
    ) -> None:
        # Collective over the TP group (every rank, counts from the MLP sync).
        dev = self.temporal.device
        slots = torch.tensor([s for _, s in local], dtype=torch.int64, device=dev)
        gathered = all_gather_padded(slots, max(counts), -1).view(
            group().world_size, max(counts)
        )
        dst = torch.cat(
            [gathered[j, : counts[j]] for j in range(len(counts)) if counts[j]]
        )
        self.scatter(mamba_pool, [st for st, _ in local], counts, dst)
        event = None
        if local and dev.type == "npu":
            event = create_device_event(dev)
            event.record()
        if local:
            self._draining.append((event, [stage for stage, _ in local]))

    def run_imports(self, mamba_pool, forward_batch) -> None:
        # Every rank, before the first KDA layer reads the states.
        counts = forward_batch.dp_kda_tp_state_imports
        local = forward_batch.kda_tp_state_imports or []
        forward_batch.kda_tp_state_imports = None
        counts = local_values(counts)
        if not any(counts):
            return
        rank = local_rank()
        if len(local) != counts[rank]:
            raise RuntimeError(
                f"KDA TP: {len(local)} local state imports, MLP sync advertised {counts[rank]}"
            )
        self.import_states(mamba_pool, local, counts)

    def admit(self, req_to_token_pool, req) -> bool:
        """Whether a transferred request can join the batch now (its state slot is bound)."""
        if not getattr(req, "kda_tp_lazy_mamba", False) or req.kv.holds_mamba:
            return True
        mid = req_to_token_pool.mamba_allocator.alloc(1)
        if mid is None:
            return False
        req.kv.mamba_pool_idx = mid[0]
        req.kv.mamba_needs_clear = True
        req_to_token_pool.req_index_to_mamba_index_mapping[req.kv.req_pool_idx] = mid[
            0
        ].to(torch.int32)
        req.kda_tp_lazy_mamba = False
        return True

    def mark_lazy(self, req_to_token_pool, req) -> None:
        if not req.kv.holds_mamba and lazy_mamba_slot(
            req_to_token_pool.enable_mamba_extra_buffer
        ):
            req.kda_tp_lazy_mamba = True

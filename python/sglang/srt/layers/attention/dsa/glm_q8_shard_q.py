"""Node-local query-row sharding for Hopper GLM Q8 sparse prefill.

KV and Top-K sets stay replicated. Exchange only active FP8 Q heads, compute
each row once per node, then return BF16 output heads to their TP owners.
Different per-rank Top-K permutations can introduce FP8 rounding differences.
"""

from __future__ import annotations

import logging
import socket

import torch
import torch.distributed as dist

from sglang.srt.layers.communication.shard_q_exchange import get_shard_q_exchange

logger = logging.getLogger(__name__)
_node_groups = {}


def node_local_attention_group(coordinator):
    """Discover node membership once, without assuming contiguous TP ranks."""
    parent = coordinator.device_group
    key = (id(parent), parent.group_name)
    if key not in _node_groups:
        hosts = [None] * coordinator.world_size
        dist.all_gather_object(hosts, socket.gethostname(), group=coordinator.cpu_group)
        my_host = hosts[coordinator.rank_in_group]
        ranks = [r for r, host in zip(coordinator.ranks, hosts) if host == my_host]
        # Disjoint node groups can initialize concurrently; nonmembers do not
        # join their collectives. Reuse for every backend of the same TP group.
        _node_groups[key] = (
            dist.new_group(
                ranks,
                backend="nccl",
                use_local_synchronization=True,
                group_desc="glm-q8-node",
            )
            if len(ranks) > 1
            else None
        )
    return _node_groups[key]


class GlmQ8ShardQ:
    def __init__(self, group, *, min_rows: int = 2048):
        self.world = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.exchange = get_shard_q_exchange(group)
        self.min_rows = max(1, min_rows)
        self._bounds = {}
        self._qpad = None
        self._logged = set()

    def eligible(self, heads, rows, batch):
        # Decisions use replicated host metadata; no per-layer D2H collective.
        return (
            self.exchange is not None
            and self.world > 1
            and rows >= self.min_rows
            and heads * self.world <= 64
            and batch is not None
            and batch.forward_mode.is_extend_without_speculative()
            and batch.attn_cp_metadata is None
            and not torch.cuda.is_current_stream_capturing()
        )

    def split(self, q, indices, *, dual_bank):
        rows, heads, dim = q.shape
        entry = self._bounds.get(rows)
        if entry is None:
            per = -(-rows // self.world)
            bounds = [min(r * per, rows) for r in range(self.world + 1)]
            entry = (bounds, torch.tensor(bounds, dtype=torch.int32, device=q.device))
            # Keep metadata bounded across varying serving batch sizes.
            if len(self._bounds) >= 32:
                self._bounds.clear()
            self._bounds[rows] = entry
        bounds, bounds_gpu = entry
        lo, hi = bounds[self.rank : self.rank + 2]
        q_rows = self.exchange.exchange_q(
            q,
            bounds_gpu,
            max_count=max(b - a for a, b in zip(bounds, bounds[1:])),
            count=hi - lo,
        )
        all_heads = heads * self.world
        if all_heads < 64:
            if self._qpad is None or self._qpad.shape[0] < hi - lo:
                self._qpad = torch.zeros(
                    (hi - lo, 64, dim), dtype=q.dtype, device=q.device
                )
            self._qpad[:, all_heads:].zero_()
            q_pad = self._qpad[: hi - lo]
            q_pad[:, :all_heads].copy_(q_rows)
        else:
            q_pad = q_rows
        if dual_bank not in self._logged:
            logger.info(
                "GLM Q8 ShardQ active: bank=%s node_gpus=%d heads=%d->%d rows=%d",
                "dual" if dual_bank else "single",
                self.world,
                heads,
                all_heads,
                rows,
            )
            self._logged.add(dual_bank)
        return q_pad, indices[lo:hi], (lo, rows, all_heads)

    def restore(self, out, plan):
        lo, rows, all_heads = plan
        return self.exchange.exchange_out(
            out[:, :all_heads].contiguous(), row0=lo, rows=rows
        )

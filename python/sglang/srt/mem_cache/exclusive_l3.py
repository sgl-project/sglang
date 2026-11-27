"""Exclusive HiCache L3 under write_back: L3 holds the pages that leave host.

With ``--hicache-write-policy write_back`` a page reaches host only when the
device evicts it. Writing it to L3 at that point keeps every host page in L3
too, so L3 adds nothing to the host's capacity. In exclusive mode the host
insert writes nothing to L3; instead, once host use passes a watermark, the
oldest host-only pages are written in the background, and host eviction (its
policy order unchanged) frees them like any other page. A page evicted before
its write landed is dropped and counted.

This module keeps the per-host-page beliefs and the write order; the cache
drives it from the points where a page changes tier:

- demote (device copy dropped, host copy kept): the page is host-only and,
  unless already stored, owned by the demoted node, which is queued;
- load-back commit (host copy also on device): nothing is lost if the host
  copy goes;
- prefetch insert (read from L3): stored;
- write ack (rank-agreed written prefix): stored;
- host free (any tree step result): a page still owned is unstored; the cache
  counts it lost when its owner left the tree, i.e. the page was evicted
  while host-only rather than reclaimed as a device duplicate.

Correctness never depends on these beliefs. L3 keys are content hash chains,
a write holds its node's host lock until the ack (so the pages it reads cannot
be freed or reused), and a lookup stops at the first missing page. A wrong
belief costs a redundant write or a recompute, never a wrong page.

Rank determinism: every mutation runs on the scheduler thread at points all
TP ranks and PP stages reach with identical trees, and a write's verdict is
the drain's rank-agreed written prefix, so the beliefs and the write order
stay identical across ranks (the cache folds ``digest`` into its per-tick
rank cross-check).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from typing import Callable, Optional

import torch

from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId

# Page states below zero; a state >= 0 is the id of the host-only node that
# owns the page and has not had it stored.
_UNTRACKED = -1  # free, also on device, or of unknown provenance
_STORED = -2  # host-only, acked in L3
_STORED_ON_DEVICE = -3  # acked in L3 and also on device

# Host-pool use fraction at which the oldest host-only pages start going to L3;
# a write starts only while the stored-and-still-resident plus in-flight tokens
# are below 1 - this of the pool. Arbitrary.
WATERMARK = 0.9
# A write starts only while fewer tokens than this are in flight; it pins its
# whole node on host, so the count can pass this by less than a node. Arbitrary.
MAX_INFLIGHT_TOKENS = 65536

_DIGEST_MASK = (1 << 42) - 1
# Arbitrary; the dropped-tokens metric carries every loss as it happens.
_LOSS_REPORT_PERIOD_S = 60.0


class ExclusiveL3Tracker:
    """Host-page L3 beliefs and the oldest-first write queue (see module doc)."""

    def __init__(
        self,
        *,
        host_tokens: int,
        page_size: int,
        watermark: float,
        max_inflight_tokens: int,
    ):
        self.page_size = page_size
        self.host_tokens = host_tokens
        self.start_used_tokens = int(watermark * host_tokens)
        self.reserve_tokens = host_tokens - self.start_used_tokens
        self.max_inflight_tokens = max_inflight_tokens
        # One entry per host page, indexed by host slot // page_size.
        self._page_state = torch.full(
            (host_tokens // page_size + 1,), _UNTRACKED, dtype=torch.int64
        )
        # Host-only nodes in demote order: children before their parents, the
        # oldest first.
        self._queue: OrderedDict[NodeId, None] = OrderedDict()
        self._inflight: dict[int, tuple[NodeId, torch.Tensor]] = {}
        self._inflight_nodes: Counter[NodeId] = Counter()
        self.inflight_tokens = 0
        # Host-only tokens believed stored: the share of host that L3 duplicates.
        self.stored_host_only_tokens = 0
        self.lost_tokens_total = 0
        self._reported_lost_tokens = 0
        self._reported_at = float("-inf")
        self.digest = 0

    def reset(self) -> None:
        self._page_state.fill_(_UNTRACKED)
        self._queue.clear()
        self._inflight.clear()
        self._inflight_nodes.clear()
        self.inflight_tokens = 0
        self.stored_host_only_tokens = 0

    def _pages(self, host_indices: torch.Tensor) -> torch.Tensor:
        # Host values are whole pages, each a page_size-aligned run of slots.
        return host_indices[:: self.page_size] // self.page_size

    def _count_tokens(self, mask: torch.Tensor) -> int:
        return int(mask.sum()) * self.page_size

    def on_demote(self, node_id: NodeId, host_value: torch.Tensor) -> None:
        pages = self._pages(host_value)
        state = self._page_state[pages]
        stored = (state == _STORED) | (state == _STORED_ON_DEVICE)
        self.stored_host_only_tokens += self._count_tokens(state == _STORED_ON_DEVICE)
        self._page_state[pages] = torch.where(
            stored, torch.full_like(state, _STORED), torch.full_like(state, node_id)
        )
        if not bool(stored.all()):
            self._queue[node_id] = None
            self._queue.move_to_end(node_id)

    def on_load_back(self, host_indices: torch.Tensor) -> None:
        pages = self._pages(host_indices)
        state = self._page_state[pages]
        stored = (state == _STORED) | (state == _STORED_ON_DEVICE)
        self.stored_host_only_tokens -= self._count_tokens(state == _STORED)
        self._page_state[pages] = torch.where(
            stored,
            torch.full_like(state, _STORED_ON_DEVICE),
            torch.full_like(state, _UNTRACKED),
        )

    def on_prefetch_insert(self, host_indices: torch.Tensor) -> None:
        pages = self._pages(host_indices)
        state = self._page_state[pages]
        self.stored_host_only_tokens += self._count_tokens(state != _STORED)
        self._page_state[pages] = _STORED

    def on_free(self, host_indices: torch.Tensor) -> dict[NodeId, int]:
        """Forget freed pages; returns the unstored tokens per owning node."""
        pages = self._pages(host_indices)
        state = self._page_state[pages]
        self.stored_host_only_tokens -= self._count_tokens(state == _STORED)
        self._page_state[pages] = _UNTRACKED
        owned = state[state >= 0]
        if owned.numel() == 0:
            return {}
        owners, counts = torch.unique(owned, return_counts=True)
        return {
            owner: count * self.page_size
            for owner, count in zip(owners.tolist(), counts.tolist())
        }

    def record_lost(self, num_tokens: int) -> None:
        self.lost_tokens_total += num_tokens

    def take_loss_report(self, *, now: float) -> int:
        """Tokens lost since the last report, at most one report per period;
        0 when none is due."""
        unreported = self.lost_tokens_total - self._reported_lost_tokens
        if unreported <= 0 or now - self._reported_at < _LOSS_REPORT_PERIOD_S:
            return 0
        self._reported_lost_tokens = self.lost_tokens_total
        self._reported_at = now
        return unreported

    def is_stored(self, host_value: torch.Tensor) -> bool:
        state = self._page_state[self._pages(host_value)]
        return bool(((state == _STORED) | (state == _STORED_ON_DEVICE)).all())

    def wants_write(self, *, used_tokens: int) -> bool:
        return (
            bool(self._queue)
            and used_tokens >= self.start_used_tokens
            and self.inflight_tokens < self.max_inflight_tokens
            and self.stored_host_only_tokens + self.inflight_tokens
            < self.reserve_tokens
        )

    def pop_oldest(self) -> NodeId:
        node_id, _ = self._queue.popitem(last=False)
        return node_id

    def compact_queue(self, *, keep: Callable[[NodeId], bool]) -> None:
        """Drop entries that ``keep`` rejects once the queue outgrows the host
        pages; each live host-only node holds at least one, so the excess is
        stale (evicted or reloaded) entries the paused writes never popped."""
        if len(self._queue) <= len(self._page_state):
            return
        for node_id in [n for n in self._queue if not keep(n)]:
            del self._queue[node_id]

    def queue_next(self, node_id: NodeId) -> None:
        """Queue a node ahead of the rest (a split prefix of a written node)."""
        if node_id not in self._queue:
            self._queue[node_id] = None
            self._queue.move_to_end(node_id, last=False)

    def has_write_in_flight(self, node_id: NodeId) -> bool:
        return self._inflight_nodes[node_id] > 0

    def on_write_issued(
        self, operation_id: int, node_id: NodeId, host_value: torch.Tensor
    ) -> None:
        self._inflight[operation_id] = (node_id, host_value)
        self._inflight_nodes[node_id] += 1
        self.inflight_tokens += len(host_value)
        self.digest = (self.digest * 1000003 + node_id + 1) & _DIGEST_MASK

    def on_write_ack(self, operation_id: int, written_tokens: int) -> Optional[NodeId]:
        """Believe the written prefix stored; returns the written node, or
        None for a write this tracker did not issue."""
        entry = self._inflight.pop(operation_id, None)
        if entry is None:
            return None
        node_id, host_value = entry
        self._inflight_nodes[node_id] -= 1
        if not self._inflight_nodes[node_id]:
            del self._inflight_nodes[node_id]
        self.inflight_tokens -= len(host_value)
        pages = self._pages(host_value[:written_tokens])
        state = self._page_state[pages]
        host_only = state >= 0
        self.stored_host_only_tokens += self._count_tokens(host_only)
        # A page loaded back while its write was in flight is on device too.
        on_device = state == _UNTRACKED
        self._page_state[pages] = torch.where(
            host_only,
            torch.full_like(state, _STORED),
            torch.where(on_device, torch.full_like(state, _STORED_ON_DEVICE), state),
        )
        return node_id

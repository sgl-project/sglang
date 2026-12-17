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
- write ack (rank-agreed written prefix): stored, and held against the reserve
  until it leaves host or is loaded back;
- host free (any tree step result): a page still owned is unstored; the cache
  counts it lost when its owner left the tree, i.e. the page was evicted
  while host-only rather than reclaimed as a device duplicate.

A write's stored prefix is what every pool of it stored on this rank (KV and
the sidecar pools whose keys are the KV page hashes), MIN-agreed across ranks
by the ack drain. A later PP stage adopts PP0's agreed prefix; when its own
write stored less, it counts the gap instead of believing it.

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

import msgspec
import torch

from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId

# Page states below zero; a state >= 0 is the id of the host-only node that
# owns the page and has not had it stored. Every state below _UNTRACKED is in L3.
_UNTRACKED = -1  # free, also on device, or of unknown provenance
_STORED = -2  # host-only, in L3: read from it, or loaded back since its write
_STORED_ON_DEVICE = -3  # in L3 and also on device
_WRITTEN = -4  # host-only since its own write was acked: holds the reserve

# Host-pool use fraction at which the oldest host-only pages start going to L3;
# a write starts only while the written-and-still-host-only plus in-flight
# tokens are below 1 - this of the pool. Arbitrary.
WATERMARK = 0.9
# A write starts only while fewer tokens than this are in flight; it pins its
# whole node on host, so the count can pass this by less than a node. Arbitrary.
MAX_INFLIGHT_TOKENS = 65536

_DIGEST_MASK = (1 << 42) - 1
# Arbitrary; the dropped-tokens metric carries every loss as it happens.
_SUMMARY_PERIOD_S = 60.0


class ExclusiveL3Counters(msgspec.Struct):
    """One stage's cumulative outcomes of its exclusive L3 writes, in KV tokens
    except the event counts."""

    # What this stage's own writes stored, every pool included.
    written_tokens: int = 0
    # Requested but not stored by this stage's own writes.
    failed_tokens: int = 0
    # Writes whose KV pages fell short.
    kv_failures: int = 0
    # Writes whose KV pages landed but a KV-derived sidecar pool's fell short.
    sidecar_failures: int = 0
    # Host pages evicted while believed not in L3.
    dropped_unstored_tokens: int = 0
    # Writes that stored less on this stage than the rank-agreed prefix the
    # beliefs adopted (a later PP stage's own failure under PP0's verdict).
    verdict_mismatches: int = 0
    verdict_mismatch_tokens: int = 0
    # Move on reload: tokens reloaded from L3 whose L3 copy this stage removed,
    # those whose removal was dropped (the pages left host or were written
    # again first), and stored objects the removals could not drop.
    moved_tokens: int = 0
    move_cancelled_tokens: int = 0
    remove_misses: int = 0

    def summary(self, *, stage: int, moves: bool = False) -> str:
        line = (
            f"HiCache exclusive L3 stage {stage}: written {self.written_tokens}, "
            f"write failures {self.failed_tokens} (kv {self.kv_failures}, "
            f"sidecar {self.sidecar_failures}), dropped unstored "
            f"{self.dropped_unstored_tokens}, adopted-PP0-verdict mismatches "
            f"{self.verdict_mismatches} ({self.verdict_mismatch_tokens} tokens)"
        )
        if moves:
            line += (
                f", reload moves {self.moved_tokens} (cancelled "
                f"{self.move_cancelled_tokens}, remove misses {self.remove_misses})"
            )
        return line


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
        # Per host page, the number of host frees up to its last free; a holder
        # of host slots compares it with ``frees`` taken when it got them.
        self._freed_at = torch.zeros_like(self._page_state)
        self.frees = 0
        # Host-only nodes in demote order: children before their parents, the
        # oldest first.
        self._queue: OrderedDict[NodeId, None] = OrderedDict()
        self._inflight: dict[int, tuple[NodeId, torch.Tensor]] = {}
        self._inflight_nodes: Counter[NodeId] = Counter()
        self.inflight_tokens = 0
        # _WRITTEN tokens: the writes still ahead of host eviction. Pages read
        # from L3 or loaded back since their write sit later in the eviction
        # order, so holding the reserve with them would stall the writes the
        # next victims need.
        self.written_host_only_tokens = 0
        self.counters = ExclusiveL3Counters()
        self._reported = msgspec.structs.astuple(self.counters)
        self._reported_at = float("-inf")
        self.digest = 0

    def reset(self) -> None:
        self._page_state.fill_(_UNTRACKED)
        self._queue.clear()
        self._inflight.clear()
        self._inflight_nodes.clear()
        self.inflight_tokens = 0
        self.written_host_only_tokens = 0

    def _pages(self, host_indices: torch.Tensor) -> torch.Tensor:
        # Host values are whole pages, each a page_size-aligned run of slots.
        return host_indices[:: self.page_size] // self.page_size

    def _count_tokens(self, mask: torch.Tensor) -> int:
        return int(mask.sum()) * self.page_size

    def _release_written(self, state: torch.Tensor) -> None:
        self.written_host_only_tokens -= self._count_tokens(state == _WRITTEN)

    def on_demote(self, node_id: NodeId, host_value: torch.Tensor) -> None:
        pages = self._pages(host_value)
        state = self._page_state[pages]
        stored = state < _UNTRACKED
        self._page_state[pages] = torch.where(
            state == _STORED_ON_DEVICE,
            torch.full_like(state, _STORED),
            torch.where(stored, state, torch.full_like(state, node_id)),
        )
        if not bool(stored.all()):
            self._queue[node_id] = None
            self._queue.move_to_end(node_id)

    def on_load_back(self, host_indices: torch.Tensor) -> None:
        pages = self._pages(host_indices)
        state = self._page_state[pages]
        self._release_written(state)
        self._page_state[pages] = torch.where(
            state < _UNTRACKED,
            torch.full_like(state, _STORED_ON_DEVICE),
            torch.full_like(state, _UNTRACKED),
        )

    def on_prefetch_insert(self, host_indices: torch.Tensor) -> None:
        pages = self._pages(host_indices)
        self._release_written(self._page_state[pages])
        self._page_state[pages] = _STORED

    def on_free(self, host_indices: torch.Tensor) -> dict[NodeId, int]:
        """Forget freed pages; returns the unstored tokens per owning node."""
        pages = self._pages(host_indices)
        state = self._page_state[pages]
        self._release_written(state)
        self._page_state[pages] = _UNTRACKED
        self.frees += 1
        self._freed_at[pages] = self.frees
        owned = state[state >= 0]
        if owned.numel() == 0:
            return {}
        owners, counts = torch.unique(owned, return_counts=True)
        return {
            owner: count * self.page_size
            for owner, count in zip(owners.tolist(), counts.tolist())
        }

    def record_lost(self, num_tokens: int) -> None:
        self.counters.dropped_unstored_tokens += num_tokens

    def record_write_outcome(
        self, *, requested: int, kv_written: int, written: int, agreed: int
    ) -> None:
        """Count one write by what this stage stored: ``kv_written`` of its KV
        pages, ``written`` of every pool, against the ``agreed`` prefix the
        beliefs took. Beliefs stay on ``agreed`` so every stage keeps the same
        write order; a stage that holds less only counts it."""
        counters = self.counters
        counters.written_tokens += written
        counters.failed_tokens += requested - written
        counters.kv_failures += int(kv_written < requested)
        counters.sidecar_failures += int(written < kv_written)
        if written < agreed:
            counters.verdict_mismatches += 1
            counters.verdict_mismatch_tokens += agreed - written

    def take_summary(self, *, now: float) -> bool:
        """Whether a summary is due: the counters changed since the last one
        and a period has passed."""
        snapshot = msgspec.structs.astuple(self.counters)
        if snapshot == self._reported or now - self._reported_at < _SUMMARY_PERIOD_S:
            return False
        self._reported = snapshot
        self._reported_at = now
        return True

    def is_stored(self, host_value: torch.Tensor) -> bool:
        return bool((self._page_state[self._pages(host_value)] < _UNTRACKED).all())

    def freed_since(self, host_value: torch.Tensor, frees: int) -> bool:
        """Whether any page of ``host_value`` was freed after ``frees`` host
        frees (it may hold another node's page now)."""
        return bool((self._freed_at[self._pages(host_value)] > frees).any())

    def any_stored_or_writing(self, host_value: torch.Tensor) -> bool:
        """Whether any page of ``host_value`` is believed stored or is in a
        write in flight, whichever node holds it now."""
        pages = self._pages(host_value)
        state = self._page_state[pages]
        if bool((state < _UNTRACKED).any()):
            return True
        return any(
            bool(torch.isin(self._pages(written), pages).any())
            for _, written in self._inflight.values()
        )

    def wants_write(self, *, used_tokens: int) -> bool:
        return (
            bool(self._queue)
            and used_tokens >= self.start_used_tokens
            and self.inflight_tokens < self.max_inflight_tokens
            and self.written_host_only_tokens + self.inflight_tokens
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
        self.written_host_only_tokens += self._count_tokens(host_only)
        # A page loaded back while its write was in flight is on device too.
        on_device = state == _UNTRACKED
        self._page_state[pages] = torch.where(
            host_only,
            torch.full_like(state, _WRITTEN),
            torch.where(on_device, torch.full_like(state, _STORED_ON_DEVICE), state),
        )
        return node_id

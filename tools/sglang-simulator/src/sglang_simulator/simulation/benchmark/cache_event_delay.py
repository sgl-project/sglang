"""Virtual-time KV cache event propagation delay and cache-aware routing."""

from __future__ import annotations

import hashlib
import heapq
import math
import struct
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Iterable, Protocol, Sequence, Union

if TYPE_CHECKING:
    from sglang_simulator.dataset import GenericRequest

try:
    from sglang_simulator.simulation.benchmark.routing_policy import (
        Policy,
        PowerOfTwoChoicesPolicy,
        RoundRobinPolicy,
        SelectionContext,
        Worker,
    )
except ImportError:

    @dataclass
    class Worker:  # type: ignore[no-redef]
        index: int
        url: str
        active_requests: int = 0

    @dataclass(frozen=True)
    class SelectionContext:  # type: ignore[no-redef]
        request: "GenericRequest"
        prefill_url: str | None = None

    class Policy(Protocol):  # type: ignore[no-redef]
        def select(
            self, workers: Sequence[Worker], ctx: SelectionContext
        ) -> Worker | None: ...

    class RoundRobinPolicy:  # type: ignore[no-redef]
        def __init__(self):
            self._counter = 0

        def select(
            self, workers: Sequence[Worker], ctx: SelectionContext
        ) -> Worker | None:
            if not workers:
                return None
            worker = workers[self._counter % len(workers)]
            self._counter += 1
            return worker

    class PowerOfTwoChoicesPolicy:  # type: ignore[no-redef]
        def select(
            self, workers: Sequence[Worker], ctx: SelectionContext
        ) -> Worker | None:
            import random

            if not workers:
                return None
            if len(workers) == 1:
                return workers[0]
            first, second = random.sample(workers, 2)
            return first if first.active_requests <= second.active_requests else second


# Storage tier bitmask matching sgl-router/src/state/kv_events/tree.rs.
TIER_DEVICE = 1 << 0
TIER_HOST = 1 << 1
TIER_DISK = 1 << 2
TIER_EXTERNAL = 1 << 3
TIER_ALL = TIER_DEVICE | TIER_HOST | TIER_DISK | TIER_EXTERNAL

WIRE_MEDIA: dict[str, int] = {
    "GPU": TIER_DEVICE,
    "CPU_PINNED": TIER_HOST,
    "DISK": TIER_DISK,
    "EXTERNAL": TIER_EXTERNAL,
}


def _normalize_medium(medium: str | Enum | None) -> str | None:
    if medium is None:
        return None
    if isinstance(medium, Enum):
        return str(medium.value)
    return str(medium)


def tiers_for_store(medium: str | Enum | None) -> int:
    """Resolve storage tier bits for a BlockStored event."""
    normalized = _normalize_medium(medium)
    if normalized is None:
        return TIER_DEVICE
    return WIRE_MEDIA.get(normalized, 0)


def tiers_for_remove(medium: str | Enum | None) -> int:
    """Resolve storage tier bits for a BlockRemoved event."""
    normalized = _normalize_medium(medium)
    if normalized is None:
        return TIER_ALL
    return WIRE_MEDIA.get(normalized, TIER_ALL)


def _validate_non_negative_finite(value: float, name: str) -> float:
    scalar = float(value)
    if not math.isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    return scalar


def _sha256_to_i64(digest: bytes) -> int:
    return int.from_bytes(digest[:8], "big", signed=True)


def compute_block_hashes(
    token_ids: Sequence[int],
    block_size: int,
    *,
    cache_salt: str | None = None,
    lora_name: str | None = None,
) -> tuple[int, ...]:
    """Compute chained SHA-256 i64 block hashes matching sgl-router's hash.rs."""
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size!r}")
    if not token_ids:
        return ()

    prior: bytes | None = None
    if cache_salt is not None:
        prior = hashlib.sha256(
            b"sglang-cache-salt-v1\0" + cache_salt.encode("utf-8")
        ).digest()

    hashes: list[int] = []
    n = len(token_ids)
    for start in range(0, n, block_size):
        chunk = token_ids[start : min(start + block_size, n)]
        hasher = hashlib.sha256()
        if prior is not None:
            hasher.update(prior)
        hasher.update(struct.pack(f"<{len(chunk)}I", *(int(t) & 0xFFFFFFFF for t in chunk)))
        digest = hasher.digest()
        hashes.append(_sha256_to_i64(digest))
        prior = digest

    if lora_name is not None:
        seed = hashlib.sha256(
            b"sglang-kv-event-lora-v1\0" + lora_name.encode("utf-8")
        ).digest()
        hashes = [
            _sha256_to_i64(
                hashlib.sha256(seed + h.to_bytes(8, "big", signed=True)).digest()
            )
            for h in hashes
        ]
    return tuple(hashes)


@dataclass(frozen=True)
class CacheInsertEvent:
    """Worker KV cache block insertion event (BlockStored equivalent)."""

    worker_url: str
    block_hashes: tuple[int, ...] = ()
    parent_block_hash: int | None = None
    dp_rank: int = 0
    medium: str | None = None
    token_ids: tuple[int, ...] = ()
    block_size: int | None = None
    cache_salt: str | None = None
    lora_name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_hashes", tuple(int(h) for h in self.block_hashes))
        object.__setattr__(self, "token_ids", tuple(int(t) for t in self.token_ids))
        object.__setattr__(self, "medium", _normalize_medium(self.medium))

    @classmethod
    def from_tokens(
        cls,
        worker_url: str,
        token_ids: Sequence[int],
        block_size: int,
        *,
        parent_block_hash: int | None = None,
        dp_rank: int = 0,
        medium: str | None = None,
        cache_salt: str | None = None,
        lora_name: str | None = None,
    ) -> "CacheInsertEvent":
        hashes = compute_block_hashes(
            token_ids,
            block_size,
            cache_salt=cache_salt,
            lora_name=lora_name,
        )
        return cls(
            worker_url=worker_url,
            block_hashes=hashes,
            parent_block_hash=parent_block_hash,
            dp_rank=dp_rank,
            medium=medium,
            token_ids=tuple(token_ids),
            block_size=block_size,
            cache_salt=cache_salt,
            lora_name=lora_name,
        )


@dataclass(frozen=True)
class CacheRemoveEvent:
    """Worker KV cache block removal event (BlockRemoved equivalent)."""

    worker_url: str
    block_hashes: tuple[int, ...]
    dp_rank: int = 0
    medium: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "block_hashes", tuple(int(h) for h in self.block_hashes))
        object.__setattr__(self, "medium", _normalize_medium(self.medium))


@dataclass(frozen=True)
class CacheClearEvent:
    """Worker KV cache full clear event (AllBlocksCleared equivalent)."""

    worker_url: str
    dp_rank: int | None = 0


CacheEvent = Union[CacheInsertEvent, CacheRemoveEvent, CacheClearEvent]


@dataclass(frozen=True)
class DelayedCacheEvent:
    """Timestamped worker cache event scheduled for virtual-time delivery."""

    emitted_at: float
    deliver_at: float
    sequence: int
    event: CacheEvent


def from_srt_event(
    worker_url: str,
    event: Any,
    *,
    dp_rank: int = 0,
) -> CacheEvent:
    """Convert an SGLang SRT KVCacheEvent into a simulator CacheEvent."""
    cls_name = type(event).__name__
    if cls_name == "BlockStored":
        raw_tokens = getattr(event, "token_ids", ()) or ()
        flat_tokens: list[int] = []
        for item in raw_tokens:
            if isinstance(item, (tuple, list)):
                if item:
                    flat_tokens.append(int(item[0]))
            else:
                flat_tokens.append(int(item))
        return CacheInsertEvent(
            worker_url=worker_url,
            block_hashes=tuple(int(h) for h in getattr(event, "block_hashes", ())),
            parent_block_hash=getattr(event, "parent_block_hash", None),
            dp_rank=dp_rank,
            medium=_normalize_medium(getattr(event, "medium", None)),
            token_ids=tuple(flat_tokens),
            block_size=getattr(event, "block_size", None),
            cache_salt=getattr(event, "cache_salt", None),
            lora_name=getattr(event, "lora_name", None),
        )
    if cls_name == "BlockRemoved":
        return CacheRemoveEvent(
            worker_url=worker_url,
            block_hashes=tuple(int(h) for h in getattr(event, "block_hashes", ())),
            dp_rank=dp_rank,
            medium=_normalize_medium(getattr(event, "medium", None)),
        )
    if cls_name == "AllBlocksCleared":
        return CacheClearEvent(worker_url=worker_url, dp_rank=dp_rank)
    raise TypeError(f"Unsupported KV cache event type: {cls_name!r}")


def capture_srt_events(
    worker_url: str,
    events: Iterable[Any],
    *,
    dp_rank: int = 0,
) -> list[CacheEvent]:
    """Convert an iterable of SGLang SRT KV cache events into CacheEvents."""
    return [from_srt_event(worker_url, event, dp_rank=dp_rank) for event in events]


class VirtualTimeCacheEventQueue:
    """Deterministic virtual-time delay queue for worker KV cache events.

    Events emitted at ``emitted_at`` become visible to consumers at
    ``deliver_at = emitted_at + delay_s``. Equal-deadline events are released in
    strict FIFO enqueue order via a monotonic sequence tie-breaker.
    """

    def __init__(self, propagation_delay_s: float = 0.0) -> None:
        self._propagation_delay_s = _validate_non_negative_finite(
            propagation_delay_s, "propagation_delay_s"
        )
        self._heap: list[tuple[float, int, DelayedCacheEvent]] = []
        self._next_sequence: int = 0
        self._delivery_frontier: float = 0.0
        self._emitted_count: int = 0
        self._delivered_count: int = 0

    @property
    def propagation_delay_s(self) -> float:
        return self._propagation_delay_s

    @property
    def delivery_frontier(self) -> float:
        return self._delivery_frontier

    @property
    def pending_count(self) -> int:
        return len(self._heap)

    @property
    def emitted_count(self) -> int:
        return self._emitted_count

    @property
    def delivered_count(self) -> int:
        return self._delivered_count

    @property
    def next_delivery_time(self) -> float | None:
        return self._heap[0][0] if self._heap else None

    def enqueue(
        self,
        event: CacheEvent,
        *,
        emitted_at: float,
        delay_s: float | None = None,
    ) -> DelayedCacheEvent:
        """Schedule a cache event emitted at ``emitted_at`` for delayed delivery."""
        emitted = _validate_non_negative_finite(emitted_at, "emitted_at")
        if emitted < self._delivery_frontier:
            raise ValueError(
                f"Cannot enqueue cache event emitted_at={emitted} behind "
                f"delivery frontier={self._delivery_frontier}"
            )
        delay = (
            self._propagation_delay_s
            if delay_s is None
            else _validate_non_negative_finite(delay_s, "delay_s")
        )
        deliver_at = emitted + delay
        seq = self._next_sequence
        self._next_sequence += 1
        record = DelayedCacheEvent(
            emitted_at=emitted,
            deliver_at=deliver_at,
            sequence=seq,
            event=event,
        )
        heapq.heappush(self._heap, (deliver_at, seq, record))
        self._emitted_count += 1
        return record

    def drain_until(self, virtual_time: float) -> list[DelayedCacheEvent]:
        """Deliver all queued events whose deadline is at or before ``virtual_time``."""
        now = _validate_non_negative_finite(virtual_time, "virtual_time")
        if now < self._delivery_frontier:
            raise ValueError(
                f"Cannot advance delivery frontier backwards from "
                f"{self._delivery_frontier} to {now}"
            )
        delivered: list[DelayedCacheEvent] = []
        while self._heap:
            deliver_at = self._heap[0][0]
            if deliver_at > now and not math.isclose(
                deliver_at, now, rel_tol=1e-12, abs_tol=0.0
            ):
                break
            _, _, record = heapq.heappop(self._heap)
            delivered.append(record)
        self._delivery_frontier = now
        self._delivered_count += len(delivered)
        return delivered

    def reset(self, *, propagation_delay_s: float | None = None) -> None:
        """Clear queued events and reset the delivery frontier and counters."""
        if propagation_delay_s is not None:
            self._propagation_delay_s = _validate_non_negative_finite(
                propagation_delay_s, "propagation_delay_s"
            )
        self._heap.clear()
        self._next_sequence = 0
        self._delivery_frontier = 0.0
        self._emitted_count = 0
        self._delivered_count = 0


class _TreeNode:
    __slots__ = ("node_id", "block_hash", "parent", "children", "workers")

    def __init__(
        self,
        node_id: int,
        block_hash: int,
        parent: "_TreeNode | None",
    ) -> None:
        self.node_id = node_id
        self.block_hash = block_hash
        self.parent = parent
        self.children: dict[int, _TreeNode] = {}
        self.workers: dict[tuple[str, int], int] = {}


class PrefixHashTree:
    """Hash-keyed radix tree matching sgl-router's HashTree event semantics."""

    def __init__(self) -> None:
        self._root = _TreeNode(0, 0, None)
        self._by_hash: dict[int, set[_TreeNode]] = {}
        self._next_id = 1

    @property
    def node_count(self) -> int:
        return sum(len(nodes) for nodes in self._by_hash.values())

    @property
    def reverse_index_size(self) -> int:
        return len(self._by_hash)

    def reset(self) -> None:
        self._root.children.clear()
        self._by_hash.clear()
        self._next_id = 1

    def _resolve_parent(
        self, worker_key: tuple[str, int], parent_hash: int | None
    ) -> _TreeNode:
        if parent_hash is None:
            return self._root
        candidates = self._by_hash.get(parent_hash)
        if not candidates:
            return self._root
        for node in candidates:
            if worker_key in node.workers:
                return node
        return self._root

    def _child_or_create(self, parent: _TreeNode, block_hash: int) -> _TreeNode:
        existing = parent.children.get(block_hash)
        if existing is not None:
            return existing
        node = _TreeNode(self._next_id, block_hash, parent)
        self._next_id += 1
        parent.children[block_hash] = node
        self._by_hash.setdefault(block_hash, set()).add(node)
        return node

    def _prune_cascade(self, node: _TreeNode) -> None:
        cursor: _TreeNode | None = node
        while cursor is not None and cursor is not self._root:
            if cursor.workers or cursor.children:
                return
            parent = cursor.parent
            if parent is not None:
                parent.children.pop(cursor.block_hash, None)
            bucket = self._by_hash.get(cursor.block_hash)
            if bucket is not None:
                bucket.discard(cursor)
                if not bucket:
                    self._by_hash.pop(cursor.block_hash, None)
            cursor.parent = None
            cursor = parent

    def insert(
        self,
        worker_url: str,
        parent_hash: int | None,
        block_hashes: Sequence[int],
        *,
        dp_rank: int = 0,
        tiers: int = TIER_DEVICE,
    ) -> None:
        if not block_hashes or tiers == 0:
            return
        worker_key = (worker_url, dp_rank)
        current = self._resolve_parent(worker_key, parent_hash)
        for block_hash in block_hashes:
            child = self._child_or_create(current, int(block_hash))
            child.workers[worker_key] = child.workers.get(worker_key, 0) | tiers
            current = child

    def remove(
        self,
        worker_url: str,
        block_hashes: Sequence[int],
        *,
        dp_rank: int = 0,
        tiers: int = TIER_ALL,
    ) -> None:
        if not block_hashes or tiers == 0:
            return
        worker_key = (worker_url, dp_rank)
        targets: list[_TreeNode] = []
        for block_hash in block_hashes:
            bucket = self._by_hash.get(int(block_hash))
            if bucket:
                targets.extend(bucket)
        for node in targets:
            # Skip nodes already pruned by an earlier cascade in this batch.
            if node.parent is None:
                continue
            held = node.workers.get(worker_key)
            if held is None:
                continue
            remaining = held & ~tiers
            if remaining:
                node.workers[worker_key] = remaining
            else:
                del node.workers[worker_key]
            if not node.workers and not node.children:
                self._prune_cascade(node)

    def clear_worker(
        self, worker_url: str, *, dp_rank: int | None = None
    ) -> None:
        all_nodes = [
            node for bucket in self._by_hash.values() for node in bucket
        ]
        prune_candidates: list[_TreeNode] = []
        for node in all_nodes:
            if dp_rank is None:
                keys = [k for k in node.workers if k[0] == worker_url]
            else:
                key = (worker_url, dp_rank)
                keys = [key] if key in node.workers else []
            if not keys:
                continue
            for key in keys:
                del node.workers[key]
            if not node.workers and not node.children:
                prune_candidates.append(node)
        for node in prune_candidates:
            if node.parent is not None:
                self._prune_cascade(node)

    def apply_event(self, event: CacheEvent) -> None:
        if isinstance(event, CacheInsertEvent):
            hashes = event.block_hashes
            if not hashes and event.token_ids and event.block_size:
                hashes = compute_block_hashes(
                    event.token_ids,
                    event.block_size,
                    cache_salt=event.cache_salt,
                    lora_name=event.lora_name,
                )
            self.insert(
                event.worker_url,
                event.parent_block_hash,
                hashes,
                dp_rank=event.dp_rank,
                tiers=tiers_for_store(event.medium),
            )
        elif isinstance(event, CacheRemoveEvent):
            self.remove(
                event.worker_url,
                event.block_hashes,
                dp_rank=event.dp_rank,
                tiers=tiers_for_remove(event.medium),
            )
        elif isinstance(event, CacheClearEvent):
            self.clear_worker(event.worker_url, dp_rank=event.dp_rank)
        else:
            raise TypeError(f"Unsupported cache event: {type(event).__name__}")

    def _descend_prefix_depths(
        self,
        start: _TreeNode,
        block_hashes: Sequence[int],
    ) -> dict[tuple[str, int], int]:
        depths: dict[tuple[str, int], int] = {}
        alive: list[tuple[str, int]] = []
        current = start
        reached = 0
        for block_hash in block_hashes:
            child = current.children.get(int(block_hash))
            if child is None:
                break
            current = child
            reached += 1
            if reached == 1:
                alive = list(child.workers.keys())
            else:
                still: list[tuple[str, int]] = []
                for worker_key in alive:
                    if worker_key in child.workers:
                        still.append(worker_key)
                    else:
                        depths[worker_key] = reached - 1
                alive = still
            if not alive:
                break
        for worker_key in alive:
            depths[worker_key] = reached
        return depths

    def prefix_depths(
        self,
        block_hashes: Sequence[int],
        *,
        parent_hash: int | None = None,
    ) -> dict[tuple[str, int], int]:
        """Contiguous matched block depth for each (worker_url, dp_rank)."""
        if not block_hashes:
            return {}
        start = self._root
        if parent_hash is not None:
            candidates = self._by_hash.get(parent_hash)
            if candidates and len(candidates) == 1:
                start = next(iter(candidates))

        depths = self._descend_prefix_depths(start, block_hashes)
        if parent_hash is not None or any(
            depth == len(block_hashes) for depth in depths.values()
        ):
            return depths

        # Re-anchor on orphaned chain roots past an unannounced prefix, matching
        # HashTree::prefix_depths in sgl-router/src/state/kv_events/tree.rs.
        for skip in range(1, len(block_hashes)):
            anchor = int(block_hashes[skip])
            if anchor not in self._root.children:
                continue
            found = self._descend_prefix_depths(self._root, block_hashes[skip:])
            for worker_key, depth in found.items():
                total = depth + skip
                prev = depths.get(worker_key, 0)
                if total > prev:
                    depths[worker_key] = total
        return depths

    def worker_depths(
        self,
        worker_urls: Sequence[str],
        block_hashes: Sequence[int],
        *,
        parent_hash: int | None = None,
    ) -> dict[str, int]:
        """Deepest contiguous matched block depth per worker URL across DP ranks."""
        raw = self.prefix_depths(block_hashes, parent_hash=parent_hash)
        url_set = set(worker_urls)
        collapsed: dict[str, int] = {}
        for (url, _), depth in raw.items():
            if url in url_set and depth > collapsed.get(url, 0):
                collapsed[url] = depth
        return collapsed


class DelayedCacheRouterIndex:
    """Router-side prefix cache index fed through a virtual-time delay queue."""

    def __init__(
        self,
        propagation_delay_s: float = 0.0,
        *,
        block_size: int = 16,
    ) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size!r}")
        self.block_size = block_size
        self.queue = VirtualTimeCacheEventQueue(propagation_delay_s)
        self.tree = PrefixHashTree()

    @property
    def propagation_delay_s(self) -> float:
        return self.queue.propagation_delay_s

    @property
    def delivery_frontier(self) -> float:
        return self.queue.delivery_frontier

    def emit(
        self,
        event: CacheEvent,
        *,
        emitted_at: float,
        delay_s: float | None = None,
    ) -> DelayedCacheEvent:
        return self.queue.enqueue(event, emitted_at=emitted_at, delay_s=delay_s)

    def emit_srt_events(
        self,
        worker_url: str,
        events: Iterable[Any],
        *,
        emitted_at: float,
        dp_rank: int = 0,
        delay_s: float | None = None,
    ) -> list[DelayedCacheEvent]:
        records: list[DelayedCacheEvent] = []
        for cache_event in capture_srt_events(worker_url, events, dp_rank=dp_rank):
            records.append(
                self.emit(cache_event, emitted_at=emitted_at, delay_s=delay_s)
            )
        return records

    def advance_to(self, virtual_time: float) -> list[DelayedCacheEvent]:
        """Deliver due events up to ``virtual_time`` into the router radix tree."""
        delivered = self.queue.drain_until(virtual_time)
        for record in delivered:
            self.tree.apply_event(record.event)
        return delivered

    def match_depths(
        self,
        worker_urls: Sequence[str],
        token_ids: Sequence[int],
        *,
        block_size: int | None = None,
        cache_salt: str | None = None,
        lora_name: str | None = None,
        now: float | None = None,
    ) -> dict[str, int]:
        if now is not None:
            self.advance_to(now)
        effective_block_size = self.block_size if block_size is None else block_size
        hashes = compute_block_hashes(
            token_ids,
            effective_block_size,
            cache_salt=cache_salt,
            lora_name=lora_name,
        )
        if not hashes:
            return {}
        return self.tree.worker_depths(worker_urls, hashes)

    def reset(self, *, propagation_delay_s: float | None = None) -> None:
        self.queue.reset(propagation_delay_s=propagation_delay_s)
        self.tree.reset()


class CacheAwarePolicy:
    """Cache-aware worker selection policy consuming delayed router KV events.

    Implements the ``Policy.select(workers, ctx)`` contract from
    ``routing_policy.py``.
    """

    def __init__(
        self,
        index: DelayedCacheRouterIndex,
        *,
        block_size: int | None = None,
        min_matched_tokens: int = 1,
        min_match_ratio: float = 0.0,
        worker_queue_limit: int | None = None,
        pressure_abs_threshold_requests: int | None = None,
        fallback_policy: Policy | None = None,
    ) -> None:
        if min_matched_tokens < 0:
            raise ValueError("min_matched_tokens must be >= 0")
        if not math.isfinite(min_match_ratio) or not (0.0 <= min_match_ratio <= 1.0):
            raise ValueError("min_match_ratio must be in [0.0, 1.0]")
        if worker_queue_limit is not None and worker_queue_limit < 1:
            raise ValueError("worker_queue_limit must be >= 1")
        if (
            pressure_abs_threshold_requests is not None
            and pressure_abs_threshold_requests < 0
        ):
            raise ValueError("pressure_abs_threshold_requests must be >= 0")
        self.index = index
        self.block_size = index.block_size if block_size is None else block_size
        if self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size!r}")
        self.min_matched_tokens = min_matched_tokens
        self.min_match_ratio = min_match_ratio
        self.worker_queue_limit = worker_queue_limit
        self.pressure_abs_threshold_requests = pressure_abs_threshold_requests
        self._fallback_policy = (
            fallback_policy if fallback_policy is not None else PowerOfTwoChoicesPolicy()
        )

    def _passes_cache_gate(self, input_tokens: int, matched_tokens: int) -> bool:
        if input_tokens <= 0 or matched_tokens <= 0:
            return False
        if matched_tokens < self.min_matched_tokens:
            return False
        return (matched_tokens / input_tokens) >= self.min_match_ratio

    def _select_with_current_tree(
        self, workers: Sequence[Worker], ctx: SelectionContext
    ) -> Worker | None:
        if not workers:
            return None
        request = getattr(ctx, "request", None)
        token_ids = getattr(request, "token_ids", None) if request is not None else None
        if not token_ids:
            return self._fallback_policy.select(workers, ctx)

        custom_params = getattr(request, "custom_params", None) or {}
        depths = self.index.match_depths(
            [w.url for w in workers],
            token_ids,
            block_size=self.block_size,
            cache_salt=custom_params.get("cache_salt"),
            lora_name=custom_params.get("lora_name"),
        )
        input_tokens = len(token_ids)
        min_active = min(w.active_requests for w in workers)
        candidates: list[tuple[int, Worker]] = []
        for worker in workers:
            matched_blocks = depths.get(worker.url, 0)
            if matched_blocks <= 0:
                continue
            matched_tokens = min(matched_blocks * self.block_size, input_tokens)
            if not self._passes_cache_gate(input_tokens, matched_tokens):
                continue
            if (
                self.worker_queue_limit is not None
                and worker.active_requests >= self.worker_queue_limit
            ):
                continue
            if (
                self.pressure_abs_threshold_requests is not None
                and worker.active_requests - min_active
                >= self.pressure_abs_threshold_requests
            ):
                continue
            candidates.append((matched_tokens, worker))

        if not candidates:
            return self._fallback_policy.select(workers, ctx)

        _, selected = max(
            candidates,
            key=lambda item: (
                item[0],
                -item[1].active_requests,
                -item[1].index,
            ),
        )
        return selected

    def select(
        self, workers: Sequence[Worker], ctx: SelectionContext
    ) -> Worker | None:
        if not workers:
            return None
        explicit_now = getattr(ctx, "current_time", None)
        if explicit_now is not None:
            self.index.advance_to(float(explicit_now))
        else:
            request = getattr(ctx, "request", None)
            custom_params = getattr(request, "custom_params", None) or {}
            created_time = custom_params.get("created_time")
            if created_time is not None:
                arrival = _validate_non_negative_finite(created_time, "created_time")
                if arrival > self.index.delivery_frontier:
                    self.index.advance_to(arrival)
        return self._select_with_current_tree(workers, ctx)

    def select_at(
        self, workers: Sequence[Worker], ctx: SelectionContext, *, now: float
    ) -> Worker | None:
        """Advance the delayed router index to ``now`` and select a worker."""
        self.index.advance_to(now)
        return self._select_with_current_tree(workers, ctx)


class WorkerCacheEventBridge:
    """Capture timestamped SRT prefix-cache events into a DelayedCacheRouterIndex."""

    def __init__(
        self,
        index: DelayedCacheRouterIndex,
        *,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.index = index
        if clock_fn is None:
            from sglang_simulator.simulation.manager import StateManager

            self._clock_fn = StateManager.get_global_clock
        else:
            self._clock_fn = clock_fn

    def drain_worker_events(
        self,
        worker_url: str,
        tree_cache: Any,
        *,
        emitted_at: float | None = None,
        dp_rank: int = 0,
        delay_s: float | None = None,
    ) -> list[DelayedCacheEvent]:
        """Drain pending events from ``tree_cache.take_events()`` into the delay queue."""
        take_events = getattr(tree_cache, "take_events", None)
        if take_events is None:
            return []
        events = take_events()
        if not events:
            return []
        ts = self._clock_fn() if emitted_at is None else emitted_at
        return self.index.emit_srt_events(
            worker_url,
            events,
            emitted_at=ts,
            dp_rank=dp_rank,
            delay_s=delay_s,
        )

    def attach_radix_cache(
        self,
        worker_url: str,
        tree_cache: Any,
        *,
        dp_rank: int = 0,
        delay_s: float | None = None,
    ) -> None:
        """Attach a sink to a simulated UnifiedRadixCache / RadixCache instance."""

        def _sink(cache_obj: Any) -> None:
            self.drain_worker_events(
                worker_url,
                cache_obj,
                dp_rank=dp_rank,
                delay_s=delay_s,
            )

        tree_cache._sim_cache_event_sink = _sink

    @staticmethod
    def detach_radix_cache(tree_cache: Any) -> None:
        if hasattr(tree_cache, "_sim_cache_event_sink"):
            delattr(tree_cache, "_sim_cache_event_sink")


__all__ = [
    "CacheAwarePolicy",
    "CacheClearEvent",
    "CacheEvent",
    "CacheInsertEvent",
    "CacheRemoveEvent",
    "DelayedCacheEvent",
    "DelayedCacheRouterIndex",
    "Policy",
    "PowerOfTwoChoicesPolicy",
    "PrefixHashTree",
    "RoundRobinPolicy",
    "SelectionContext",
    "TIER_ALL",
    "TIER_DEVICE",
    "TIER_DISK",
    "TIER_EXTERNAL",
    "TIER_HOST",
    "VirtualTimeCacheEventQueue",
    "WIRE_MEDIA",
    "Worker",
    "WorkerCacheEventBridge",
    "capture_srt_events",
    "compute_block_hashes",
    "from_srt_event",
    "tiers_for_remove",
    "tiers_for_store",
]

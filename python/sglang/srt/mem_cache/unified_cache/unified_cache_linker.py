"""Direct L3 support for :class:`UnifiedRadixCache`.

Links the cache's device pools straight to an external KV store, with no host
tier in between. The transport contract and tree-side wrapper live here, while
each backend owns its device-pool layout and physical I/O.

* :class:`UnifiedCacheLinker` -- the transport interface a backend implements.
* :class:`UnifiedCacheLinkerWrapper` -- the tree-side flow that drives it. The
  cache owns one as a plain attribute, keeping the whole external-cache path out
  of the main tree file.

The tree only needs a handful of guarded hooks:

* ``match_prefix``      -> :meth:`UnifiedCacheLinkerWrapper.match`
* ``_prefetch_kvcache`` -> full-layer device prefetch before admission
* ``init_load_back``    -> :meth:`UnifiedCacheLinkerWrapper.load_back`
* ``check_hicache_events`` -> full-layer prefetch publication before admission
* ``BackupKV`` actions  -> :meth:`UnifiedCacheLinkerWrapper.offload_nodes`

A layer-wise load lands in device slots private to the loading request and joins the tree
only when that request inserts it like any computed KV. A failed load therefore
reaches nothing but its own requests, which the scheduler aborts.
Prefetch publishes complete KV before admission and recomputes failed reads.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.managers.load_snapshot import PrefetchLoadStats
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    EvictParams,
    InsertParams,
    MatchResult,
)
from sglang.srt.mem_cache.capacity import shares_memory
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.prefill_match import PrefixMatchMode
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    FullComponent,
    LinkerTransferPhase,
    MambaComponent,
    TreeComponent,
)
from sglang.srt.mem_cache.unified_cache.linker_config import (
    validate_write_back_headroom_ratio,
    validate_write_through_threshold,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)
device_module = get_device_module()

# Legal terminal pages for a single source, or (covered, terminal) rows per source.
PrefetchLookupResult = list[int] | tuple[list[int], ...]
PrefetchSubmitFn = Callable[[list[PoolTransfer]], Future[bool] | None]

# The token and state components the linker stores, besides the tree's window
# slots (which it finds by family, whatever ids the tree gives them).
_EXTERNAL_LINKER_SUPPORTED_COMPONENTS = frozenset(
    {
        ComponentType.FULL,
        ComponentType.MAMBA,
    }
)


class LayerWiseLoadCounter:
    """CPU completion counter compatible with KV pools' layer wait hook.

    A failed layer does not raise into the forward that waits on it: the
    forward runs on whatever the slots hold, and :meth:`finish` reports the
    failure afterwards so the scheduler can abort the loading requests before
    their output is used.
    """

    def __init__(
        self,
        num_layers: int,
        on_layer_ready: Optional[Callable[[int, int], None]] = None,
    ):
        self.num_layers = num_layers
        self.on_layer_ready = on_layer_ready
        self.producer_index = -1
        self.consumer_index = -1
        self.futures: dict[int, list[Future]] = {}
        # Seconds the consumer spent blocked on unfinished layers, per batch.
        self.blocked_seconds: dict[int, float] = {}

    def update_producer(self) -> int:
        self.producer_index += 1
        self.futures[self.producer_index] = [Future() for _ in range(self.num_layers)]
        return self.producer_index

    def set_consumer(self, index: int) -> None:
        self.consumer_index = index

    def complete(self, index: int, layer: int) -> None:
        self.futures[index][layer].set_result(None)

    def fail(self, index: int, error: BaseException) -> None:
        for future in self.futures.get(index, ()):
            if not future.done():
                future.set_exception(error)

    def wait_until(self, threshold: int) -> None:
        index = self.consumer_index
        futures = self.futures.get(index)
        if futures is None:
            return
        # Blocks until the layer resolves; a failure is reported by finish().
        future = futures[threshold]
        if future.done():
            future.exception()
        else:
            start = time.perf_counter()
            future.exception()
            self.blocked_seconds[index] = (
                self.blocked_seconds.get(index, 0.0) + time.perf_counter() - start
            )
        # Runs on failure too: an MLA dedup source must still issue the layer
        # broadcast its peers are waiting for.
        if self.on_layer_ready is not None:
            self.on_layer_ready(index, threshold)

    def finish(self, index: int) -> bool:
        """Wait for every layer of batch ``index``; True when all of them landed."""
        futures = self.futures.get(index)
        if futures is None:
            return True
        # Wait before dropping the entry: the load thread still completes the
        # layers the forward never waited on through it.
        landed = all(future.exception() is None for future in futures)
        del self.futures[index]
        return landed

    def pop_blocked_seconds(self, index: int) -> float:
        """Seconds the consumer of batch ``index`` waited on unfinished layers."""
        return self.blocked_seconds.pop(index, 0.0)

    def reset(self) -> None:
        self.producer_index = -1
        self.consumer_index = -1
        self.futures.clear()
        self.blocked_seconds.clear()


class OffsetLayerCounter:
    """Layer wait hook for a pool whose layer ``i`` rides transfer layer ``offset + i``."""

    def __init__(self, counter: object, offset: int):
        self.counter = counter
        self.offset = offset

    def wait_until(self, threshold: int) -> None:
        self.counter.wait_until(self.offset + threshold)


class TransferReady(NamedTuple):
    """What a transfer waits on: the page indices, then the forward using the pages."""

    indices_ready: torch.cuda.Event
    # None when the current stream is the only one using the pages.
    forward_done: Optional[torch.cuda.Event] = None

    def synchronize_indices(self) -> None:
        """Wait only until the page indices exist; the pages may still be in use."""
        self.indices_ready.synchronize()

    def synchronize(self) -> None:
        self.indices_ready.synchronize()
        if self.forward_done is not None:
            self.forward_done.synchronize()

    def is_done(self) -> bool:
        if not self.indices_ready.query():
            return False
        return self.forward_done is None or self.forward_done.query()

    def wait(self, stream: torch.cuda.Stream) -> None:
        stream.wait_event(self.indices_ready)
        if self.forward_done is not None:
            stream.wait_event(self.forward_done)


class LookupCoverage(NamedTuple):
    """1-based page availability for tiered or mixed-source prefetch."""

    # Pages where every ALL_PAGES pool (e.g. Full KV, indexer) exists in this tier.
    available_pages: list[int]
    # Subset of available_pages where every TRAILING_PAGES pool (e.g. Mamba, SWA)
    # also ends cleanly, so a restore may legally stop at that page.
    valid_end_pages: list[int]


class UncertainCopyError(RuntimeError):
    """Raised when a device copy failed without proving the GPU transfer drained."""


class UnifiedCacheLinker(ABC):
    """External KV store reached directly from the device pools.

    Out-of-tree linkers are constructed per worker as
    ``Linker(server_args, params, components=..., extra_config=..., forward_stream=...)``.
    Store ``forward_stream`` and use ``record_transfer_ready()`` to gate loads
    and offloads. ``layer_done_counter`` provides ``set_consumer(index)`` and
    ``wait_until(layer)``. Report completion only after device copies finish.
    """

    layer_done_counter: object
    pools: dict[PoolName, object]
    load_mode = "layer_wise"
    supported_load_modes: tuple[str, ...] = ("layer_wise", "prefetch")
    total_prefetch_tokens = 0
    total_prefetch_busy_us = 0
    total_prefetch_reqs = 0
    prefetch_policy = "timeout"
    prefetch_async_lookup = False
    prefetch_lookahead = 0
    write_policy = "write_through"
    write_through_threshold = 1
    write_back_headroom_ratio = 0.08
    # True: every offload chain is followed by touch_prefix with its whole prefix.
    wants_prefix_touch = False
    publishes_inserted_kv = False
    supports_peer_hint = False
    supernode_domain: Optional[str] = None
    # None when the current stream is the only one using the pages.
    forward_stream: Optional[torch.cuda.Stream] = None

    def record_transfer_ready(self) -> TransferReady:
        """Record what a transfer waits on before it touches device pages.

        The current stream computed the page indices; under read-done the
        forward in flight may still use those pages, including freed ones.
        """
        indices_ready = device_module.Event()
        indices_ready.record()
        if self.forward_stream is None:
            return TransferReady(indices_ready)
        forward_done = device_module.Event()
        forward_done.record(self.forward_stream)
        return TransferReady(indices_ready, forward_done)

    def draft_layer_counter(self) -> OffsetLayerCounter:
        """Layer wait hook for the sidecar draft pool.

        The offset comes from the DRAFT entry's transfer layers, so the wait
        follows wherever the pool assembler placed the draft bytes.
        """
        return OffsetLayerCounter(
            self.layer_done_counter, min(self.pools[PoolName.DRAFT].layer_mapping)
        )

    def publish_generation(self) -> int | None:
        """Return a monotonic catalog publication generation, if tracked."""
        return None

    @contextmanager
    def unpublishing_evicted_keys(self, keys: list[str], max_gen: int | None = None):
        """Hook wrapping the device free of evicted keys.

        Linkers that publish inserted KV may use it to drop their catalog
        entries before the free runs, keeping the free off the host-copy path.
        """
        yield

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Read all layers; the future completes after all device writes stop."""
        return None

    def prefetch_direct(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Read all layers directly from storage, bypassing peer fanout."""
        return self.prefetch(transfers)

    def select_prefetch_path(
        self,
        result: PrefetchLookupResult,
        num_pages: int,
        prefetch_size: Callable[[PoolName], int],
        reduce: Callable,
    ) -> tuple[int, PrefetchSubmitFn] | None:
        """Choose a restorable prefix and submitter across TP ranks before allocation.

        Return ``None`` to use the standard single-source path, or ``(pages, submit)``
        where ``pages == 0`` skips prefetch.

        Contract for overrides:
        - Even when ``submit_lookup()`` normally returns a tuple, ``result`` falls
          back to ``[]`` on single-rank lookup errors, cancellation, or discard.
        - Overrides must still participate unconditionally in ``reduce`` (e.g. with
          an all-zero mask) when ``result == []`` instead of returning early.
        - Do not acquire leases or resources that rely on ``submit`` being called;
          the wrapper may still reject the returned plan (e.g. ``bidir_prefix_len``)
          without invoking ``submit``.
        """
        return None

    def publish_inserted_kv(self, transfers: list[PoolTransfer]) -> Future[None] | None:
        """Publish tree-owned GPU rows for peer sharing."""
        return None

    def submit_lookup(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        peer_hint: Optional[str] = None,
    ) -> Future[PrefetchLookupResult] | None:
        """Submit a non-blocking lookup."""
        logger.warning_once(
            "External linker %s.%s is using the default submit_lookup() "
            "implementation, which calls synchronous lookup(). Override "
            "submit_lookup() to implement actual asynchronous lookup.",
            type(self).__module__,
            type(self).__name__,
        )
        future = Future()
        future.set_result(self.lookup(rid, transfers))
        return future

    def pinned_slots(self, pool: PoolName) -> int:
        """Resident source slots currently protected by external readers.

        Excludes already-evicted deferred slots. May still overlap with
        tree-locked (``lock_ref > 0``) slots, so subtracting it from
        ``mamba_evictable_size`` yields a conservative lower bound.
        """
        return 0

    @abstractmethod
    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable.

        A length is included only when *all* pools satisfy their hit policy at
        that exact boundary (contiguous prefix pools, plus each trailing-window
        pool's window ending there). Trailing-window state (SWA / compress
        state) only exists at offloaded node boundaries, so the set is sparse
        and generally non-contiguous -- returning just the local maximum would
        let the tree pick a length that is invalid on another rank.

        Local to this rank; the tree intersects the sets across ranks.
        """

    supports_batched_lookup: bool = False
    # All ranks of an attention group query the same keys, so one rank's
    # lookup answers for the group.
    uniform_attn_keys: bool = False

    def lookup_many(
        self, requests: Sequence[tuple[str, list[PoolTransfer]]]
    ) -> list[list[int]]:
        return [self.lookup(rid, transfers) for rid, transfers in requests]

    def lookup_coverage(
        self,
        transfers: list[PoolTransfer],
        hashes: list[str],
        rid: str = "",
    ) -> LookupCoverage:
        """Report per-page availability and legal stop boundaries for mixed prefetch.

        Unlike :meth:`lookup`, which stops at the first missing page from page 1,
        backends with per-page existence checks (e.g. Mooncake) override this so a
        tiered linker can fill a prefix from a faster tier (e.g. peer L1) and
        stitch a contiguous suffix from this tier even when page 1 is missing here.

        The default implementation falls back to :meth:`lookup` (contiguous prefix
        from page 1 only), so any existing ``UnifiedCacheLinker`` works as a
        fallback tier without modification.
        """
        valid_ends = [p for p in self.lookup(rid, transfers) if 1 <= p <= len(hashes)]
        max_end = max(valid_ends, default=0)
        return LookupCoverage(list(range(1, max_end + 1)), valid_ends)

    @abstractmethod
    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        """Queue a load into the given device indices.

        The transfer is executed by the next ``start_layer_wise_loading`` call,
        not here.
        """

    @abstractmethod
    def start_layer_wise_loading(self) -> int:
        """Start queued loads and return the layer-counter consumer index."""

    @abstractmethod
    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        """Wait until the batch started as ``counter_index`` stops writing to
        device memory; True when every layer landed."""

    @abstractmethod
    def cancel_queued_load(self, rid: str) -> bool:
        """Cancel a load that has not started yet."""

    def release_lookup_lease(self, rid: str) -> None:
        """Release any lookup-time lease retained for ``rid`` that was never consumed."""

    @property
    def fail_stopped(self) -> bool:
        """True once an uncertain device copy forbids further mutations or slot frees."""
        return False

    @abstractmethod
    def offload(
        self, transfers: list[PoolTransfer], session_id: Optional[str] = None
    ) -> bool:
        """Queue every transfer for atomic persistence.

        ``session_id`` names the session whose insert produced the transfers,
        when known; backends may attribute the stored objects to it.
        """

    def offload_sync(
        self, transfers: list[PoolTransfer], *, wait_ready: bool = True
    ) -> bool:
        """Persist transfers synchronously for an eviction safety net, if supported."""
        return False

    def offload_async_evict(
        self, transfers: list[PoolTransfer], *, wait_ready: bool = True
    ) -> Future[bool] | None:
        """Asynchronously persist evicted leaves for write_back; return None if unsupported."""
        return None

    @property
    def supports_sync_evict_offload(self) -> bool:
        return type(self).offload_sync is not UnifiedCacheLinker.offload_sync

    @property
    def supports_async_evict_offload(self) -> bool:
        return (
            type(self).offload_async_evict is not UnifiedCacheLinker.offload_async_evict
        )

    def touch_prefix(self, keys: list[str]) -> None:
        """Mark the stored pages of a prefix as just used, after its offload.

        ``keys`` are the KV page hashes from the root to the deepest offloaded
        node, head first. Called only when ``wants_prefix_touch`` is set, so a
        backend can keep the head of a reused prefix from aging out first.
        """

    @abstractmethod
    def num_completed_offloads(self) -> int:
        """Return the number of completed offloads waiting to be consumed."""

    @abstractmethod
    def pop_completed_offload(self) -> bool:
        """Consume the oldest completed offload and return its result."""

    @abstractmethod
    def reset(self) -> None:
        """Quiesce all transfers and reset backend state before returning."""

    @abstractmethod
    def close(self) -> None:
        """Quiesce all transfers and release backend resources."""


class ExternalCacheHitMarker(NamedTuple):
    """What ``match`` found in the external store, consumed by ``load_back``.

    ``tail_hashes`` are the per-page storage hashes of the restorable tail,
    starting at ``device_hit_len``.
    """

    tail_hashes: list[str]
    device_hit_len: int


# A PP offload decision travels as one int64 pair: (count, success bitmask).
PP_OFFLOAD_COMMIT_LIMIT = 63


class _PreparedIngressMatch(msgspec.Struct):
    req: Req
    key: RadixKey
    result: MatchResult
    device_hit_len: int
    tail_hashes: list[str]
    transfers: list[PoolTransfer]


@dataclass
class _ExternalCachePrefetch:
    key: RadixKey
    hashes: list[str]
    device_hit_len: int
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    req: Req
    lookup_future: Future[PrefetchLookupResult] | None
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    load_future: Future[bool] | None = None
    timeout_s: float = 0.0
    wait_started: float | None = None
    discard: bool = False
    # Outcome label when it ends unpublished for a known reason; "failed" otherwise.
    stop_reason: str = ""
    # Rejected because HBM could not fit the load even after eviction.
    hbm_alloc_rejected: bool = False
    # Ensures rejection tokens are published at most once and never after release.
    rejection_published: bool = False
    released: bool = False


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]
    queued_at: float


class _PendingEvictionOffload(NamedTuple):
    seq: int
    futures: list[Future[bool]]
    evicted_keys: list[str] | None
    results: list
    touch_keys: list[str]
    tokens: int
    queued_at: float
    evict_gen: int | None = None
    metrics_recorded: bool = False


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
        pp_offload_store: Optional[PPConsensusStore] = None,
    ):
        # The linker keeps every window slot of the tree, each as its own pool.
        windows = cache.window_slots()
        supported = _EXTERNAL_LINKER_SUPPORTED_COMPONENTS | set(windows)
        unsupported = set(cache.tree_components) - supported
        if unsupported:
            names = ", ".join(
                component.name for component in sorted(unsupported, key=int)
            )
            raise ValueError(
                "External cache linker supports only Full, window and Mamba tree "
                f"components; unsupported: {names}"
            )

        self.cache = cache
        self.cache_linker = cache_linker
        self.load_mode = cache_linker.load_mode
        if (
            isinstance(cache_linker, UnifiedCacheLinker)
            and self.load_mode not in cache_linker.supported_load_modes
        ):
            raise ValueError(
                f"{type(cache_linker).__name__} does not support load_mode={self.load_mode!r}; "
                f"supported: {cache_linker.supported_load_modes}."
            )
        self.prefetch_async_lookup = cache_linker.prefetch_async_lookup
        self.prefetch_lookahead = cache_linker.prefetch_lookahead
        self.kv_sharded = (
            page_interleave_shard_size(cache.token_to_kv_pool_allocator) > 1
        )
        if self.load_mode == "prefetch" and cache.pp_size > 1:
            raise ValueError("External linker prefetch currently requires PP=1.")
        if self.load_mode == "prefetch" and self.kv_sharded:
            raise ValueError("External linker prefetch does not support KV sharding.")
        self._windows = tuple(cache.components[slot] for slot in windows)
        # A window whose pages the store lacks tombstones restored tails instead.
        self._skipped_windows = tuple(
            window
            for window in self._windows
            if window.pool_name not in cache_linker.pools
        )
        self._components = tuple(
            component
            for component in cache._components_tuple
            if not any(component is window for window in self._skipped_windows)
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        self.prefetches: dict[CacheRequestHandle, _ExternalCachePrefetch] = {}
        # Requests loading in the batch being built, then its counter index once
        # the batch starts; finish_loads consumes both after its forward.
        self.inflight_load_rids: list[str] = []
        # Loaded tails stay outside the tree until their forward completes.
        self.private_load_indices: dict[str, torch.Tensor] = {}
        self.inflight_load_index = -1
        # PP loads the backend refused to queue, reported as failed after the forward.
        self.rejected_pp_loads: set[str] = set()
        # Insert-time readiness of writes that may later be evicted under write_back.
        self._write_back_inflight_ready: deque[tuple[frozenset[str], TransferReady]] = (
            deque()
        )
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []
        # PP: ACKs popped from the backend but not yet committed, oldest first.
        self.acked_offloads: list[bool] = []
        self.next_offload_seq = 0
        self.pp_offload_store = pp_offload_store
        self.pending_publications: deque[
            tuple[NodeId, DecLockRefParams, Future | None]
        ] = deque()
        # Page-aligned radix-key prefix excluded from offload during an insert.
        self.offload_skip_prefix_len = 0
        # KV page hashes delegated to another writer (e.g. PD prefill) on a
        # straddling write_back node, so later eviction does not re-upload them.
        self._write_back_skip_keys: set[str] = set()
        self.pp_boundary_miss_count = 0
        self._ingress_match_capture: Optional[list[_PreparedIngressMatch]] = None

        cache.tree_core.enable_external_cache_linker = True
        self.saved_write_through_threshold = cache.write_through_threshold
        self.write_policy = cache_linker.write_policy
        if self.write_policy not in ("write_through", "write_back"):
            raise ValueError(
                "Linker write_policy must be 'write_through' or 'write_back', "
                f"got {self.write_policy!r}"
            )
        self.is_write_back = self.write_policy == "write_back"
        if self.is_write_back and not cache_linker.supports_sync_evict_offload:
            raise ValueError(
                f"Linker backend {type(cache_linker).__name__} does not support "
                "write_policy='write_back' (missing synchronous eviction offload)."
            )
        self.write_back_headroom_ratio = validate_write_back_headroom_ratio(
            cache_linker.write_back_headroom_ratio
        )
        write_through_threshold = validate_write_through_threshold(
            cache_linker.write_through_threshold
        )
        self.pending_eviction_offloads: deque[_PendingEvictionOffload] = deque()
        self._next_evict_offload_seq = 0
        self._local_finalized_evict_seq = 0
        self._committed_evict_offload_seq = 0
        if self.is_write_back:
            # Effectively infinite sentinel to suppress insert-time write-through
            # while still fitting comfortably in Rust TreeCore's i64 threshold.
            if write_through_threshold != 1:
                logger.info(
                    "Ignoring write_through_threshold=%d under write_policy='write_back'",
                    write_through_threshold,
                )
            cache.write_through_threshold = 1 << 30
        else:
            cache.write_through_threshold = write_through_threshold
        logger.info(
            "UnifiedCacheLinkerWrapper initialized: load_mode=%s "
            "write_through_threshold=%d policy=%s%s",
            self.load_mode,
            cache.write_through_threshold,
            self.write_policy,
            (
                f" write_back_headroom_ratio={self.write_back_headroom_ratio}"
                if self.is_write_back
                else ""
            ),
        )
        self.metrics = cache.metrics_collector
        if self.metrics is not None:
            self.metrics.init_linker_metrics()

    def _tracks_write_back_ready(self) -> bool:
        has_device_events = (
            device_module is not torch.cpu and device_module.is_available()
        )
        return self.is_write_back and (
            has_device_events
            or type(self.cache_linker).record_transfer_ready
            is not UnifiedCacheLinker.record_transfer_ready
        )

    def _prune_write_back_ready(self) -> None:
        while self._write_back_inflight_ready:
            if not self._write_back_inflight_ready[0][1].is_done():
                return
            self._write_back_inflight_ready.popleft()

    def note_write_back_insert(
        self, node_id: Optional[NodeId], prev_prefix_len: int = 0
    ) -> None:
        if not self.is_write_back or node_id is None:
            return
        self._prune_write_back_ready()
        tree = self.cache.tree_core
        path_infos = tree.collect_path_info([node_id])[0]
        page = self.cache.page_size
        if self.offload_skip_prefix_len or self._write_back_skip_keys:
            for info in path_infos:
                hashes = tree.get_hash_values(info.node_id)
                path_start = info.path_end - len(hashes) * page
                if self.offload_skip_prefix_len > path_start:
                    if info.path_end <= self.offload_skip_prefix_len:
                        tree.mark_external_cache_stored_path(
                            info.node_id, info.parent_id
                        )
                    else:
                        drop = min(
                            len(hashes),
                            (self.offload_skip_prefix_len - path_start) // page,
                        )
                        self._write_back_skip_keys.update(hashes[:drop])
                        if (
                            self._write_back_skip_keys
                            and info.path_end > prev_prefix_len
                        ):
                            for key in hashes[drop:]:
                                self._write_back_skip_keys.discard(key)
                elif self._write_back_skip_keys and info.path_end > prev_prefix_len:
                    for key in hashes:
                        self._write_back_skip_keys.discard(key)
        if not self._tracks_write_back_ready():
            return
        keys = []
        for info in path_infos:
            if info.path_end > prev_prefix_len:
                keys.extend(tree.get_hash_values(info.node_id))
        if not keys:
            return
        ready = self.cache_linker.record_transfer_ready()
        if not ready.is_done():
            self._write_back_inflight_ready.append((frozenset(keys), ready))

    def _sync_write_back_ready(self, kv_keys: Sequence[str]) -> bool:
        # Synchronize insert-time KV write completion for any hot evicted pages.
        # Returning False tells backends with CPU-side metadata they do not need
        # an extra insert fence; CUDA-indexed backends still record an eviction
        # read fence over device_indices.
        self._prune_write_back_ready()
        if not self._tracks_write_back_ready():
            return True
        if kv_keys and self._write_back_inflight_ready:
            key_set = set(kv_keys)
            for entry_keys, ready in list(self._write_back_inflight_ready):
                if not entry_keys.isdisjoint(key_set):
                    ready.synchronize()
            self._prune_write_back_ready()
        return False

    @contextmanager
    def unpublishing_evicted_keys(self, keys: list[str], max_gen: int | None = None):
        if max_gen is None:
            with self.cache_linker.unpublishing_evicted_keys(keys):
                yield
        else:
            with self.cache_linker.unpublishing_evicted_keys(keys, max_gen=max_gen):
                yield

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers

    def _warn_missing_pp_boundary(self) -> None:
        # Logged on the first loss and every power-of-two loss after it.
        self.pp_boundary_miss_count += 1
        count = self.pp_boundary_miss_count
        if count & (count - 1) == 0:
            logger.warning(
                "PP stage %d matched without the published external boundary "
                "(%d occurrence(s)); the external cache is skipped for this batch.",
                self.cache.pp_rank,
                count,
            )

    # ---- match: probe the remote store and report host_hit_length ----

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        page = cache.page_size
        device_hit_len = result.device_prefix_len
        # Under PP, PP0 probes every stage once and publishes the boundary with
        # the request. Later stages, and PP0 after publishing, reuse it as is:
        # re-probing could move one stage's prefix without telling the others.
        frozen_boundary = cache.pp_size > 1 and (
            cache.pp_rank != 0 or req.pp_external_boundary_frozen
        )
        known_hit_len = req.external_cache_hit_length if frozen_boundary else None
        if cache.pp_size > 1 and not frozen_boundary:
            req.external_cache_hit_length = max(
                req.external_cache_hit_length or 0, device_hit_len
            )
        self.hit_markers.pop(req.rid, None)
        if self.load_mode == "prefetch":
            # Prefetch is issued on enqueue; only completed GPU KV is matchable.
            return result
        if frozen_boundary and known_hit_len is None:
            req.external_cache_hit_length = 0
            self._warn_missing_pp_boundary()
            return result
        if known_hit_len is not None:
            key = key[:known_hit_len]
        if device_hit_len >= len(key):
            return result
        if known_hit_len is not None:
            # PP0 probed the store only from where its device prefix ended; a
            # tail starting before that is recomputed, never loaded unprobed.
            store_start = req.external_cache_store_start
            if store_start is None or device_hit_len < store_start:
                return result

        tail_hashes = self._tail_hashes(key, result, device_hit_len)
        if not tail_hashes:
            return result

        lookup_transfers = []
        for component in self._components:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            if transfer is None:
                return result
            lookup_transfers.append(transfer)
        prepared = _PreparedIngressMatch(
            req=req,
            key=key,
            result=result,
            device_hit_len=device_hit_len,
            tail_hashes=list(tail_hashes),
            transfers=lookup_transfers,
        )
        if known_hit_len is not None:
            return self._apply_prepared_match(prepared, len(tail_hashes))
        if self._ingress_match_capture is not None:
            self._ingress_match_capture.append(prepared)
            return result

        # Tail-relative: page 0 of `tail_hashes` is the first uncached page.
        restorable = self.cache_linker.lookup(rid=req.rid, transfers=lookup_transfers)
        hit_pages, longest_pages = self._sync_restorable_prefix(
            restorable, num_pages=len(tail_hashes), device_hit_pages=0
        )
        if 0 < hit_pages < longest_pages:
            hit_pages = self._sync_leased_prefix(
                rid=req.rid, hashes=tail_hashes, restorable=restorable, pages=hit_pages
            )
        self._record_lookup(len(tail_hashes) * page, hit_pages * page)
        return self._apply_prepared_match(prepared, hit_pages)

    def _apply_prepared_match(
        self, prepared: _PreparedIngressMatch, hit_pages: int
    ) -> MatchResult:
        req, result = prepared.req, prepared.result
        page = self.cache.page_size
        if (
            hit_pages
            and self.cache.pp_size > 1
            and self.cache.pp_rank == 0
            and not req.pp_external_boundary_frozen
        ):
            req.external_cache_hit_length = max(
                req.external_cache_hit_length or 0,
                prepared.device_hit_len + hit_pages * page,
            )
            req.external_cache_store_start = prepared.device_hit_len
        if hit_pages == 0:
            self.cache_linker.release_lookup_lease(req.rid)
            return result
        hit_tokens = hit_pages * page
        total_hit = prepared.device_hit_len + hit_tokens
        if req.bidir_prefix_len >= 0 and total_hit < req.bidir_prefix_len:
            self.cache_linker.release_lookup_lease(req.rid)
            return result
        by_pool = {transfer.name: transfer for transfer in prepared.transfers}

        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            tail_hashes=prepared.tail_hashes[:hit_pages],
            device_hit_len=prepared.device_hit_len,
        )
        window_hits = dict(result.window_host_hit_lengths)
        for window in self._windows:
            transfer = by_pool.get(window.pool_name)
            hit = min(len(transfer.keys), hit_pages) * page if transfer else 0
            name = window.window_sub_pool
            window_hits[name] = max(window_hits.get(name, 0), hit)
        return result._replace(
            last_host_node=result.best_match_node,
            host_hit_length=hit_tokens,
            full_kv_hit_length=(
                max(result.full_kv_hit_length, total_hit)
                if req.bidir_prefix_len >= 0
                else result.full_kv_hit_length
            ),
            window_host_hit_lengths=window_hits,
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
        )

    @property
    def supports_ingress_batching(self) -> bool:
        cache = self.cache
        return (
            self.load_mode == "layer_wise"
            and not cache.disable
            and cache.pp_size > 1
            and cache.pp_rank == 0
            and set(cache.tree_components) == {ComponentType.FULL}
            and not self._windows
            and not cache.tree_core.is_eagle
            and not envs.SGLANG_RADIX_FORCE_MISS.get()
            and self.cache_linker.supports_batched_lookup
        )

    def prepare_ingress_match(self, req: Req) -> Optional[_PreparedIngressMatch]:
        # None means the request needs no store probe, e.g. a full device hit.
        assert self._ingress_match_capture is None
        captured = self._ingress_match_capture = []
        try:
            req.init_next_round_input(self.cache, match_mode=PrefixMatchMode.PROBE)
        finally:
            self._ingress_match_capture = None
        assert len(captured) <= 1, "Ingress preparation matched the store twice."
        return captured[0] if captured else None

    def finish_ingress_matches(
        self, prepared: Sequence[Optional[_PreparedIngressMatch]]
    ) -> None:
        # Every rank of the attention group matches the same requests against a
        # mirrored tree, so all ranks build the same mask layout.
        plans = [plan for plan in prepared if plan is not None]
        if not plans:
            return
        # With uniform keys only the leader probes; the others pass all-ones.
        probes = not self.cache_linker.uniform_attn_keys or self._is_attn_leader()
        if probes:
            results = self.cache_linker.lookup_many(
                [(plan.req.rid, plan.transfers) for plan in plans]
            )
        else:
            results = [[] for _ in plans]
        # Per plan: index 0 is its device prefix, index i its first i tail pages.
        lengths = [len(plan.tail_hashes) + 1 for plan in plans]
        mask = (torch.zeros if probes else torch.ones)(sum(lengths), dtype=torch.int)
        offset = 0
        for length, restorable in zip(lengths, results):
            valid = [pages for pages in restorable if 0 < pages < length]
            if valid:
                mask[torch.tensor(valid, dtype=torch.long) + offset] = 1
            offset += length
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        page = self.cache.page_size
        offset = 0
        for plan, length in zip(plans, lengths):
            common = mask[offset : offset + length].nonzero()
            hit_pages = int(common[-1].item()) if common.numel() else 0
            self._record_lookup(len(plan.tail_hashes) * page, hit_pages * page)
            self._apply_ingress_result(
                plan.req, self._apply_prepared_match(plan, hit_pages)
            )
            offset += length

    @staticmethod
    def _apply_ingress_result(req: Req, result: MatchResult) -> None:
        # Mirrors the host-hit fields match_kv_cache sets.
        req.last_host_node = result.last_host_node
        req.host_hit_length = result.host_hit_length
        req.matched_window_host_hit_lengths = dict(result.window_host_hit_lengths)
        req.mamba_host_hit_length = result.mamba_host_hit_length
        max_len = req._compute_max_prefix_len(len(req.full_untruncated_fill_ids))
        req.num_matched_prefix_tokens = min(
            req.prefix_len + req.host_hit_length, max_len
        )

    def _is_attn_leader(self) -> bool:
        return all(
            group is None or torch.distributed.get_rank(group) == 0
            for group in (self.cache.attn_cp_group, self.cache.attn_tp_group)
        )

    def prefetch(self, req: Req) -> None:
        """Stage a queued request; publish only after all ranks succeed."""
        if self.load_mode != "prefetch":
            return
        request = req.cache_request_handle
        for previous in self.prefetches:
            if previous.rid == request.rid and previous != request:
                self._cancel_prefetch(previous, reason="released")
        if self.cache.disable or request in self.prefetches:
            return
        req.init_next_round_input(self.cache, match_mode=PrefixMatchMode.PROBE)
        if is_virtual_node(req.last_node) or req.positional_embed_overrides is not None:
            return
        page = self.cache.page_size
        key = RadixKey.from_req(
            req,
            req.full_untruncated_fill_ids,
            is_bigram=self.cache.tree_core.is_eagle,
            limit=req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
        ).page_aligned(page)
        start = req.prefix_len
        last_hash = self.cache.get_last_hash_value(req.last_node)
        if len(key) <= start or (start and last_hash is None):
            return
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        lookups = [
            c.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hashes)
            for c in self._components
        ]
        if any(t is None for t in lookups):
            return
        anchor_node_id = req.last_node
        lookup_future = None
        pages = 0
        restorable: PrefetchLookupResult = []
        submit: PrefetchSubmitFn | None = None
        if self.prefetch_async_lookup:
            try:
                peer_hint = (
                    (req.sampling_params.custom_params or {}).get("supernode_peer")
                    if self.cache_linker.supports_peer_hint
                    else None
                )
                if isinstance(peer_hint, str):
                    lookup_future = self.cache_linker.submit_lookup(
                        req.rid, lookups, peer_hint=peer_hint
                    )
                else:
                    lookup_future = self.cache_linker.submit_lookup(req.rid, lookups)
            except Exception:
                logger.warning(
                    "External linker prefetch lookup submission failed", exc_info=True
                )
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("lookup")
            accepted = torch.tensor([lookup_future is not None], dtype=torch.int)
            self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
            if not accepted.item():
                if lookup_future is not None:
                    lookup_future.cancel()
                return
        else:
            try:
                restorable = self.cache_linker.lookup(req.rid, lookups)
            except Exception:
                logger.warning("External linker prefetch lookup failed", exc_info=True)
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("lookup")
                restorable = []
            pages, submit = self._select_prefetch_plan(
                len(hashes), restorable, req=req, device_hit_len=start
            )
            if not pages:
                self.cache_linker.release_lookup_lease(req.rid)
                return
        anchor_lock = self.cache.inc_lock_ref(anchor_node_id).to_dec_params()
        state = _ExternalCachePrefetch(
            key=key,
            hashes=hashes,
            device_hit_len=start,
            anchor_node_id=anchor_node_id,
            anchor_lock=anchor_lock,
            req=req,
            lookup_future=lookup_future,
            component_transfers=[],
            timeout_s=self.cache.prefetch_timeout_base
            + len(hashes) * self.cache.prefetch_timeout_per_page,
        )
        self.prefetches[request] = state
        if pages:
            self._start_prefetch_load(request, state, pages, restorable, submit=submit)
            if state.discard:
                self.check_prefetch_events()

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        state = self.prefetches.get(request)
        if state is None or state.discard:
            return True
        policy = self.cache.prefetch_stop_policy
        if policy == "wait_complete":
            return False
        if policy == "timeout":
            now = time.perf_counter()
            expired = torch.tensor(
                state.wait_started is not None
                and now - state.wait_started > state.timeout_s,
                dtype=torch.int,
            )
            self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
            if not expired.item():
                if state.wait_started is None:
                    state.wait_started = now
                return False
        # Consume any fully completed read before stopping without launching
        # new LOAD allocations for unrelated requests mid-admission.
        self.check_prefetch_events(promote_lookups=False)
        state = self.prefetches.get(request)
        if state is not None and not state.stop_reason:
            state.stop_reason = "stopped"
        self._cancel_prefetch(request)
        return True

    def advance_active_prefetch_timeouts(self) -> None:
        if self.cache.prefetch_stop_policy != "timeout":
            return
        active = [
            (req, state) for req, state in self.prefetches.items() if not state.discard
        ]
        if not active:
            return
        now = time.perf_counter()
        expired = torch.tensor(
            [
                int(
                    state.wait_started is not None
                    and now - state.wait_started > state.timeout_s
                )
                for _, state in active
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(expired, torch.distributed.ReduceOp.MAX)
        expired_reqs: list[CacheRequestHandle] = []
        for (req, state), exp in zip(active, expired.tolist(), strict=True):
            if exp:
                expired_reqs.append(req)
            elif state.wait_started is None:
                state.wait_started = now
        if expired_reqs:
            self.check_prefetch_events(promote_lookups=False)
            for req in expired_reqs:
                state = self.prefetches.get(req)
                if state is not None and not state.stop_reason:
                    state.stop_reason = "stopped"
                self._cancel_prefetch(req)

    def stop_displaced_active_prefetches(
        self, keep_handles: set[CacheRequestHandle]
    ) -> None:
        if self.cache.prefetch_stop_policy != "best_effort":
            return
        displaced = [
            req
            for req, state in self.prefetches.items()
            if not state.discard and req not in keep_handles
        ]
        if not displaced:
            return
        self.check_prefetch_events(promote_lookups=False)
        for req in displaced:
            state = self.prefetches.get(req)
            if state is not None and not state.discard:
                if not state.stop_reason:
                    state.stop_reason = "stopped"
                self._cancel_prefetch(req)

    def _cancel_prefetch(self, request: CacheRequestHandle, reason: str = "") -> None:
        state = self.prefetches.get(request)
        if state is not None:
            if reason and not state.stop_reason:
                state.stop_reason = reason
            state.discard = True
            future = state.lookup_future or state.load_future
            if future is not None:
                future.cancel()

    @staticmethod
    def _primary_kv_len(state) -> Optional[int]:
        for _, t in state.component_transfers:
            if t.name == PoolName.KV and t.device_indices is not None:
                return len(t.device_indices)
        return None

    def waiting_storage_span(
        self, request: CacheRequestHandle
    ) -> Optional[tuple[int, int]]:
        state = self.prefetches.get(request)
        if state is None or state.discard:
            return None
        kv_len = self._primary_kv_len(state)
        if kv_len is None:
            return None
        end = len(state.key)
        return end - kv_len, end

    def get_prefetch_load_stats(self) -> PrefetchLoadStats:
        pending_tokens = sum(
            self._primary_kv_len(s) or 0
            for s in self.prefetches.values()
            if not s.discard
        )
        return PrefetchLoadStats(
            num_waiting_prefetch_tokens=pending_tokens,
            total_prefetch_tokens=self.cache_linker.total_prefetch_tokens,
            total_prefetch_busy_us=self.cache_linker.total_prefetch_busy_us,
            total_prefetch_reqs=self.cache_linker.total_prefetch_reqs,
        )

    def prefetch_size(self, pool: PoolName) -> int:
        """Device slots still owned by prefetch, including discarded writes."""
        return sum(
            len(transfer.device_indices)
            for state in self.prefetches.values()
            for _, transfer in state.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def active_prefetch_count(self) -> int:
        """Prefetches still eligible to publish (excludes discarded writes)."""
        return sum(1 for state in self.prefetches.values() if not state.discard)

    def prefetch_kv_tokens(self) -> int:
        """KV tokens in flight across all live prefetches."""
        return self.prefetch_size(PoolName.KV)

    @staticmethod
    def _load_progress(state: _ExternalCachePrefetch) -> tuple[int, int]:
        future = state.load_future
        done = future is None or future.done()
        landed = False
        try:
            if done and future is not None and not future.cancelled():
                landed = future.result() is True
        except UncertainCopyError:
            logger.error(
                "External linker prefetch ended in uncertain device state",
                exc_info=True,
            )
            return 1, -1
        except Exception:
            logger.warning("External linker prefetch failed", exc_info=True)
        return int(done), int(landed and not state.discard)

    def _completed_publications(self) -> int:
        completed = 0
        for _, _, future in self.pending_publications:
            if future is not None and not future.done():
                break
            completed += 1
        return completed

    def check_prefetch_events(self, *, promote_lookups: bool = True) -> None:
        has_publications = bool(self.pending_publications)
        lookup_pending = []
        load_pending = []
        for request, state in self.prefetches.items():
            if self.prefetch_async_lookup and state.lookup_future is not None:
                if promote_lookups:
                    lookup_pending.append((request, state))
            else:
                load_pending.append((request, state))
        if not has_publications and not lookup_pending and not load_pending:
            return

        load_progress = [self._load_progress(state) for _, state in load_pending]
        # Keep the same operation order on every rank, including discarded
        # reads. Local cancellation must not change collective participation.
        # Uncertain copy errors are encoded as landed=-1 so MIN all-reduce
        # propagates fail-stop across all TP ranks before raising in lockstep.
        if not has_publications and not lookup_pending:
            synced = torch.tensor(load_progress, dtype=torch.int)
            self.cache._all_reduce_attn_groups(synced, torch.distributed.ReduceOp.MIN)
            pub_done = 0
            lookup_ready: list[int] = []
            load_verdicts = synced.tolist()
        else:
            # Pack publication, lookup, and load readiness into one MIN all-reduce.
            packed: list[int] = []
            if has_publications:
                packed.append(self._completed_publications())
            packed.extend(
                (
                    -1
                    if self.cache_linker.fail_stopped
                    else int(state.lookup_future.done())
                )
                for _, state in lookup_pending
            )
            for pair in load_progress:
                packed.extend(pair)
            synced = torch.tensor(packed, dtype=torch.int)
            self.cache._all_reduce_attn_groups(synced, torch.distributed.ReduceOp.MIN)
            values = iter(synced.tolist())
            pub_done = next(values) if has_publications else 0
            lookup_ready = list(islice(values, len(lookup_pending)))
            load_verdicts = list(zip(values, values, strict=True))

        # Finish publications and completed loads before starting new ones so
        # unlocked/published slots are available to lookups entering allocation.
        if has_publications:
            self._finish_publications(pub_done)
        any_uncertain = any(ready < 0 for ready in lookup_ready)
        for (request, _), (done, landed) in zip(
            load_pending, load_verdicts, strict=True
        ):
            if landed < 0:
                any_uncertain = True
            if done:
                self._finish_prefetch(
                    request, publish=landed > 0, global_uncertain=landed < 0
                )
        if any_uncertain:
            raise UncertainCopyError(
                "External linker prefetch ended in uncertain device state on one or more ranks"
            )
        for (request, _), done in zip(lookup_pending, lookup_ready, strict=True):
            if done > 0:
                self._finish_prefetch_lookup(request)

    def _finish_prefetch_lookup(self, request: CacheRequestHandle) -> None:
        state = self.prefetches.get(request)
        if state is None or state.lookup_future is None:
            return
        future = state.lookup_future
        assert future.done()
        try:
            restorable: PrefetchLookupResult = (
                [] if future.cancelled() else future.result()
            )
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            restorable = []
        if state.discard:
            restorable = []

        pages, submit = self._select_prefetch_plan(
            len(state.hashes),
            restorable,
            req=state.req,
            device_hit_len=state.device_hit_len,
        )
        if not pages:
            self._finish_prefetch(request, publish=False)
            return

        state.lookup_future = None
        self._start_prefetch_load(request, state, pages, restorable, submit=submit)

    def _select_prefetch_plan(
        self,
        num_pages: int,
        restorable: PrefetchLookupResult,
        *,
        req: Req,
        device_hit_len: int,
    ) -> tuple[int, PrefetchSubmitFn | None]:
        plan = self.cache_linker.select_prefetch_path(
            restorable,
            num_pages,
            self.prefetch_size,
            self.cache._all_reduce_attn_groups,
        )
        if plan is None:
            assert isinstance(restorable, list)
            pages, _ = self._sync_restorable_prefix(
                restorable, num_pages=num_pages, device_hit_pages=0
            )
            submit: PrefetchSubmitFn | None = None
        else:
            pages, submit = plan
        page_size = self.cache.page_size
        self._record_lookup(num_pages * page_size, pages * page_size)
        if (
            req.bidir_prefix_len >= 0
            and device_hit_len + pages * page_size < req.bidir_prefix_len
        ):
            return 0, None
        return pages, submit

    def _prefetch_pre_evict_consensus(
        self, can_load: bool, pages: int
    ) -> tuple[bool, bool]:
        full_comp = next(
            (c for c in self._components if isinstance(c, FullComponent)),
            None,
        )
        mamba_comp = next(
            (c for c in self._components if isinstance(c, MambaComponent)),
            None,
        )
        allocator = self.cache.token_to_kv_pool_allocator
        use_uniform_evict = (
            allocator is not None
            and not shares_memory(allocator)
            and (full_comp is not None or mamba_comp is not None)
        )
        if not use_uniform_evict:
            gate = torch.tensor([int(can_load)], dtype=torch.int)
            self.cache._all_reduce_attn_groups(gate, torch.distributed.ReduceOp.MIN)
            return bool(gate[0].item()), True

        num_tokens = pages * self.cache.page_size
        full_storage_sub = (
            full_comp.storage_and_sub_pool() if full_comp is not None else None
        )
        prev_evictable: Optional[tuple[int, int]] = None
        while True:
            if full_storage_sub is not None:
                storage, sub_pool = full_storage_sub
                full_fit = bool(storage.units_fit(sub_pool, num_tokens))
                full_avail = int(storage.available_units(sub_pool))
                full_evictable = int(self.cache.evictable_size())
                full_can_fit = full_fit or (full_avail + full_evictable >= num_tokens)
            else:
                full_fit = True
                full_avail = num_tokens
                full_evictable = 0
                full_can_fit = True

            if mamba_comp is not None:
                mamba_avail = int(allocator.state_slots.available_size())
                mamba_fit = mamba_avail >= 1
                mamba_evictable = int(
                    self.cache.mamba_evictable_size(include_pinned=False)
                )
                mamba_can_fit = mamba_fit or (mamba_avail + mamba_evictable >= 1)
            else:
                mamba_fit = True
                mamba_avail = 1
                mamba_evictable = 0
                mamba_can_fit = True

            pending_evict_count = len(self.pending_eviction_offloads)
            gate = torch.tensor(
                [
                    int(can_load),
                    int(full_can_fit and mamba_can_fit),
                    int(full_fit),
                    int(mamba_fit),
                    full_avail,
                    full_evictable,
                    mamba_evictable,
                    -pending_evict_count,
                ],
                dtype=torch.int64,
            )
            self.cache._all_reduce_attn_groups(gate, torch.distributed.ReduceOp.MIN)
            (
                all_can_load,
                all_can_fit,
                all_full_fit,
                all_mamba_fit,
                min_full_avail,
                min_full_evictable,
                min_mamba_evictable,
                neg_max_pending_evict,
            ) = (int(x) for x in gate.tolist())
            if not all_can_load:
                return False, True
            if all_full_fit and all_mamba_fit:
                return True, True
            if -neg_max_pending_evict > 0:
                if self.pending_eviction_offloads:
                    self.drain_eviction_offloads_for_tokens(1)
                continue
            if not all_can_fit:
                return True, False
            full_shortfall = (
                max(self.cache.page_size, num_tokens - min_full_avail)
                if not all_full_fit
                else 0
            )
            mamba_shortfall = 1 if not all_mamba_fit else 0
            if (full_shortfall > 0 and min_full_evictable <= 0) or (
                mamba_shortfall > 0 and min_mamba_evictable <= 0
            ):
                return True, False
            cur_evictable = (min_full_evictable, min_mamba_evictable)
            if prev_evictable is not None and not (
                (full_shortfall > 0 and cur_evictable[0] < prev_evictable[0])
                or (mamba_shortfall > 0 and cur_evictable[1] < prev_evictable[1])
            ):
                return True, False
            prev_evictable = cur_evictable
            self.cache.evict(
                EvictParams(
                    num_tokens=full_shortfall,
                    mamba_num=mamba_shortfall,
                )
            )

    def _start_prefetch_load(
        self,
        request: CacheRequestHandle,
        state: _ExternalCachePrefetch,
        pages: int,
        restorable: PrefetchLookupResult,
        submit: PrefetchSubmitFn | None = None,
    ) -> None:
        submit_fn = self.cache_linker.prefetch if submit is None else submit
        end = state.device_hit_len + pages * self.cache.page_size
        state.key = state.key[:end]
        can_load = False
        try:
            can_load = submit is not None or self._lease_agreed_prefix(
                rid=request.rid,
                hashes=state.hashes,
                restorable=restorable,
                pages=pages,
            )
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("load")
        all_can_load, all_can_fit = self._prefetch_pre_evict_consensus(can_load, pages)
        alloc_ok = all_can_fit
        if all_can_load and alloc_ok:
            try:
                for component in self._components:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOAD, None, state.hashes[:pages]
                    )
                    if transfer is None:
                        alloc_ok = False
                        break
                    state.component_transfers.append((component, transfer))
            except Exception:
                alloc_ok = False
                logger.warning(
                    "External linker prefetch allocation failed", exc_info=True
                )
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("load")
        # Always run allocation consensus unconditionally across TP ranks so a
        # rank-local lease failure or transfer-build exception cannot skew collectives.
        alloc_ready = (
            all_can_load
            and alloc_ok
            and len(state.component_transfers) == len(self._components)
        )
        alloc_t = torch.tensor([alloc_ready, alloc_ok], dtype=torch.int)
        self.cache._all_reduce_attn_groups(alloc_t, torch.distributed.ReduceOp.MIN)
        all_alloc_ready, all_alloc_ok = alloc_t.tolist()
        local_uncertain: UncertainCopyError | None = None
        if all_alloc_ready:
            try:
                state.load_future = submit_fn(
                    [transfer for _, transfer in state.component_transfers]
                )
            except UncertainCopyError as error:
                local_uncertain = error
                logger.error(
                    "External linker prefetch submission ended in uncertain device state: %s",
                    error,
                )
            except Exception:
                logger.warning(
                    "External linker prefetch submission failed", exc_info=True
                )
                if self.metrics is not None:
                    self.metrics.increment_linker_failures("load")
        if (
            local_uncertain is None
            and state.load_future is not None
            and state.load_future.done()
            and not state.load_future.cancelled()
            and isinstance(state.load_future.exception(), UncertainCopyError)
        ):
            local_uncertain = state.load_future.exception()
        accepted_flag = (
            -1
            if (local_uncertain is not None or self.cache_linker.fail_stopped)
            else int(state.load_future is not None)
        )
        accepted = torch.tensor(
            [
                accepted_flag,
                state.load_future is None or state.load_future.done(),
                all_alloc_ok,
            ],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        all_accepted, all_done, all_alloc_ok = accepted.tolist()
        if all_accepted < 0:
            if all_done:
                self._finish_prefetch(request, publish=False, global_uncertain=True)
            raise (
                local_uncertain
                or UncertainCopyError(
                    "External linker prefetch ended in uncertain device state on one or more ranks"
                )
            )
        if not all_accepted:
            state.stop_reason = "rejected"
            state.hbm_alloc_rejected = not all_alloc_ok
            # Publish the HBM rejection outcome immediately once consensus is
            # reached so scheduler admission sees it even while another rank's
            # in-flight load is still draining, and a late release cannot leak.
            if state.hbm_alloc_rejected and not state.released:
                needed = max(0, end - state.device_hit_len)
                if needed > 0:
                    self.cache.prefetch_rejected_tokens_by_reqid[request] = needed
                state.rejection_published = True
            self._cancel_prefetch(request)
            if all_done:
                self._finish_prefetch(request, publish=False)

    def _finish_prefetch(
        self,
        request: CacheRequestHandle,
        *,
        publish: bool,
        global_uncertain: bool = False,
    ) -> None:
        state = self.prefetches.pop(request, None)
        if state is None:
            return
        # Event polling or reset/close has quiesced the active backend operation.
        for future in (state.lookup_future, state.load_future):
            if future is not None:
                assert future.done()
        uncertain = global_uncertain or (
            state.load_future is not None
            and not state.load_future.cancelled()
            and isinstance(state.load_future.exception(), UncertainCopyError)
        )
        end = len(state.key)
        if self.metrics is not None and (
            state.load_future is not None or state.stop_reason
        ):
            outcome = (
                "published"
                if (publish and not uncertain)
                else (state.stop_reason or "failed")
            )
            self.metrics.increment_linker_prefetch_requests(outcome)
        try:
            if uncertain:
                logger.error(
                    "External linker prefetch ended in uncertain device state for rid=%s; "
                    "keeping destination slots pinned",
                    request.rid,
                )
                return
            if not publish:
                self.cache_linker.release_lookup_lease(request.rid)
                if (
                    state.hbm_alloc_rejected
                    and not state.rejection_published
                    and not state.released
                ):
                    needed = max(0, end - state.device_hit_len)
                    if needed > 0:
                        self.cache.prefetch_rejected_tokens_by_reqid[request] = needed
                    state.rejection_published = True
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, None, state.component_transfers, end
                )
                return
            self.cache_linker.release_lookup_lease(request.rid)
            by_pool = {t.name: t for _, t in state.component_transfers}
            storage = self.cache.kv_storage()
            full = by_pool[PoolName.KV].device_indices
            start = end - len(full)
            evicted = {}
            page = self.cache.page_size
            for window in self._windows:
                transfer = by_pool.get(window.pool_name)
                if transfer is not None:
                    storage.bind_window(
                        window.window_sub_pool,
                        full[-len(transfer.device_indices) :],
                        transfer.device_indices,
                    )
                skipped = any(window is w for w in self._skipped_windows)
                kept = (window.sliding_window_size + page - 1) // page * page
                evicted[window.component_type] = end if skipped else max(0, end - kept)
            prefix = self.cache.path_device_indices(state.anchor_node_id)
            assert len(prefix) == start
            # The normal insert protects the borrowed prefix and frees duplicate
            # fetched slots. Avoid writing the just-fetched data back to storage.
            mamba = by_pool.get(PoolName.MAMBA)
            if mamba is not None:
                sub_pool = storage.tree_sub_pool(ComponentType.MAMBA.name)
                # A restored checkpoint has no pending ReplaySSM updates.
                storage.restart_replay(sub_pool, mamba.device_indices)
            inserted = self.cache.insert(
                InsertParams(
                    key=state.key,
                    value=torch.cat([prefix, full]),
                    mamba_value=mamba.device_indices if mamba is not None else None,
                    prev_prefix_len=start,
                    inserted_len=end,
                    component_evicted_seqlens=evicted,
                )
            )
            if inserted.last_device_node is not None:
                self.cache.tree_core.mark_external_cache_stored_path(
                    inserted.last_device_node, state.anchor_node_id
                )
            if mamba is not None and inserted.mamba_exist:
                storage.free_state_slots(sub_pool, mamba.device_indices)
            self.cache.prefetch_loaded_tokens_by_reqid[request] = len(full)
            self.cache.prefetch_loaded_storage_start_by_reqid[request] = start
            # Otherwise the published KV holds no session ref until the request
            # finishes, and session-aware eviction drops it first while queued.
            self.cache.session_refs.register_session_ref(
                state.req, inserted.last_device_node
            )
            if self.metrics is not None:
                self.metrics.increment_linker_load_tokens(len(full), "prefetch")
        finally:
            self.cache.dec_lock_ref(state.anchor_node_id, state.anchor_lock)

    def _record_lookup(self, lookup_tokens: int, hit_tokens: int) -> None:
        if self.metrics is not None:
            self.metrics.increment_linker_lookup_tokens(lookup_tokens, hit_tokens)

    def _sync_restorable_prefix(
        self, restorable: list[int], *, num_pages: int, device_hit_pages: int
    ) -> tuple[int, int]:
        """Intersect the per-rank sets of restorable prefix lengths and return the
        longest one, or 0 when the ranks share none beyond the device prefix,
        together with the longest prefix any rank can restore.

        A rank's set is sparse, so reducing per-rank maxima could land on a
        length that only some ranks can restore. On a 0/1 mask MIN is AND, which
        makes the reduction an intersection.
        """
        mask = torch.zeros(num_pages + 2, dtype=torch.int)
        # A lookup reports up to one candidate per page; a per-element tensor
        # store costs microseconds each on the scheduler's critical path.
        valid = [pages for pages in restorable if device_hit_pages < pages <= num_pages]
        if valid:
            mask[torch.tensor(valid, dtype=torch.long)] = 1
        # The trailing slot carries num_pages minus this rank's longest prefix.
        mask[-1] = num_pages - max(valid, default=0)
        self.cache._all_reduce_attn_groups(mask, torch.distributed.ReduceOp.MIN)
        longest_pages = num_pages - int(mask[-1].item())
        common = mask[:-1].nonzero()
        if common.numel() == 0:
            return 0, longest_pages
        return int(common[-1].item()), longest_pages

    def _sync_leased_prefix(
        self, *, rid: str, hashes: list[str], restorable: list[int], pages: int
    ) -> int:
        """The agreed ``pages`` if every rank holds it leased, else 0."""
        try:
            ok = self._lease_agreed_prefix(
                rid=rid, hashes=hashes, restorable=restorable, pages=pages
            )
        except Exception:
            logger.warning(
                "External linker agreed-prefix re-lookup failed for rid=%s",
                rid,
                exc_info=True,
            )
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            ok = False
        leased = torch.tensor(int(ok), dtype=torch.int)
        self.cache._all_reduce_attn_groups(leased, torch.distributed.ReduceOp.MIN)
        if not leased.item():
            self.cache_linker.release_lookup_lease(rid)
            return 0
        return pages

    def _lease_agreed_prefix(
        self, *, rid: str, hashes: list[str], restorable: list[int], pages: int
    ) -> bool:
        """Re-look up an agreed prefix shorter than this rank's longest hit, which its lookup did not lease."""
        if pages >= max(restorable, default=0):
            return True
        lookups = [
            component.build_external_linker_transfer(
                phase=LinkerTransferPhase.LOOKUP, node=None, keys=hashes[:pages]
            )
            for component in self._components
        ]
        if any(transfer is None for transfer in lookups):
            return False
        return pages in self.cache_linker.lookup(rid=rid, transfers=lookups)

    def _tail_hashes(
        self, key: RadixKey, result: MatchResult, device_hit_len: int
    ) -> list[str]:
        """Per-page storage hashes for the device-uncached tail of the prefix."""
        last_hash = None
        if device_hit_len > 0:
            last_hash = self.cache.get_last_hash_value(result.last_device_node)
            if last_hash is None:
                # Without the anchor the tail would hash as if it started at the
                # sequence head, yielding keys that can never match.
                return []
        page = self.cache.page_size
        tail_len = (len(key) - device_hit_len) // page * page
        if tail_len == 0:
            return []
        return get_storage_hash_str(
            key[device_hit_len : device_hit_len + tail_len],
            last_hash,
            page_size=page,
        )

    # ---- init_load_back: remote -> request-private device slots ----

    def load_back(self, req: Req) -> tuple[int, NodeId]:
        """Queue the external hit into device slots owned by ``req``.

        The loaded tail extends the request's prefix but stays out of the
        tree (``req.last_node`` is unchanged): the request inserts it like
        computed KV after its forward, once :meth:`finish_loads` has confirmed
        the load.
        """
        cache = self.cache
        hit = self.hit_markers.pop(req.rid, None)
        if hit is None:
            return 0, req.last_node

        device_hit_len = hit.device_hit_len
        tail_hashes = hit.tail_hashes
        prefix_len = device_hit_len + len(tail_hashes) * cache.page_size

        # Build per-component linker transfers.
        component_transfers: list[tuple[TreeComponent, PoolTransfer]] = []
        rotation_base = None
        for component in self._components:
            if self.kv_sharded and component.component_type == ComponentType.FULL:
                rotation_base, transfer = self._take_sharded_load_slots(req, hit)
            else:
                transfer = component.build_external_linker_transfer(
                    LinkerTransferPhase.LOAD, None, tail_hashes
                )
            if transfer is None:
                self.cache_linker.release_lookup_lease(req.rid)
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT,
                    req,
                    component_transfers,
                    prefix_len,
                )
                return 0, req.last_node
            component_transfers.append((component, transfer))

        full_transfer = component_transfers[0][1]
        assert full_transfer.name == PoolName.KV
        # Queue before PREPARE touches the request, so a refused load only has
        # the allocations to undo before falling back to recompute. The result
        # depends on the transfers alone, so every rank takes the same branch.
        # Under PP the other stages already admit at this boundary, so a local
        # refusal is retired like a failed read instead of recomputed.
        pp_bound = cache.pp_size > 1
        try:
            queued = self.cache_linker.load(
                req.rid, [transfer for _, transfer in component_transfers]
            )
        except Exception:
            if not pp_bound:
                self.cache_linker.release_lookup_lease(req.rid)
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
                )
                raise
            logger.exception("Could not queue PP linker load for %s", req.rid)
            queued = False
        except BaseException:
            self.cache_linker.release_lookup_lease(req.rid)
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            raise
        if not queued:
            if not pp_bound:
                self.cache_linker.release_lookup_lease(req.rid)
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
                )
                return 0, req.last_node
            self.rejected_pp_loads.add(req.rid)
        self._update_load(
            ExternalLinkerLoadPhase.PREPARE,
            req,
            component_transfers,
            prefix_len,
        )

        # Components omitted from the linker do not run their PREPARE hook.
        # Keep a non-restorable window range as tombstones instead of rebuilding
        # it from an uninitialized FULL-to-window mapping when the tail is inserted.
        for window in self._skipped_windows:
            name = window.window_sub_pool
            req.kv.set_evicted_seqlen(
                name, max(req.kv.get_evicted_seqlen(name), prefix_len)
            )

        # match placed the SWA branch point before this tail was known; a point
        # the tail covers is gone, since the request inserts the whole tail.
        if (
            req.swa_branching_seqlen is not None
            and req.swa_branching_seqlen <= prefix_len
        ):
            req.swa_branching_seqlen = None
        if rotation_base is not None:
            req.kv_rotation_base = rotation_base
        self.private_load_indices[req.rid] = full_transfer.device_indices
        self.inflight_load_rids.append(req.rid)
        if (
            pp_bound
            and req.kv.holds_kv
            and req.kv.kv_allocated_len >= prefix_len
            and device_hit_len < prefix_len
        ):
            # A chunk that ran ahead of its verdict already owns a row: the
            # extend reads its prefix from that row, so publish the loaded slots.
            row = cache.req_to_token_pool.req_to_token
            row[req.kv.req_pool_idx, device_hit_len:prefix_len] = (
                full_transfer.device_indices.to(row.dtype)
            )
        # The tail comes from the external store, not a host tier.
        req.host_hit_is_storage = True
        return len(full_transfer.device_indices), req.last_node

    def _take_sharded_load_slots(
        self, req: Req, hit: ExternalCacheHitMarker
    ) -> tuple[Optional[int], Optional[PoolTransfer]]:
        """Slots for the loaded tail that continue its chain's owner rotation,
        and the chain's rotation base."""
        cache = self.cache
        allocator = cache.token_to_kv_pool_allocator
        page = cache.page_size
        num_tokens = len(hit.tail_hashes) * page
        # available_size is set by the tightest class, so every rotation fits.
        if allocator.available_size() < num_tokens:
            cache.evict_for_alloc(KVDemand(full_tokens=num_tokens))
        if hit.device_hit_len:
            rotation_base = cache.rotation_base_of(req.last_node)
            if rotation_base is None:
                rotation_base = req.kv_rotation_base
            assert rotation_base is not None
            start_class = rotation_base + hit.device_hit_len // page
        else:
            rotation_base = start_class = allocator.least_full_class()
        slots = allocator.alloc_cyclic(start_class=start_class, need_size=num_tokens)
        if slots is None:
            return None, None
        return rotation_base, PoolTransfer(
            name=PoolName.KV,
            device_indices=slots.to(torch.int64),
            keys=list(hit.tail_hashes),
            start_owner=start_class,
        )

    def _update_load(
        self,
        phase: ExternalLinkerLoadPhase,
        req: Req | None,
        component_transfers: list[tuple[TreeComponent, PoolTransfer]],
        prefix_len: int,
    ) -> list[PoolTransfer]:
        if not component_transfers:
            return []
        full = component_transfers[0][1]
        result = []
        transfers = (
            reversed(component_transfers)
            if phase == ExternalLinkerLoadPhase.ABORT
            else component_transfers
        )
        for component, transfer in transfers:
            transfer = component.update_external_linker_load(
                phase, req, full, transfer, prefix_len
            )
            if transfer is not None:
                result.append(transfer)
        return result

    # ---- offload: device -> remote, driven by the write-through chain ----

    def publish_inserted_kv(self, node_id: NodeId | None) -> None:
        """Publish newly inserted resident KV rows to a peer-sharing linker."""
        if not self.cache_linker.publishes_inserted_kv or node_id is None:
            return
        transfers = self._build_publish_transfers(node_id)
        if not transfers:
            return
        lock = self.cache.inc_lock_ref(node_id).to_dec_params()
        try:
            future = self.cache_linker.publish_inserted_kv(transfers)
        except BaseException:
            self.cache.dec_lock_ref(node_id, lock)
            raise
        # Keep FIFO alignment across ranks even when a local publication is a no-op.
        self.pending_publications.append((node_id, lock, future))

    def _finish_publications(self, count: int) -> None:
        for _ in range(count):
            node_id, lock, _ = self.pending_publications.popleft()
            self.cache.dec_lock_ref(node_id, lock)

    def _build_publish_transfers(self, node_id: NodeId) -> list[PoolTransfer]:
        tree = self.cache.tree_core
        hashes = tree.get_hash_values(node_id)
        if not hashes:
            return []
        page = self.cache.page_size
        transfers: list[PoolTransfer] = []
        for component in self._components:
            ct = component.component_type
            value = tree.get_component_device_value(node_id, ct)
            if value is None:
                continue

            hit_policy = PoolHitPolicy.TRAILING_PAGES
            if ct == ComponentType.FULL:
                name, indices, keys = PoolName.KV, value.to(torch.int64), list(hashes)
                hit_policy = PoolHitPolicy.ALL_PAGES
            elif ct == ComponentType.MAMBA:
                name, indices, keys = PoolName.MAMBA, value, [hashes[-1]]
            elif component in self._windows and (num_pages := len(value) // page) > 0:
                name = component.pool_name
                indices = value[-num_pages * page :].to(torch.int64)
                keys = list(hashes[-num_pages:])
            else:
                continue

            transfers.append(
                PoolTransfer(
                    name=name,
                    device_indices=indices,
                    keys=keys,
                    hit_policy=hit_policy,
                )
            )
        return transfers

    def _prepare_offload_transfers(
        self, node_id: NodeId, *, apply_skip_prefix: bool = True
    ) -> Optional[list[PoolTransfer]]:
        transfers = self.cache.tree_core.build_external_linker_offload_transfers(
            node_id
        )
        if transfers is None:
            return None
        if self.kv_sharded:
            start_owner = self.cache.tree_core.rotation_phase_of(node_id)
            transfers = [
                (replace(t, start_owner=start_owner) if t.name == PoolName.KV else t)
                for t in transfers
            ]
        if self._skipped_windows:
            skipped = {window.pool_name for window in self._skipped_windows}
            transfers = [t for t in transfers if t.name not in skipped]
        if apply_skip_prefix and self.offload_skip_prefix_len:
            transfers = self._drop_offload_skip_prefix(node_id, transfers)
        return transfers

    def offload_nodes(self, node_ids: Sequence[NodeId]) -> None:
        """Persist a write-through chain, skipping nodes already in the store."""
        for node_id in node_ids:
            transfers = self._prepare_offload_transfers(node_id)
            if transfers is None:
                continue
            self._offload_node(node_id, transfers)
        if self.cache_linker.wants_prefix_touch and node_ids:
            # Write-through chains list ancestors first, so the last node is the deepest.
            tree = self.cache.tree_core
            try:
                self.cache_linker.touch_prefix(
                    tree.get_prefix_hash_values(node_ids[-1])
                    + tree.get_hash_values(node_ids[-1])
                )
            except Exception:
                logger.warning("External linker touch_prefix failed", exc_info=True)

    def discard_write_back_skip_keys(self, keys: Sequence[str] | None) -> None:
        if keys and self._write_back_skip_keys:
            self._write_back_skip_keys.difference_update(keys)

    def _drop_write_back_skip_keys(
        self, transfers: list[PoolTransfer]
    ) -> Optional[list[PoolTransfer]]:
        page = self.cache.page_size
        kept = []
        for transfer in transfers:
            keys = transfer.keys or []
            drop = 0
            while drop < len(keys) and keys[drop] in self._write_back_skip_keys:
                drop += 1
            if drop == len(keys):
                if transfer.name == PoolName.KV:
                    return None
                continue
            if drop:
                transfer = replace(
                    transfer,
                    keys=keys[drop:],
                    device_indices=(
                        None
                        if transfer.device_indices is None
                        else transfer.device_indices[drop * page :]
                    ),
                    start_owner=(
                        None
                        if transfer.start_owner is None
                        else transfer.start_owner + drop
                    ),
                )
            kept.append(transfer)
        return kept

    def prepare_write_back_eviction(
        self, node_id: NodeId
    ) -> Optional[tuple[list[PoolTransfer], list[str]]]:
        transfers = self._prepare_offload_transfers(node_id, apply_skip_prefix=False)
        if transfers is None:
            return None
        if self._write_back_skip_keys:
            transfers = self._drop_write_back_skip_keys(transfers)
            if transfers is None:
                return None
        if self.cache_linker.wants_prefix_touch:
            tree = self.cache.tree_core
            touch_keys = list(tree.get_prefix_hash_values(node_id)) + list(
                tree.get_hash_values(node_id)
            )
        else:
            touch_keys = []
        return transfers, touch_keys

    def _merge_write_back_groups(self, prepared):
        def pure_kv(transfers):
            return (
                len(transfers) == 1
                and transfers[0].name == PoolName.KV
                and transfers[0].start_owner is None
            )

        groups = []
        mergeable = []

        def flush_mergeable():
            if not mergeable:
                return
            first = mergeable[0]
            device_indices = (
                None
                if any(transfer.device_indices is None for transfer in mergeable)
                else torch.cat([transfer.device_indices for transfer in mergeable])
            )
            groups.append(
                [
                    PoolTransfer(
                        name=PoolName.KV,
                        device_indices=device_indices,
                        keys=[
                            key for transfer in mergeable for key in transfer.keys or []
                        ],
                        hit_policy=first.hit_policy,
                    )
                ]
            )
            mergeable.clear()

        for transfers, _ in prepared:
            if pure_kv(transfers) and (
                not mergeable or transfers[0].hit_policy == mergeable[0].hit_policy
            ):
                mergeable.append(transfers[0])
                continue
            flush_mergeable()
            if pure_kv(transfers):
                mergeable.append(transfers[0])
            else:
                groups.append(list(transfers))
        flush_mergeable()
        return groups

    def _record_evict_offload_group(
        self, group: Sequence[PoolTransfer], ok: bool
    ) -> None:
        if self.metrics is None:
            return
        kv = next((t for t in group if t.name == PoolName.KV), None)
        self.metrics.increment_linker_offload_tokens(
            len(kv.keys) * self.cache.page_size if kv is not None else 0
        )
        if not ok:
            self.metrics.increment_linker_failures("offload")

    def _apply_eviction_results(
        self,
        results: Sequence,
        evicted_keys: list[str] | None,
        max_gen: int | None = None,
    ) -> None:
        cm = (
            self.unpublishing_evicted_keys(evicted_keys, max_gen=max_gen)
            if evicted_keys is not None
            else nullcontext()
        )
        with cm:
            for result in results:
                self.cache._apply_eviction_result(result)

    def offload_sync_batch(
        self, prepared: Sequence[tuple[list[PoolTransfer], list[str]]]
    ) -> bool:
        if not prepared:
            return True
        all_kv_keys = [
            key
            for transfers, _ in prepared
            for transfer in transfers
            if transfer.name == PoolName.KV
            for key in transfer.keys or []
        ]
        wait_ready = self._sync_write_back_ready(all_kv_keys)
        groups = self._merge_write_back_groups(prepared)

        all_ok = True
        for group in groups:
            if not group:
                continue
            try:
                ok = bool(self.cache_linker.offload_sync(group, wait_ready=wait_ready))
            except UncertainCopyError:
                raise
            except Exception:
                logger.warning(
                    "Synchronous eviction write-back failed for group", exc_info=True
                )
                ok = False
            all_ok &= ok
            self._record_evict_offload_group(group, ok)
        if all_ok and self.cache_linker.wants_prefix_touch:
            touch_keys = list(
                dict.fromkeys(key for _, keys in prepared for key in keys)
            )
            if touch_keys:
                try:
                    self.cache_linker.touch_prefix(touch_keys)
                except Exception:
                    logger.warning("External linker touch_prefix failed", exc_info=True)
        return all_ok

    def supports_async_evict_write_back(self) -> bool:
        return (
            self.is_write_back
            and self.write_back_headroom_ratio > 0.0
            and self.cache_linker.supports_async_evict_offload
        )

    def has_uncommitted_eviction_offloads(self) -> bool:
        return (
            bool(self.pending_eviction_offloads)
            or self._committed_evict_offload_seq < self._next_evict_offload_seq
        )

    def submit_async_write_back_evictions(self, batch, tokens: int) -> bool:
        """Queue eviction write-back copies and defer their slot frees until consensus."""
        prepared = [item for item, _, _ in batch if item is not None]
        evicted_keys = None
        for _, keys, _ in batch:
            if keys is not None:
                if evicted_keys is None:
                    evicted_keys = []
                evicted_keys.extend(keys)
        results = [r for _, _, r in batch]
        touch_keys = list(dict.fromkeys(k for _, keys in prepared for k in keys))
        if not prepared:
            if results or evicted_keys is not None:
                self._apply_eviction_results(results, evicted_keys)
            done_future: Future[bool] = Future()
            done_future.set_result(True)
            self._next_evict_offload_seq += 1
            self.pending_eviction_offloads.append(
                _PendingEvictionOffload(
                    seq=self._next_evict_offload_seq,
                    futures=[done_future],
                    evicted_keys=None,
                    results=[],
                    touch_keys=[],
                    tokens=0,
                    queued_at=time.perf_counter(),
                    evict_gen=0,
                    metrics_recorded=True,
                )
            )
            return True

        evict_gen: int | None = None
        try:
            evict_gen = self.cache_linker.publish_generation()
            all_kv_keys = [
                key
                for transfers, _ in prepared
                for transfer in transfers
                if transfer.name == PoolName.KV
                for key in transfer.keys or []
            ]
            wait_ready = self._sync_write_back_ready(all_kv_keys)
            groups = self._merge_write_back_groups(prepared)
        except BaseException:
            logger.exception("Async eviction write-back prepare failed")
            self._apply_eviction_results(results, evicted_keys, max_gen=evict_gen)
            done_future = Future()
            done_future.set_result(False)
            self._next_evict_offload_seq += 1
            self.pending_eviction_offloads.append(
                _PendingEvictionOffload(
                    seq=self._next_evict_offload_seq,
                    futures=[done_future],
                    evicted_keys=None,
                    results=[],
                    touch_keys=[],
                    tokens=0,
                    queued_at=time.perf_counter(),
                    evict_gen=0,
                    metrics_recorded=True,
                )
            )
            if self.metrics is not None:
                self.metrics.increment_linker_failures("offload")
            return False
        futures = []
        fallback_at = None
        for index, group in enumerate(groups):
            try:
                fut = self.cache_linker.offload_async_evict(
                    group, wait_ready=wait_ready
                )
            except UncertainCopyError:
                raise
            except BaseException:
                logger.exception("Async eviction write-back submit failed")
                fut = None
            if fut is None:
                fallback_at = index
                break
            futures.append((group, fut))

        if fallback_at is not None:
            all_ok = True
            for group, fut in futures:
                try:
                    ok = bool(fut.result())
                except UncertainCopyError:
                    raise
                except BaseException:
                    logger.exception("Async eviction write-back failed")
                    ok = False
                all_ok &= ok
                self._record_evict_offload_group(group, ok)
            for group in groups[fallback_at:]:
                try:
                    ok = bool(
                        self.cache_linker.offload_sync(group, wait_ready=wait_ready)
                    )
                except UncertainCopyError:
                    raise
                except BaseException:
                    logger.exception("Synchronous eviction write-back fallback failed")
                    ok = False
                all_ok &= ok
                self._record_evict_offload_group(group, ok)
            # Keep fallback batches aligned on sequence and consensus commit so
            # a single rank's fallback never diverges seq/queue/free timing.
            done_future: Future[bool] = Future()
            done_future.set_result(all_ok)
            self._next_evict_offload_seq += 1
            self.pending_eviction_offloads.append(
                _PendingEvictionOffload(
                    seq=self._next_evict_offload_seq,
                    futures=[done_future],
                    evicted_keys=evicted_keys,
                    results=results,
                    touch_keys=touch_keys,
                    tokens=tokens,
                    queued_at=time.perf_counter(),
                    evict_gen=evict_gen,
                    metrics_recorded=True,
                )
            )
            return False

        self._next_evict_offload_seq += 1
        futures_only = [fut for _, fut in futures]
        self.pending_eviction_offloads.append(
            _PendingEvictionOffload(
                seq=self._next_evict_offload_seq,
                futures=futures_only,
                evicted_keys=evicted_keys,
                results=results,
                touch_keys=touch_keys,
                tokens=tokens,
                queued_at=time.perf_counter(),
                evict_gen=evict_gen,
            )
        )
        if self.metrics is not None:
            offload_tokens = sum(
                len(kv.keys) * self.cache.page_size
                for group, _ in futures
                if (kv := next((t for t in group if t.name == PoolName.KV), None))
                is not None
            )
            self.metrics.increment_linker_offload_tokens(offload_tokens)
        return True

    def has_uncertain_eviction_offload(self) -> bool:
        if self.cache_linker.fail_stopped:
            return True
        for entry in self.pending_eviction_offloads:
            for future in entry.futures:
                if (
                    future.done()
                    and not future.cancelled()
                    and isinstance(future.exception(), UncertainCopyError)
                ):
                    return True
        return False

    def ready_eviction_offload_seq(self) -> int:
        if self.has_uncertain_eviction_offload():
            return -1
        ready = self._local_finalized_evict_seq
        for entry in self.pending_eviction_offloads:
            if not all(f.done() for f in entry.futures):
                break
            ready = entry.seq
        return ready

    def pending_eviction_tokens(self) -> int:
        return sum(entry.tokens for entry in self.pending_eviction_offloads)

    def pending_eviction_component_size(self, component: ComponentType) -> int:
        return sum(
            result.tracker.get(component, 0)
            for entry in self.pending_eviction_offloads
            for result in entry.results
        )

    def _finalize_eviction_offload(
        self, entry: _PendingEvictionOffload, *, allow_uncertain: bool = False
    ) -> int:
        all_ok = True
        uncertain_err: UncertainCopyError | None = None
        for future in entry.futures:
            try:
                all_ok &= bool(future.result())
            except UncertainCopyError as error:
                logger.error(
                    "Async eviction write-back ended in uncertain device state; "
                    "keeping evicted slots pinned"
                )
                all_ok = False
                if uncertain_err is None:
                    uncertain_err = error
            except BaseException:
                logger.exception("Async eviction write-back failed")
                all_ok = False
        if uncertain_err is not None:
            self._local_finalized_evict_seq = max(
                self._local_finalized_evict_seq, entry.seq
            )
            if not allow_uncertain:
                raise uncertain_err
            return 0
        try:
            if all_ok and self.cache_linker.wants_prefix_touch and entry.touch_keys:
                try:
                    self.cache_linker.touch_prefix(entry.touch_keys)
                except Exception:
                    logger.warning("External linker touch_prefix failed", exc_info=True)
        finally:
            if entry.results or entry.evicted_keys is not None:
                self._apply_eviction_results(
                    entry.results, entry.evicted_keys, max_gen=entry.evict_gen
                )
        if self.metrics is not None:
            if entry.results or not entry.metrics_recorded:
                self.metrics.observe_linker_offload_duration(
                    time.perf_counter() - entry.queued_at
                )
            if not all_ok and not entry.metrics_recorded:
                self.metrics.increment_linker_failures("offload")
        self._local_finalized_evict_seq = max(
            self._local_finalized_evict_seq, entry.seq
        )
        return entry.tokens

    def commit_eviction_offloads_through(self, target_seq: int) -> int:
        freed = 0
        while (
            self.pending_eviction_offloads
            and self.pending_eviction_offloads[0].seq <= target_seq
        ):
            freed += self._finalize_eviction_offload(
                self.pending_eviction_offloads.popleft()
            )
        self._committed_evict_offload_seq = max(
            self._committed_evict_offload_seq, target_seq
        )
        return freed

    def drain_eviction_offloads_for_tokens(self, needed_tokens: int) -> int:
        freed = 0
        while self.pending_eviction_offloads and freed < needed_tokens:
            freed += self._finalize_eviction_offload(
                self.pending_eviction_offloads.popleft()
            )
        return freed

    def drain_all_eviction_offloads(self, *, allow_uncertain: bool = False) -> int:
        freed = 0
        while self.pending_eviction_offloads:
            freed += self._finalize_eviction_offload(
                self.pending_eviction_offloads.popleft(),
                allow_uncertain=allow_uncertain,
            )
        return freed

    def offload_sync_node(self, node_id: NodeId) -> bool:
        item = self.prepare_write_back_eviction(node_id)
        if item is None:
            return True
        return self.offload_sync_batch([item])

    @contextmanager
    def skip_offload_prefix(self, length: int):
        """Skip offloading the first ``length`` radix-key units during an insert."""
        self.offload_skip_prefix_len = length
        try:
            yield
        finally:
            self.offload_skip_prefix_len = 0

    def _drop_offload_skip_prefix(
        self, node_id: NodeId, transfers: list[PoolTransfer]
    ) -> Optional[list[PoolTransfer]]:
        info = self.cache.tree_core.collect_path_info([node_id])[0][-1]
        page = self.cache.page_size
        kept = []
        for transfer in transfers:
            first = info.path_end - len(transfer.keys) * page
            drop = min(
                len(transfer.keys),
                max(0, (self.offload_skip_prefix_len - first) // page),
            )
            if drop == len(transfer.keys):
                if transfer.name == PoolName.KV:
                    # The caller delegates storage of this prefix to another writer.
                    # Mark it stored locally to suppress uploads, without a persistence ACK.
                    self.cache.tree_core.mark_external_cache_stored_path(
                        node_id, info.parent_id
                    )
                    return None
                continue
            if drop:
                transfer = replace(
                    transfer,
                    keys=transfer.keys[drop:],
                    device_indices=transfer.device_indices[drop * page :],
                    start_owner=(
                        None
                        if transfer.start_owner is None
                        else transfer.start_owner + drop
                    ),
                )
            kept.append(transfer)
        return kept

    def _offload_node(self, node_id: NodeId, transfers: list[PoolTransfer]) -> None:
        cache = self.cache
        lock_params = cache.inc_lock_ref(node_id).to_dec_params()
        try:
            queued = self.cache_linker.offload(
                transfers, session_id=getattr(cache, "insert_session_id", None)
            )
        except BaseException:
            cache.dec_lock_ref(node_id, lock_params)
            raise
        if not queued:
            cache.dec_lock_ref(node_id, lock_params)
            return

        cache.tree_core.mark_external_linker_offload_pending(node_id)
        self.pending_offloads.append(
            _PendingOffload(node_id, lock_params, [node_id], time.perf_counter())
        )
        self.next_offload_seq += 1
        if self.metrics is not None:
            kv = next((t for t in transfers if t.name == PoolName.KV), None)
            self.metrics.increment_linker_offload_tokens(
                len(kv.keys) * cache.page_size if kv is not None else 0
            )
            self.metrics.set_linker_offloads_in_flight(len(self.pending_offloads))

    def replace_pending_offload_node(
        self, ack_id: NodeId, old_node_id: NodeId, new_node_ids: list[NodeId]
    ) -> None:
        for index, pending in enumerate(self.pending_offloads):
            if pending.lock_node_id != ack_id:
                continue
            publish_node_ids = []
            for node_id in pending.publish_node_ids:
                if node_id == old_node_id:
                    publish_node_ids.extend(new_node_ids)
                else:
                    publish_node_ids.append(node_id)
            self.pending_offloads[index] = pending._replace(
                publish_node_ids=publish_node_ids
            )
            return

    def num_completed_offloads(self) -> int:
        return min(
            self.cache_linker.num_completed_offloads(),
            len(self.pending_offloads) - len(self.acked_offloads),
        )

    def take_completed_offloads(self, finish_count: int) -> list[bool]:
        assert finish_count <= len(self.pending_offloads)
        return [self.cache_linker.pop_completed_offload() for _ in range(finish_count)]

    def commit_completed_offloads(self, successes: Sequence[bool]) -> None:
        assert len(successes) <= len(self.pending_offloads)
        now = time.perf_counter()
        for success in successes:
            pending = self.pending_offloads.pop(0)
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, success
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
            if self.metrics is not None:
                self.metrics.observe_linker_offload_duration(now - pending.queued_at)
                if not success:
                    self.metrics.increment_linker_failures("offload")
        if self.metrics is not None and successes:
            self.metrics.set_linker_offloads_in_flight(len(self.pending_offloads))

    # ---- PP offload consensus ----
    # Unlocking on a stage-local ACK would let the stages evict differently, so
    # PP0 commits only the offloads every rank of every stage acked.

    def _committed_offload_seq(self) -> int:
        return self.next_offload_seq - len(self.pending_offloads)

    def publish_completed_offloads(self) -> None:
        count = self.num_completed_offloads()
        seq = self._committed_offload_seq() + len(self.acked_offloads)
        for _ in range(count):
            success = self.cache_linker.pop_completed_offload()
            self.acked_offloads.append(success)
            self.pp_offload_store[seq] = int(success)
            seq += 1

    def pp_offload_consensus(self) -> tuple[int, int]:
        # PP0 only: (count, success bitmask) of the oldest offloads every stage acked.
        count = 0
        mask = 0
        seq = self._committed_offload_seq()
        for index in range(min(len(self.acked_offloads), PP_OFFLOAD_COMMIT_LIMIT)):
            values = self.pp_offload_store.collect(seq + index)
            if any(value is None for value in values):
                break
            if all(values):
                mask |= 1 << index
            count += 1
        return count, mask

    def commit_pp_offloads(self, count: int, mask: int) -> None:
        assert count <= len(self.acked_offloads)
        seq = self._committed_offload_seq()
        for index in range(count):
            self.pp_offload_store.pop(seq + index)
        del self.acked_offloads[:count]
        self.commit_completed_offloads(
            [bool(mask >> index & 1) for index in range(count)]
        )

    def start_layer_wise_loading(self) -> int:
        self.inflight_load_index = self.cache_linker.start_layer_wise_loading()
        return self.inflight_load_index

    def finish_loads(self, reqs: Optional[Sequence[Req]] = None) -> list[str]:
        """Wait for the loads of the batch that just ran; return the rids whose
        KV did not land, identically on every rank of this stage.

        Runs after that batch's forward, so no slot it wrote to has been freed
        or inserted yet. Every rank holds the same ``inflight_load_rids``
        because ``match`` reduces the hit across ranks, so either all ranks or
        none enter the reduction. The verdict is reduced because an MLA dedup
        peer only receives the broadcast and never sees the source's error.

        With ``reqs`` (a PP verdict batch) every rank votes once per batch row,
        so the verdict has the same shape on every stage.
        """
        rids, self.inflight_load_rids = self.inflight_load_rids, []
        if reqs is None and not rids:
            return []
        index, self.inflight_load_index = self.inflight_load_index, -1
        failed = set(rids) & self.rejected_pp_loads
        self.rejected_pp_loads.difference_update(failed)
        uncertain_err: UncertainCopyError | None = None
        if index >= 0:
            start = time.perf_counter()
            try:
                if not self.cache_linker.finish_layer_wise_loading(index):
                    failed.update(rids)
            except UncertainCopyError as error:
                uncertain_err = error
                failed.update(rids)
            finish_wait = time.perf_counter() - start
            counter = self.cache_linker.layer_done_counter
            forward_wait = (
                counter.pop_blocked_seconds(index)
                if isinstance(counter, LayerWiseLoadCounter)
                else None
            )
            if self.metrics is not None:
                self.metrics.observe_linker_load_waits(forward_wait, finish_wait)
        rows = rids if reqs is None else [req.rid for req in reqs]
        local_uncertain = uncertain_err is not None or self.cache_linker.fail_stopped
        landed = torch.tensor(
            [-1 if local_uncertain else int(rid not in failed) for rid in rows],
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        verdicts = landed.tolist()
        if any(v < 0 for v in verdicts):
            for rid in rids:
                self.private_load_indices.pop(rid, None)
            raise (
                uncertain_err
                or UncertainCopyError(
                    "External linker layer-wise load ended in uncertain device state on one or more ranks"
                )
            )
        failures = [rid for rid, ok in zip(rows, verdicts) if not ok]
        loaded_tokens = 0
        for rid in rids:
            indices = self.private_load_indices.pop(rid, None)
            if indices is not None and rid not in failures:
                loaded_tokens += len(indices)
        if self.metrics is not None:
            if loaded_tokens:
                self.metrics.increment_linker_load_tokens(loaded_tokens, "layer_wise")
            if failures:
                self.metrics.increment_linker_failures("load", len(failures))
        if failures:
            logger.error(
                "External linker load failed; aborting %d request(s): %s",
                len(failures),
                failures,
            )
        return failures

    # ---- lifecycle ----

    def reset(self) -> None:
        self.drain_all_eviction_offloads(allow_uncertain=True)
        self.cache_linker.reset()
        self._clear_state()

    def _clear_state(self) -> None:
        self.drain_all_eviction_offloads(allow_uncertain=True)
        self._write_back_inflight_ready.clear()
        self._write_back_skip_keys.clear()
        self._next_evict_offload_seq = 0
        self._local_finalized_evict_seq = 0
        self._committed_evict_offload_seq = 0
        for request, state in list(self.prefetches.items()):
            state.stop_reason = state.stop_reason or "released"
            self._finish_prefetch(
                request, publish=False, global_uncertain=self.cache_linker.fail_stopped
            )
        self.hit_markers.clear()
        self.inflight_load_rids.clear()
        self.rejected_pp_loads.clear()
        self.private_load_indices.clear()
        self.inflight_load_index = -1
        if self.pp_offload_store is not None:
            for seq in range(self._committed_offload_seq(), self.next_offload_seq):
                self.pp_offload_store.pop(seq)
        self.acked_offloads.clear()
        self._finish_publications(len(self.pending_publications))
        for pending in self.pending_offloads:
            if self.cache_linker.fail_stopped:
                logger.error(
                    "Skipping pending offload unlock during clear after uncertain device copy"
                )
                continue
            self.cache.tree_core.finish_external_linker_offload(
                pending.publish_node_ids, pending.lock_node_id, False
            )
            self.cache.dec_lock_ref(pending.lock_node_id, pending.lock_params)
        self.pending_offloads.clear()
        if self.metrics is not None:
            self.metrics.set_linker_offloads_in_flight(0)

    def release_request(self, request: CacheRequestHandle) -> None:
        rid = request.rid
        self.hit_markers.pop(rid, None)
        if not self.cache_linker.fail_stopped:
            self.cache_linker.release_lookup_lease(rid)
        self.cache.prefetch_rejected_tokens_by_reqid.pop(request, None)
        state = self.prefetches.get(request)
        if state is not None:
            state.released = True
        self._cancel_prefetch(request, reason="released")
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and (
            rid in self.rejected_pp_loads or self.cache_linker.cancel_queued_load(rid)
        ):
            self.rejected_pp_loads.discard(rid)
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.drain_all_eviction_offloads(allow_uncertain=True)
        self.cache_linker.close()
        self._clear_state()
        self.cache.tree_core.enable_external_cache_linker = False
        self.cache.write_through_threshold = self.saved_write_through_threshold

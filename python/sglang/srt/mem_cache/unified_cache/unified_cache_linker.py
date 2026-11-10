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
* ``_prefetch_kvcache`` -> queue-time store-DRAM or full-layer device prefetch
* ``init_load_back``    -> :meth:`UnifiedCacheLinkerWrapper.load_back`
* ``check_hicache_events`` -> poll offloads and queued prefetch readiness
* ``BackupKV`` actions  -> :meth:`UnifiedCacheLinkerWrapper.offload_nodes`

A layer-wise load lands in device slots private to the loading request and joins the tree
only when that request inserts it like any computed KV. A failed load therefore
reaches nothing but its own requests, which the scheduler aborts.
Prefetch publishes complete KV before admission and recomputes failed reads.
"""

from __future__ import annotations

import inspect
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, NamedTuple, Optional

import msgspec
import torch

from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefParams,
    InsertParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    ExternalLinkerLoadPhase,
    LinkerTransferPhase,
    TreeComponent,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.runtime_context import get_context, get_disagg
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.utils import get_device_module

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import NodeId
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)
device_module = get_device_module()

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

    def wait(self, stream: torch.cuda.Stream) -> None:
        stream.wait_event(self.indices_ready)
        if self.forward_done is not None:
            stream.wait_event(self.forward_done)


class PrefetchStatus(Enum):
    READY = "ready"
    PENDING = "pending"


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
    prefetch_policy = "timeout"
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

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Read all layers; the future completes after all device writes stop."""
        return None

    @abstractmethod
    def lookup(
        self, rid: str, transfers: list[PoolTransfer], prefetch: bool = False
    ) -> list[int]:
        """Return every prefix length (in pages) that is fully restorable.

        A length is included only when *all* pools satisfy their hit policy at
        that exact boundary (contiguous prefix pools, plus each trailing-window
        pool's window ending there). Trailing-window state (SWA / compress
        state) only exists at offloaded node boundaries, so the set is sparse
        and generally non-contiguous -- returning just the local maximum would
        let the tree pick a length that is invalid on another rank.

        When ``prefetch`` is True, backends with a multi-tier store may start an
        asynchronous promotion into store DRAM for matched pages.

        Local to this rank; the tree intersects the sets across ranks.
        """

    def prefetch_status(self, rid: str) -> PrefetchStatus:
        """Return whether a queued store-memory prefetch for ``rid`` is ready."""
        return PrefetchStatus.READY

    def cancel_prefetch(self, rid: str) -> None:
        """Drop backend tracking for a queued store-memory prefetch."""
        pass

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

    @abstractmethod
    def offload(
        self, transfers: list[PoolTransfer], session_id: Optional[str] = None
    ) -> bool:
        """Queue every transfer for atomic persistence.

        ``session_id`` names the session whose insert produced the transfers,
        when known; backends may attribute the stored objects to it.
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


@dataclass
class _ExternalCachePrefetch:
    key: RadixKey
    anchor_node_id: NodeId
    anchor_lock: DecLockRefParams
    req: Req
    component_transfers: list[tuple[TreeComponent, PoolTransfer]]
    future: Future[bool] | None = None
    timeout_s: float = 0.0
    wait_started: float | None = None
    discard: bool = False
    # Outcome label when it ends unpublished for a known reason; "failed" otherwise.
    stop_reason: str = ""


class _QueuedStorePrefetch(msgspec.Struct):
    rid: str
    timeout_s: float
    wait_started: float | None = None


class _PendingOffload(NamedTuple):
    lock_node_id: NodeId
    lock_params: DecLockRefParams
    publish_node_ids: list[NodeId]
    queued_at: float


class UnifiedCacheLinkerWrapper:
    """Drives an external KV store on behalf of one :class:`UnifiedRadixCache`."""

    def __init__(
        self,
        cache: UnifiedRadixCache,
        cache_linker: UnifiedCacheLinker,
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
        lookup_params = inspect.signature(cache_linker.lookup).parameters
        self._lookup_accepts_prefetch = "prefetch" in lookup_params or any(
            param.kind == inspect.Parameter.VAR_KEYWORD
            for param in lookup_params.values()
        )
        # rid -> what match found, consumed by the next init_load_back.
        self.hit_markers: dict[str, ExternalCacheHitMarker] = {}
        self.prefetches: dict[CacheRequestHandle, _ExternalCachePrefetch] = {}
        self.store_prefetches: dict[CacheRequestHandle, _QueuedStorePrefetch] = {}
        # the batch starts; finish_loads consumes both after its forward.
        self.inflight_load_rids: list[str] = []
        # Loaded tails stay outside the tree until their forward completes.
        self.private_load_indices: dict[str, torch.Tensor] = {}
        self.inflight_load_index = -1
        # Offloads in flight, each holding a lock on its node until it lands.
        self.pending_offloads: list[_PendingOffload] = []
        # Page-aligned radix-key prefix excluded from offload during an insert.
        self.offload_skip_prefix_len = 0

        cache.tree_core.enable_external_cache_linker = True
        self.saved_write_through_threshold = cache.write_through_threshold
        cache.write_through_threshold = 1
        self.metrics = cache.metrics_collector
        if self.metrics is not None:
            self.metrics.init_linker_metrics()

    @property
    def layer_done_counter(self) -> object:
        return self.cache_linker.layer_done_counter

    def has_hit(self, rid: str) -> bool:
        return rid in self.hit_markers

    def has_pending_prefetches(self) -> bool:
        return bool(self.prefetches or self.store_prefetches)

    def _lookup(
        self, rid: str, transfers: list[PoolTransfer], *, prefetch: bool = False
    ) -> list[int]:
        if prefetch and self._lookup_accepts_prefetch:
            return self.cache_linker.lookup(rid, transfers, prefetch=True)
        return self.cache_linker.lookup(rid, transfers)

    # ---- match: probe the remote store and report host_hit_length ----

    def match(self, key: RadixKey, req: Req, result: MatchResult) -> MatchResult:
        cache = self.cache
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        page = cache.page_size
        device_hit_len = result.device_prefix_len
        if self.load_mode == "prefetch":
            # Prefetch is issued on enqueue; only completed GPU KV is matchable.
            return result
        if device_hit_len >= len(key):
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
        by_pool = {transfer.name: transfer for transfer in lookup_transfers}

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
        if hit_pages == 0:
            return result
        hit_tokens = hit_pages * page

        # Mamba keeps a single state slot per node, so a hit is worth one slot.
        mamba_host_hit_length = 1 if PoolName.MAMBA in by_pool else 0

        self.hit_markers[req.rid] = ExternalCacheHitMarker(
            tail_hashes=list(tail_hashes[:hit_pages]),
            device_hit_len=device_hit_len,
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
            window_host_hit_lengths=window_hits,
            mamba_host_hit_length=max(
                result.mamba_host_hit_length, mamba_host_hit_length
            ),
        )

    def prefetch(self, req: Req) -> None:
        if self.load_mode == "prefetch":
            self._prefetch_to_device(req)
        elif self.load_mode == "layer_wise":
            self._prefetch_to_store_memory(req)

    def _prefetch_to_device(self, req: Req) -> None:
        """Stage a queued request; publish only after all ranks succeed."""
        request = req.cache_request_handle
        for previous in self.prefetches:
            if previous.rid == request.rid and previous != request:
                self._cancel_prefetch(previous, reason="released")
        if self.cache.disable or request in self.prefetches:
            return
        req.init_next_round_input(self.cache, cow_mamba=False)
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
        try:
            # TODO: Run storage lookup asynchronously to avoid blocking scheduling.
            restorable = self._lookup(req.rid, lookups)
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            restorable = []
        pages, _ = self._sync_restorable_prefix(
            restorable, num_pages=len(hashes), device_hit_pages=0
        )
        self._record_lookup(len(hashes) * page, pages * page)
        if not pages:
            return
        end = start + pages * page
        state = _ExternalCachePrefetch(
            key[:end],
            req.last_node,
            self.cache.inc_lock_ref(req.last_node).to_dec_params(),
            req,
            [],
            timeout_s=self.cache.prefetch_timeout_base
            + len(hashes) * self.cache.prefetch_timeout_per_page,
        )
        self.prefetches[request] = state
        try:
            if self._lease_agreed_prefix(
                rid=req.rid, hashes=hashes, restorable=restorable, pages=pages
            ):
                for component in self._components:
                    transfer = component.build_external_linker_transfer(
                        LinkerTransferPhase.LOAD, None, hashes[:pages]
                    )
                    if transfer is None:
                        break
                    state.component_transfers.append((component, transfer))
                if len(state.component_transfers) == len(self._components):
                    state.future = self.cache_linker.prefetch(
                        [t for _, t in state.component_transfers]
                    )
        except Exception:
            logger.warning("External linker prefetch submission failed", exc_info=True)
        accepted = torch.tensor([state.future is not None], dtype=torch.int)
        self.cache._all_reduce_attn_groups(accepted, torch.distributed.ReduceOp.MIN)
        if not accepted.item():
            state.stop_reason = "rejected"
            self._cancel_prefetch(request)
            self.check_prefetch_events()

    def _prefetch_to_store_memory(self, req: Req) -> None:
        """Promote SSD-only KV hits into the external store's DRAM while queued."""
        request = req.cache_request_handle
        for previous in list(self.store_prefetches):
            if previous.rid == request.rid and previous != request:
                self._cancel_store_prefetch(previous)
        if (
            self.cache.disable
            or self.cache.pp_size > 1
            or request in self.store_prefetches
            or req.rid in self.hit_markers
        ):
            return
        if (
            get_context().is_config_namespace_published("disagg")
            and get_disagg().disaggregation_mode == "decode"
        ):
            return
        if (
            self.cache.session.will_lend_record(req)
            or req.positional_embed_overrides is not None
        ):
            return
        if req.is_dllm():
            req._init_fill_ids_for_dllm()
        else:
            req.refresh_fill_ids()
        token_ids = req.full_untruncated_fill_ids
        key_limit = req._compute_max_prefix_len(len(token_ids))
        reprefill_tail = self.cache.window_reprefill_tail_tokens(req)
        if reprefill_tail:
            tail_limit = max(0, len(token_ids) - reprefill_tail)
            key_limit = tail_limit if key_limit is None else min(key_limit, tail_limit)
        key = RadixKey.from_req(
            req,
            token_ids,
            limit=key_limit,
        )
        # Match only the device tree here (req=None skips match()) so enqueue
        # probes the external store once, with prefetch=True.
        result = self.cache.match_prefix(MatchPrefixParams(key=key, cow_mamba=False))
        if is_virtual_node(result.last_device_node):
            return
        key, _ = key.maybe_to_bigram_view(self.cache.tree_core.is_eagle)
        if result.device_prefix_len >= len(key):
            return
        tail_hashes = self._tail_hashes(key, result, result.device_prefix_len)
        if not tail_hashes:
            return
        lookups = [
            c.build_external_linker_transfer(
                LinkerTransferPhase.LOOKUP, None, tail_hashes
            )
            for c in self._components
        ]
        if any(t is None for t in lookups):
            return
        try:
            restorable = self._lookup(req.rid, lookups, prefetch=True)
        except Exception:
            logger.warning("External linker prefetch lookup failed", exc_info=True)
            if self.metrics is not None:
                self.metrics.increment_linker_failures("lookup")
            restorable = []
        pages, longest_pages = self._sync_restorable_prefix(
            restorable, num_pages=len(tail_hashes), device_hit_pages=0
        )
        page = self.cache.page_size
        self._record_lookup(len(tail_hashes) * page, pages * page)
        if not pages or self.cache.prefetch_stop_policy == "best_effort":
            self.cache_linker.cancel_prefetch(req.rid)
            return
        try:
            leased = (
                self._lease_agreed_prefix(
                    rid=req.rid,
                    hashes=tail_hashes,
                    restorable=restorable,
                    pages=pages,
                    prefetch=True,
                )
                if pages < longest_pages
                else True
            )
            ready = (not leased) or (
                self.cache_linker.prefetch_status(req.rid) == PrefetchStatus.READY
            )
        except Exception:
            logger.warning(
                "External linker prefetch status check failed", exc_info=True
            )
            leased = True
            ready = True
        verdict = torch.tensor([int(leased), int(ready)], dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
        all_leased, all_ready = verdict.tolist()
        if not all_leased or all_ready:
            self.cache_linker.cancel_prefetch(req.rid)
            return
        self.store_prefetches[request] = _QueuedStorePrefetch(
            rid=req.rid,
            timeout_s=self.cache.prefetch_timeout_base
            + pages * self.cache.prefetch_timeout_per_page,
        )

    def check_prefetch_progress(self, request: CacheRequestHandle) -> bool:
        store_state = self.store_prefetches.get(request)
        if store_state is not None:
            if self.cache.prefetch_stop_policy == "best_effort":
                self._cancel_store_prefetch(request)
                return True
            if store_state.wait_started is None:
                store_state.wait_started = time.perf_counter()
            return False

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
        # Consume any fully completed read before stopping. Running reads keep
        # their private slots until every rank has stopped writing to them.
        self.check_prefetch_events()
        state = self.prefetches.get(request)
        if state is not None and not state.stop_reason:
            state.stop_reason = "stopped"
        self._cancel_prefetch(request)
        return True

    def _cancel_prefetch(self, request: CacheRequestHandle, reason: str = "") -> None:
        state = self.prefetches.get(request)
        if state is not None:
            if reason and not state.stop_reason:
                state.stop_reason = reason
            state.discard = True
            if state.future is not None:
                state.future.cancel()

    def _cancel_store_prefetch(self, request: CacheRequestHandle) -> None:
        state = self.store_prefetches.pop(request, None)
        if state is not None:
            self.cache_linker.cancel_prefetch(state.rid)

    def prefetch_size(self, pool: PoolName) -> int:
        """Device slots still owned by prefetch, including discarded writes."""
        return sum(
            len(transfer.device_indices)
            for state in self.prefetches.values()
            for _, transfer in state.component_transfers
            if transfer.name == pool and transfer.device_indices is not None
        )

    def check_prefetch_events(self) -> None:
        self._check_device_prefetch_events()
        self._check_store_prefetch_events()

    def _check_device_prefetch_events(self) -> None:
        if not self.prefetches:
            return
        pending = list(self.prefetches.items())
        progress = []
        for _, state in pending:
            future = state.future
            done = future is None or future.done()
            landed = False
            try:
                if done and future is not None and not future.cancelled():
                    landed = future.result() is True
            except Exception:
                logger.warning("External linker prefetch failed", exc_info=True)
            progress.append([done, landed and not state.discard])
        # Keep the same operation order on every rank, including discarded
        # reads. Local cancellation must not change collective participation.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        for (request, _), (done, landed) in zip(pending, verdicts.tolist()):
            if done:
                self._finish_prefetch(request, publish=bool(landed))

    def _check_store_prefetch_events(self) -> None:
        if not self.store_prefetches:
            return
        pending = list(self.store_prefetches.items())
        policy = self.cache.prefetch_stop_policy
        now = time.perf_counter() if policy == "timeout" else 0.0
        progress = []
        for _, state in pending:
            try:
                ready = (
                    self.cache_linker.prefetch_status(state.rid) == PrefetchStatus.READY
                )
            except Exception:
                logger.warning(
                    "External linker prefetch status check failed", exc_info=True
                )
                ready = True
            expired = (
                policy == "timeout"
                and state.wait_started is not None
                and now - state.wait_started > state.timeout_s
            )
            progress.append([int(ready), int(not expired)])
        # MIN across ranks yields (all_ready, none_expired) in a single collective.
        verdicts = torch.tensor(progress, dtype=torch.int)
        self.cache._all_reduce_attn_groups(verdicts, torch.distributed.ReduceOp.MIN)
        for (request, state), (all_ready, none_expired) in zip(
            pending, verdicts.tolist()
        ):
            if all_ready or not none_expired or policy == "best_effort":
                self.store_prefetches.pop(request, None)
                self.cache_linker.cancel_prefetch(state.rid)

    def _finish_prefetch(self, request: CacheRequestHandle, *, publish: bool) -> None:
        state = self.prefetches.pop(request, None)
        if state is None:
            return
        # Event polling or reset/close has already quiesced every device writer.
        if state.future is not None:
            assert state.future.done()
        end = len(state.key)
        if self.metrics is not None:
            outcome = "published" if publish else (state.stop_reason or "failed")
            self.metrics.increment_linker_prefetch_requests(outcome)
        try:
            if not publish:
                self._update_load(
                    ExternalLinkerLoadPhase.ABORT, None, state.component_transfers, end
                )
                return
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
        leased = torch.tensor(
            self._lease_agreed_prefix(
                rid=rid, hashes=hashes, restorable=restorable, pages=pages
            ),
            dtype=torch.int,
        )
        self.cache._all_reduce_attn_groups(leased, torch.distributed.ReduceOp.MIN)
        return pages if leased.item() else 0

    def _lease_agreed_prefix(
        self,
        *,
        rid: str,
        hashes: list[str],
        restorable: list[int],
        pages: int,
        prefetch: bool = False,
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
        hits = (
            self._lookup(rid, lookups, prefetch=True)
            if prefetch
            else self.cache_linker.lookup(rid=rid, transfers=lookups)
        )
        return pages in hits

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
        for handle, state in list(self.store_prefetches.items()):
            if state.rid == req.rid:
                self.store_prefetches.pop(handle, None)
        self.cache_linker.cancel_prefetch(req.rid)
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
        try:
            queued = self.cache_linker.load(
                req.rid, [transfer for _, transfer in component_transfers]
            )
        except BaseException:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            raise
        if not queued:
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, component_transfers, prefix_len
            )
            return 0, req.last_node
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

    def offload_nodes(self, node_ids: Sequence[NodeId]) -> None:
        """Persist a write-through chain, skipping nodes already in the store."""
        for node_id in node_ids:
            transfers = self.cache.tree_core.build_external_linker_offload_transfers(
                node_id
            )
            if transfers is None:
                continue
            if self.kv_sharded:
                start_owner = self.cache.tree_core.rotation_phase_of(node_id)
                transfers = [
                    (
                        replace(t, start_owner=start_owner)
                        if t.name == PoolName.KV
                        else t
                    )
                    for t in transfers
                ]
            if self._skipped_windows:
                skipped = {window.pool_name for window in self._skipped_windows}
                transfers = [t for t in transfers if t.name not in skipped]
            if self.offload_skip_prefix_len:
                transfers = self._drop_offload_skip_prefix(node_id, transfers)
                if transfers is None:
                    continue
            self._offload_node(node_id, transfers)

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
            self.cache_linker.num_completed_offloads(), len(self.pending_offloads)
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

    def start_layer_wise_loading(self) -> int:
        self.inflight_load_index = self.cache_linker.start_layer_wise_loading()
        return self.inflight_load_index

    def finish_loads(self) -> list[str]:
        """Wait for the loads of the batch that just ran; return the rids whose
        KV did not land, identically on every rank.

        Runs after that batch's forward, so no slot it wrote to has been freed
        or inserted yet. Every rank holds the same ``inflight_load_rids``
        because ``match`` reduces the hit across ranks, so either all ranks or
        none enter the reduction. The verdict is reduced because an MLA dedup
        peer only receives the broadcast and never sees the source's error.
        """
        rids, self.inflight_load_rids = self.inflight_load_rids, []
        if not rids:
            return []
        index, self.inflight_load_index = self.inflight_load_index, -1
        start = time.perf_counter()
        landed = torch.tensor(
            [int(self.cache_linker.finish_layer_wise_loading(index))],
            dtype=torch.int,
        )
        finish_wait = time.perf_counter() - start
        counter = self.cache_linker.layer_done_counter
        forward_wait = (
            counter.pop_blocked_seconds(index)
            if isinstance(counter, LayerWiseLoadCounter)
            else None
        )
        if self.metrics is not None:
            self.metrics.observe_linker_load_waits(forward_wait, finish_wait)
        self.cache._all_reduce_attn_groups(landed, torch.distributed.ReduceOp.MIN)
        loaded_tokens = 0
        for rid in rids:
            indices = self.private_load_indices.pop(rid, None)
            if self.metrics is not None and indices is not None:
                loaded_tokens += len(indices)
        if landed.item():
            if self.metrics is not None:
                self.metrics.increment_linker_load_tokens(loaded_tokens, "layer_wise")
            return []
        logger.error(
            "External linker load failed; aborting %d request(s): %s", len(rids), rids
        )
        if self.metrics is not None:
            self.metrics.increment_linker_failures("load", len(rids))
        return rids

    # ---- lifecycle ----

    def reset(self) -> None:
        self.cache_linker.reset()
        self._clear_state()

    def _clear_state(self) -> None:
        for request, state in list(self.prefetches.items()):
            state.stop_reason = state.stop_reason or "released"
            self._finish_prefetch(request, publish=False)
        for request in list(self.store_prefetches):
            self._cancel_store_prefetch(request)
        self.hit_markers.clear()
        self.inflight_load_rids.clear()
        self.private_load_indices.clear()
        self.inflight_load_index = -1
        for pending in self.pending_offloads:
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
        self._cancel_prefetch(request, reason="released")
        self._cancel_store_prefetch(request)
        self.cache_linker.cancel_prefetch(rid)
        # A queued load targets slots the request owns and is about to free.
        # A started one is finished by finish_loads before anything is freed.
        if rid in self.inflight_load_rids and self.cache_linker.cancel_queued_load(rid):
            self.inflight_load_rids.remove(rid)
            self.private_load_indices.pop(rid, None)

    def close(self) -> None:
        self.cache_linker.close()
        self._clear_state()
        self.cache.tree_core.enable_external_cache_linker = False
        self.cache.write_through_threshold = self.saved_write_through_threshold

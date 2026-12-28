"""Tiered Supernode KV-sharing linker composing peer L1 and fallback L3 linkers.

Configures:
- Optional peer L1 tier (generic :class:`PeerTier` over any configured
  :class:`PeerTransport` such as NVLink IPC/FABRIC or a dynamic AMD/RDMA
  transport; ``none`` to disable).
- Optional ordered fallback ``UnifiedCacheLinker`` tiers via:
  - ``fallback_linkers``: list of ``{"backend": "mooncake" | "mori" | "dynamic",
    "config": {...}, "offload": bool}`` specs (faster tier first).
  - ``fallback_linker``: single spec shorthand.
  - ``mooncake``: backward-compatible shorthand for a single Mooncake fallback.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.supernode.peer import PeerTier, create_peer_tier
from sglang.srt.mem_cache.unified_cache.linker_config import parse_supernode_fallbacks
from sglang.srt.mem_cache.unified_cache.linker_factory import (
    create_unified_cache_linker,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PrefetchLookupResult,
    PrefetchSubmitFn,
    UnifiedCacheLinker,
)

logger = logging.getLogger(__name__)

# Arbitrary concurrency bounds for background peer/fallback lookup probes.
_LOOKUP_WORKER_THREADS = 4
_MAX_INFLIGHT_LOOKUPS = 32


def _create_fallback_linkers(
    server_args,
    params,
    components,
    specs: list[dict[str, Any]],
    forward_stream=None,
) -> tuple[tuple[UnifiedCacheLinker, ...], UnifiedCacheLinker | None]:
    linkers: list[UnifiedCacheLinker] = []
    offload_flags: list[bool | None] = []
    for spec in specs:
        backend = spec.get("backend")
        if not isinstance(backend, str) or not backend.strip():
            raise ValueError("Each fallback linker spec requires a non-empty 'backend'")
        raw_cfg = spec.get("config") or {}
        if not isinstance(raw_cfg, dict):
            raise ValueError(
                f"Fallback linker {backend!r} 'config' must be a JSON object"
            )
        offload_flag = spec.get("offload")
        if offload_flag is not None and not isinstance(offload_flag, bool):
            raise ValueError(f"Fallback linker {backend!r} 'offload' must be a boolean")
        linker = create_unified_cache_linker(
            server_args,
            params,
            backend=backend,
            config={**raw_cfg, "load_mode": "prefetch"},
            components=components,
            forward_stream=forward_stream,
        )
        linkers.append(linker)
        offload_flags.append(offload_flag)

    explicit_offload = [
        linker
        for linker, flag in zip(linkers, offload_flags, strict=True)
        if flag is True
    ]
    if len(explicit_offload) > 1:
        raise ValueError("At most one fallback linker may enable offload")
    if explicit_offload:
        offload_linker = explicit_offload[0]
    elif linkers and offload_flags[0] is not False:
        offload_linker = linkers[0]
    else:
        offload_linker = None
    return tuple(linkers), offload_linker


class SupernodeLinker(UnifiedCacheLinker):
    """Composable multi-tier prefetch linker combining peer L1 and fallback tiers."""

    load_mode = "prefetch"
    supported_load_modes = ("prefetch",)
    prefetch_async_lookup = True
    publishes_inserted_kv = True
    supports_peer_hint = True

    def __init__(
        self, server_args, params, components, extra_config, forward_stream=None
    ):
        config = extra_config
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        self.enabled = config.get("enabled", True)
        self.max_prefetch_tokens = int(config.get("max_prefetch_tokens", 524288))
        if self.max_prefetch_tokens < self.page_size:
            raise ValueError("Supernode requires a positive prefetch budget")

        self.peer_tier: PeerTier | None = create_peer_tier(
            server_args,
            params,
            components=components,
            config=config,
            record_transfer_ready=self.record_transfer_ready,
            forward_stream=forward_stream,
        )
        fallback_specs = parse_supernode_fallbacks(config)
        self.fallback_linkers, self.offload_linker = _create_fallback_linkers(
            server_args,
            params,
            components=components,
            specs=fallback_specs,
            forward_stream=forward_stream,
        )
        if self.peer_tier is None and not self.fallback_linkers:
            raise ValueError(
                "SupernodeLinker requires at least one peer tier or fallback linker"
            )

        self.publishes_inserted_kv = self.peer_tier is not None
        self.supports_peer_hint = self.peer_tier is not None
        self.refresh_device_hits = any(
            fallback.refresh_device_hits for fallback in self.fallback_linkers
        )
        self.supernode_domain = (
            self.peer_tier.domain if self.peer_tier is not None else None
        )
        primary = (
            self.peer_tier if self.peer_tier is not None else self.fallback_linkers[0]
        )
        self.pools = primary.pools
        self.layer_done_counter = primary.layer_done_counter
        self.sources = self.peer_tier.sources if self.peer_tier is not None else ()
        self.source_count = len(self.sources) + len(self.fallback_linkers)

        self.lookup_workers = ThreadPoolExecutor(
            _LOOKUP_WORKER_THREADS, thread_name_prefix="supernode-lookup"
        )
        self.lookup_budget = threading.BoundedSemaphore(_MAX_INFLIGHT_LOOKUPS)

    @property
    def host_linker(self) -> UnifiedCacheLinker | None:
        return self.fallback_linkers[0] if self.fallback_linkers else None

    def pinned_slots(self, pool: PoolName) -> int:
        return self.peer_tier.pinned_slots(pool) if self.peer_tier is not None else 0

    def submit_lookup(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        peer_hint: str | None = None,
    ) -> Future[PrefetchLookupResult] | None:
        if not self.enabled or not self.source_count:
            return None
        hashes = next((t.keys for t in transfers if t.name == PoolName.KV), None)
        if not hashes or not self.lookup_budget.acquire(False):
            return None
        try:
            hashes = hashes[: self.max_prefetch_tokens // self.page_size]
            future = self.lookup_workers.submit(
                self._discover, rid, transfers, hashes, peer_hint
            )
        except BaseException:
            self.lookup_budget.release()
            raise
        future.add_done_callback(lambda _: self.lookup_budget.release())
        return future

    def _discover(
        self,
        rid: str,
        transfers: list[PoolTransfer],
        hashes: list[str],
        peer_hint: str | None,
    ) -> tuple[list[int], ...]:
        # Each source provides two rows: available_pages and valid_end_pages.
        hits: list[list[int]] = []
        if self.peer_tier is not None:
            for coverage in self.peer_tier.probe(hashes, peer_hint):
                hits.extend((coverage.available_pages, coverage.valid_end_pages))
        for fallback in self.fallback_linkers:
            try:
                coverage = fallback.lookup_coverage(transfers, hashes, rid=rid)
                hits.extend((coverage.available_pages, coverage.valid_end_pages))
            except Exception:
                logger.warning(
                    "Supernode fallback lookup failed for %s",
                    type(fallback).__name__,
                    exc_info=True,
                )
                hits.extend(([], []))
        return tuple(hits)

    @staticmethod
    def _suffix_ends(available: list[int], endpoints: list[int]) -> list[int]:
        # For each prefix length, find the last valid endpoint before the next gap.
        suffix_end = [0] * len(available)
        end = 0
        for page in range(len(available) - 1, 0, -1):
            if not available[page]:
                end = 0
            elif endpoints[page] and not end:
                end = page
            suffix_end[page - 1] = end
        return suffix_end

    def select_prefetch_path(
        self, result, num_pages, prefetch_size, reduce
    ) -> tuple[int, PrefetchSubmitFn]:
        pending_tokens = prefetch_size(PoolName.KV)
        affordable_pages = min(
            num_pages, (self.max_prefetch_tokens - pending_tokens) // self.page_size
        )
        mask = torch.zeros((2 * self.source_count, num_pages + 1), dtype=torch.int)
        if isinstance(result, tuple):
            for row, pages in zip(mask, result, strict=True):
                row[[page for page in pages if 0 < page <= affordable_pages]] = 1
        # A page or endpoint is usable only if every rank reports it.
        reduce(mask, torch.distributed.ReduceOp.MIN)
        rows = mask.tolist()

        # _discover lists peers first, then storage tiers. For each source,
        # even rows mark available pages and odd rows mark valid prefix ends.
        coverage = list(zip(rows[::2], rows[1::2], strict=True))
        num_peers = len(self.sources)
        storage_paths = [
            (linker, available, self._suffix_ends(available, endpoints))
            for linker, (available, endpoints) in zip(
                self.fallback_linkers, coverage[num_peers:], strict=True
            )
        ]

        total_pages = peer_pages = 0
        peer_index = None
        suffix_linker = None
        # A zero-length peer prefix means storage must start at page 1.
        for linker, _, suffix_end in storage_paths:
            if suffix_end[0] > total_pages:
                total_pages = suffix_end[0]
                suffix_linker = linker

        for peer, (covered, endpoints) in enumerate(coverage[:num_peers]):
            contiguous_pages = 0
            for page in range(1, num_pages + 1):
                if not covered[page]:
                    break
                contiguous_pages = page

            # Prefer a peer-only read on ties. A storage suffix must extend the prefix.
            for prefix_pages in range(contiguous_pages, 0, -1):
                if endpoints[prefix_pages] and prefix_pages >= total_pages:
                    total_pages = peer_pages = prefix_pages
                    peer_index = peer
                    suffix_linker = None
                for linker, _, suffix_end in storage_paths:
                    if suffix_end[prefix_pages] > total_pages:
                        total_pages = suffix_end[prefix_pages]
                        peer_pages = prefix_pages
                        peer_index = peer
                        suffix_linker = linker

        retry_linker = None
        if peer_pages:
            for linker, available, suffix_end in storage_paths:
                # Only the tier supplying the last page needs a valid endpoint.
                if peer_pages == total_pages:
                    can_retry = suffix_end[0] == total_pages
                else:
                    # Page numbers start at 1. The suffix supplies the endpoint,
                    # so the retry needs only pages 1 through peer_pages.
                    can_retry = all(available[1 : peer_pages + 1])
                if can_retry:
                    retry_linker = linker
                    break

        return total_pages, partial(
            self._prefetch,
            peer_index=peer_index,
            peer_pages=peer_pages,
            suffix_pages=total_pages - peer_pages,
            suffix_linker=suffix_linker,
            retry_linker=retry_linker,
        )

    def _prefetch(
        self,
        transfers: list[PoolTransfer],
        peer_index: int | None,
        peer_pages: int,
        suffix_pages: int,
        suffix_linker: UnifiedCacheLinker | None,
        retry_linker: UnifiedCacheLinker | None,
    ) -> Future[bool] | None:
        logger.debug(
            "Supernode prefetch plan: peer_tokens=%d fallback_tokens=%d fallback=%s",
            peer_pages * self.page_size,
            suffix_pages * self.page_size,
            type(suffix_linker).__name__ if suffix_linker is not None else None,
        )
        if peer_index is None:
            return suffix_linker.prefetch(transfers)

        if suffix_linker is None:
            peer_transfers = transfers
        else:
            peer_transfers, suffix_transfers = self._split_transfers(
                transfers, suffix_pages
            )

        try:
            peer_future = self.peer_tier.prefetch(peer_transfers, peer_index)
        except Exception:
            logger.warning("Supernode peer prefetch submission failed", exc_info=True)
            peer_future = None

        retry_peer = None
        if retry_linker is not None:
            retry_peer = partial(
                _submit_storage, retry_linker.prefetch_direct, peer_transfers
            )

        if suffix_linker is None:
            return _join_transfers(peer_future, retry_peer=retry_peer)

        suffix_future = _submit_storage(suffix_linker.prefetch, suffix_transfers)
        return _join_transfers(peer_future, suffix_future, retry_peer=retry_peer)

    def _split_transfers(
        self, transfers: list[PoolTransfer], suffix_pages: int
    ) -> tuple[list[PoolTransfer], list[PoolTransfer]]:
        peer_transfers, suffix_transfers = [], []
        for transfer in transfers:
            # Logical transfers cover a suffix of the selected prefix.
            cut = max(0, len(transfer.keys) - suffix_pages)
            slot = cut * self.pools[transfer.name].page_size
            if cut:
                peer_transfers.append(
                    replace(
                        transfer,
                        keys=transfer.keys[:cut],
                        device_indices=transfer.device_indices[:slot],
                    )
                )
            if cut < len(transfer.keys):
                suffix_transfers.append(
                    replace(
                        transfer,
                        keys=transfer.keys[cut:],
                        device_indices=transfer.device_indices[slot:],
                    )
                )
        return peer_transfers, suffix_transfers

    def eviction_scope(self, transfers: list[PoolTransfer]):
        if self.peer_tier is None:
            return super().eviction_scope(transfers)
        return self.peer_tier.guard.eviction_scope(transfers)

    def publish_inserted_kv(self, transfers: list[PoolTransfer]) -> Future[None] | None:
        if self.peer_tier is None:
            return None
        return self.peer_tier.publish_inserted_kv(transfers)

    def refresh_leases(self, transfers: list[PoolTransfer]) -> None:
        for fallback in self.fallback_linkers:
            if fallback.refresh_device_hits:
                fallback.refresh_leases(transfers)

    def offload(self, transfers, session_id=None) -> bool:
        return self.offload_linker is not None and self.offload_linker.offload(
            transfers, session_id=session_id
        )

    def num_completed_offloads(self) -> int:
        return (
            self.offload_linker.num_completed_offloads()
            if self.offload_linker is not None
            else 0
        )

    def pop_completed_offload(self) -> bool:
        return self.offload_linker.pop_completed_offload()

    def lookup(self, rid, transfers):
        return []

    def load(self, rid, transfers):
        return False

    def start_layer_wise_loading(self):
        return -1

    def finish_layer_wise_loading(self, counter_index):
        return True

    def cancel_queued_load(self, rid):
        return False

    def reset(self) -> None:
        self.lookup_workers.shutdown(cancel_futures=True)
        if self.peer_tier is not None:
            self.peer_tier.reset()
        for fallback in self.fallback_linkers:
            fallback.reset()
        self.lookup_workers = ThreadPoolExecutor(
            _LOOKUP_WORKER_THREADS, thread_name_prefix="supernode-lookup"
        )

    def close(self) -> None:
        self.lookup_workers.shutdown(cancel_futures=True)
        if self.peer_tier is not None:
            self.peer_tier.close()
        for fallback in self.fallback_linkers:
            fallback.close()


def _submit_storage(
    submit: PrefetchSubmitFn, transfers: list[PoolTransfer]
) -> Future[bool] | None:
    try:
        return submit(transfers)
    except Exception:
        logger.warning("Supernode storage prefetch submission failed", exc_info=True)
        return None


_RetryPeer = Callable[[], Future[bool] | None]


class _PrefetchFuture(Future[bool]):
    def __init__(self, pending: int, all_submitted: bool):
        super().__init__()
        self._pending = pending
        self._success = all_submitted
        self._lock = threading.Lock()
        self._discarded = threading.Event()
        self.set_running_or_notify_cancel()

    def cancel(self) -> bool:
        # Skip pending retries, but keep slots reserved until active writes finish.
        self._discarded.set()
        return False

    def finish(self, child: Future[bool], retry: _RetryPeer | None = None) -> None:
        try:
            success = child.result() is True
        except Exception:
            success = False

        if (
            not success
            and retry is not None
            and not child.cancelled()
            and not self._discarded.is_set()
        ):
            backup = retry()
            if backup is not None:
                # The retry takes the peer's place in the pending count.
                backup.add_done_callback(self.finish)
                return

        with self._lock:
            self._success &= success
            self._pending -= 1
            if not self._pending:
                self.set_result(self._success)


def _join_transfers(
    peer: Future[bool] | None,
    *suffix: Future[bool] | None,
    retry_peer: _RetryPeer | None = None,
) -> Future[bool] | None:
    if peer is None and retry_peer is not None:
        peer = retry_peer()
        retry_peer = None
    if not suffix and retry_peer is None:
        return peer

    transfers = (peer, *suffix)
    pending = sum(future is not None for future in transfers)
    if not pending:
        return None
    # A missing submission fails the plan, but other writes must still finish.
    result = _PrefetchFuture(pending, all_submitted=pending == len(transfers))
    if peer is not None:
        peer.add_done_callback(partial(result.finish, retry=retry_peer))
    for child in suffix:
        if child is not None:
            child.add_done_callback(result.finish)
    return result

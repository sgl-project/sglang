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
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.supernode.peer import PeerTier, create_peer_tier
from sglang.srt.mem_cache.unified_cache.linker_factory import (
    create_unified_cache_linker,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    PrefetchLookupResult,
    PrefetchSubmitFn,
    UncertainCopyError,
    UnifiedCacheLinker,
)

logger = logging.getLogger(__name__)

# Arbitrary concurrency bounds for background peer/fallback lookup probes.
_LOOKUP_WORKER_THREADS = 4
_MAX_INFLIGHT_LOOKUPS = 32


def _parse_fallback_specs(config: dict[str, Any]) -> list[dict[str, Any]]:
    has_mooncake = config.get("mooncake") is not None
    has_single = config.get("fallback_linker") is not None
    has_list = config.get("fallback_linkers") is not None
    if sum((has_mooncake, has_single, has_list)) > 1:
        raise ValueError(
            "Configure at most one of 'mooncake', 'fallback_linker', or 'fallback_linkers'"
        )
    if has_mooncake:
        mooncake_cfg = config["mooncake"]
        if not isinstance(mooncake_cfg, dict):
            raise ValueError("Supernode 'mooncake' config must be a JSON object")
        return [{"backend": "mooncake", "config": dict(mooncake_cfg)}]
    if has_single:
        spec = config["fallback_linker"]
        if not isinstance(spec, dict):
            raise ValueError("Supernode 'fallback_linker' must be a JSON object")
        return [spec]
    if has_list:
        specs = config["fallback_linkers"]
        if not isinstance(specs, list) or not all(isinstance(s, dict) for s in specs):
            raise ValueError(
                "Supernode 'fallback_linkers' must be a list of JSON objects"
            )
        return list(specs)
    return []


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
        fallback_specs = _parse_fallback_specs(config)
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
        self.supernode_domain = (
            self.peer_tier.domain if self.peer_tier is not None else None
        )
        self.wants_prefix_touch = bool(
            self.offload_linker is not None and self.offload_linker.wants_prefix_touch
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
    def _fallback_suffix_ends(
        rows: list[list[int]],
        num_peers: int,
        num_fallbacks: int,
        num_pages: int,
    ) -> list[list[int]]:
        # For each fallback tier and split point, keep the furthest legal ending
        # in the contiguous covered run immediately following that split.
        fallback_suffix_ends: list[list[int]] = []
        for fb_idx in range(num_fallbacks):
            row_base = 2 * (num_peers + fb_idx)
            fb_pages, fb_ends = rows[row_base : row_base + 2]
            suffix_end = [0] * (num_pages + 1)
            end = 0
            for page in range(num_pages, 0, -1):
                if not fb_pages[page]:
                    end = 0
                elif fb_ends[page] and not end:
                    end = page
                suffix_end[page - 1] = end
            fallback_suffix_ends.append(suffix_end)
        return fallback_suffix_ends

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
        reduce(mask, torch.distributed.ReduceOp.MIN)
        rows = mask.tolist()

        num_peers = len(self.sources)
        fallback_suffix_ends = self._fallback_suffix_ends(
            rows=rows,
            num_peers=num_peers,
            num_fallbacks=len(self.fallback_linkers),
            num_pages=num_pages,
        )

        best_pages, best_peer, best_split, best_fallback = 0, None, 0, None
        for fb_idx, suffix_end in enumerate(fallback_suffix_ends):
            if suffix_end[0] > best_pages:
                best_pages, best_fallback = suffix_end[0], fb_idx

        for peer in range(num_peers):
            covered, endpoints = rows[2 * peer : 2 * peer + 2]
            max_contiguous = 0
            for page in range(1, num_pages + 1):
                if not covered[page]:
                    break
                max_contiguous = page
            for split in range(max_contiguous, 0, -1):
                if endpoints[split] and split >= best_pages:
                    best_pages, best_peer, best_split, best_fallback = (
                        split,
                        peer,
                        split,
                        None,
                    )
                for fb_idx, suffix_end in enumerate(fallback_suffix_ends):
                    if suffix_end[split] > best_pages:
                        best_pages, best_peer, best_split, best_fallback = (
                            suffix_end[split],
                            peer,
                            split,
                            fb_idx,
                        )
        backup_fallback = None
        if best_peer is not None and best_split > 0:
            order = (
                [best_fallback]
                + [i for i in range(len(self.fallback_linkers)) if i != best_fallback]
                if best_fallback is not None
                else list(range(len(self.fallback_linkers)))
            )
            for fb_idx in order:
                if best_split == best_pages:
                    # Pure peer plan: the backup must cover the whole prefix.
                    if fallback_suffix_ends[fb_idx][0] >= best_pages:
                        backup_fallback = fb_idx
                        break
                elif all(rows[2 * (num_peers + fb_idx)][1 : best_split + 1]):
                    # Spliced plan: the backup must cover the peer-owned
                    # [0..best_split] span it would replace.
                    backup_fallback = fb_idx
                    break
        return best_pages, partial(
            self._prefetch,
            peer=best_peer,
            split=best_split,
            fallback=best_fallback,
            backup_fallback=backup_fallback,
        )

    def _prefetch(
        self,
        transfers: list[PoolTransfer],
        peer: int | None,
        split: int,
        fallback: int | None,
        backup_fallback: int | None = None,
    ) -> Future[bool] | None:
        pages = len(next(t for t in transfers if t.name == PoolName.KV).keys)
        logger.debug(
            "Supernode prefetch plan: peer_tokens=%d fallback_tokens=%d fallback=%s",
            split * self.page_size,
            (pages - split) * self.page_size,
            type(self.fallback_linkers[fallback]).__name__
            if fallback is not None
            else None,
        )
        if not split:
            return self.fallback_linkers[fallback].prefetch(transfers)
        if split == pages:
            peer_future = self.peer_tier.prefetch(transfers, peer)
            if backup_fallback is not None:
                peer_future = _cascade_on_failure(
                    peer_future,
                    lambda: self.fallback_linkers[backup_fallback].prefetch_direct(
                        transfers
                    ),
                )
            return peer_future

        peer_transfers, fallback_transfers = [], []
        for transfer in transfers:
            # Logical transfers cover a suffix of the selected prefix.
            cut = max(0, split - (pages - len(transfer.keys)))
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
                fallback_transfers.append(
                    replace(
                        transfer,
                        keys=transfer.keys[cut:],
                        device_indices=transfer.device_indices[slot:],
                    )
                )
        peer_future = self.peer_tier.prefetch(peer_transfers, peer)
        if backup_fallback is not None:
            peer_future = _cascade_on_failure(
                peer_future,
                lambda: self.fallback_linkers[backup_fallback].prefetch_direct(
                    peer_transfers
                ),
            )
        try:
            fallback_future = self.fallback_linkers[fallback].prefetch(
                fallback_transfers
            )
        except UncertainCopyError as error:
            failed_future: Future[bool] = Future()
            failed_future.set_exception(error)
            fallback_future = failed_future
        except Exception:
            logger.warning(
                "Supernode fallback prefetch submission failed for %s",
                type(self.fallback_linkers[fallback]).__name__,
                exc_info=True,
            )
            fallback_future = None
        return _join_transfers(peer_future, fallback_future)

    def publish_generation(self) -> int | None:
        if self.peer_tier is None:
            return None
        return self.peer_tier.guard.current_gen()

    @contextmanager
    def unpublishing_evicted_keys(self, keys: list[str], max_gen: int | None = None):
        if self.peer_tier is None:
            yield
            return
        if max_gen is None:
            with self.peer_tier.guard.unpublishing_keys(keys):
                yield
        else:
            with self.peer_tier.guard.unpublishing_keys(keys, max_gen=max_gen):
                yield

    def publish_inserted_kv(self, transfers: list[PoolTransfer]) -> Future[None] | None:
        if self.peer_tier is None:
            return None
        return self.peer_tier.publish_inserted_kv(transfers)

    def offload(self, transfers, session_id=None) -> bool:
        return self.offload_linker is not None and self.offload_linker.offload(
            transfers, session_id=session_id
        )

    def offload_sync(self, transfers, *, wait_ready: bool = True) -> bool:
        return self.offload_linker is not None and self.offload_linker.offload_sync(
            transfers, wait_ready=wait_ready
        )

    @property
    def supports_sync_evict_offload(self) -> bool:
        return (
            self.offload_linker is not None
            and self.offload_linker.supports_sync_evict_offload
        )

    @property
    def supports_async_evict_offload(self) -> bool:
        return (
            self.offload_linker is not None
            and self.offload_linker.supports_async_evict_offload
        )

    def offload_async_evict(self, transfers, *, wait_ready: bool = True):
        if self.offload_linker is None:
            return None
        return self.offload_linker.offload_async_evict(transfers, wait_ready=wait_ready)

    def num_completed_offloads(self) -> int:
        return (
            self.offload_linker.num_completed_offloads()
            if self.offload_linker is not None
            else 0
        )

    def pop_completed_offload(self) -> bool:
        return self.offload_linker.pop_completed_offload()

    def touch_prefix(self, keys: list[str]) -> None:
        if self.offload_linker is not None and self.offload_linker.wants_prefix_touch:
            self.offload_linker.touch_prefix(keys)

    def lookup(self, rid, transfers):
        return []

    def load(self, rid, transfers):
        return False

    def start_layer_wise_loading(self):
        return -1

    def finish_layer_wise_loading(self, counter_index):
        return True

    def cancel_queued_load(self, rid):
        self.release_lookup_lease(rid)
        cancelled = False
        for fallback in self.fallback_linkers:
            cancelled |= bool(fallback.cancel_queued_load(rid))
        return cancelled

    def release_lookup_lease(self, rid: str) -> None:
        for fallback in self.fallback_linkers:
            fallback.release_lookup_lease(rid)

    @property
    def fail_stopped(self) -> bool:
        return any(fallback.fail_stopped for fallback in self.fallback_linkers)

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


def _cascade_on_failure(
    primary: Future[bool] | None, fallback_submit
) -> Future[bool] | None:
    if primary is None:
        return fallback_submit()
    out: Future[bool] = Future()
    # A running result cannot be cancelled while a child may still write slots.
    out.set_running_or_notify_cancel()

    def propagate(child: Future[bool]) -> None:
        if out.done():
            return
        try:
            out.set_result(child.result() is True)
        except UncertainCopyError as error:
            out.set_exception(error)
        except Exception:
            out.set_result(False)

    def on_primary(done: Future[bool]) -> None:
        if out.done():
            return
        if done.cancelled():
            out.set_result(False)
            return
        try:
            if done.result() is True:
                out.set_result(True)
                return
        except UncertainCopyError as error:
            out.set_exception(error)
            return
        except Exception:
            pass
        if out.done():
            return
        try:
            backup = fallback_submit()
        except UncertainCopyError as error:
            out.set_exception(error)
            return
        except Exception:
            logger.warning("Supernode backup prefetch submission failed", exc_info=True)
            backup = None
        if backup is None:
            out.set_result(False)
        else:
            backup.add_done_callback(propagate)

    primary.add_done_callback(on_primary)
    return out


def _join_transfers(*transfers: Future[bool] | None) -> Future[bool] | None:
    pending = sum(future is not None for future in transfers)
    if not pending:
        return None
    result: Future[bool] = Future()
    # A running result cannot be cancelled while a child may still write slots.
    result.set_running_or_notify_cancel()
    landed = pending == len(transfers)
    uncertain_error: UncertainCopyError | None = None
    lock = threading.Lock()

    def finish(child):
        nonlocal pending, landed, uncertain_error
        with lock:
            try:
                success = child.result() is True
            except UncertainCopyError as error:
                success = False
                if uncertain_error is None:
                    uncertain_error = error
            except Exception:
                success = False
            landed &= success
            pending -= 1
            if pending == 0:
                if uncertain_error is not None:
                    result.set_exception(uncertain_error)
                else:
                    result.set_result(landed)

    for child in transfers:
        if child is not None:
            child.add_done_callback(finish)
    return result

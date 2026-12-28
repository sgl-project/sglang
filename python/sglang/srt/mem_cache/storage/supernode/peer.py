"""Transport-agnostic peer L1 KV-sharing manager and slot pin guard.

- SlotGuard: Protects published physical slots while remote peers read them.
- PeerTier: Accelerator- and transport-agnostic peer L1 sharing manager built on
  top of any :class:`PeerTransport` (NVLink, AMD, RDMA, etc.).
- create_peer_tier: Configurable factory creating :class:`PeerTier` (or ``None``
  when peer sharing is disabled).
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import os
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial, wraps
from heapq import heappop, heappush
from typing import Any
from uuid import uuid4

import torch

from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN
from sglang.srt.mem_cache.storage.supernode.transport import (
    ControlService,
    PeerTransport,
    ReadyEvents,
    create_peer_transport,
    rpc,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.linker_config import resolve_supernode_peer
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    LookupCoverage,
    TransferReady,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import get_device_module

logger = logging.getLogger(__name__)

# Arbitrary lease TTL bounding how long a Pin can remain valid on the source.
PIN_VALID_SECONDS = 15
# Fence cancelled leases well past PIN_VALID_SECONDS to reject delayed Pins.
UNPIN_FENCE_SECONDS = PIN_VALID_SECONDS * 4


# ---- Slot Guard ----


_PhysicalSlot = tuple[PoolName, int]


def _exclude_blocked_positions(
    slot_ids: torch.Tensor, blocked_positions: list[int]
) -> torch.Tensor | None:
    if not blocked_positions:
        return slot_ids

    # Positions arrive in ascending order. Slice the gaps on device because
    # indexing with a Python list synchronizes the CUDA stream.
    unblocked = []
    start = 0
    for position in blocked_positions:
        if start < position:
            unblocked.append(slot_ids[start:position])
        start = position + 1
    if start < slot_ids.numel():
        unblocked.append(slot_ids[start:])
    return torch.cat(unblocked) if unblocked else None


class SlotGuard:
    """Protect published physical slots while another engine is reading them."""

    def __init__(self, on_publication_change: Callable[[set[str]], None]):
        self.lock = threading.RLock()
        self.owner = threading.get_ident()
        self.on_publication_change = on_publication_change
        # Page hash -> logical pool -> (peer copy row, physical allocator slot).
        self.published_by_key: dict[str, dict[PoolName, tuple[int, _PhysicalSlot]]] = (
            defaultdict(dict)
        )
        # Several keys or logical pools can share one physical slot.
        self.by_slot: dict[_PhysicalSlot, set[tuple[str, PoolName]]] = defaultdict(set)
        self.tracked_by_pool: Counter[PoolName] = Counter()
        self.refs: Counter[_PhysicalSlot] = Counter()
        # Total leased slots per pool (resident + already-evicted deferred slots).
        self.pinned_slots_by_pool: Counter[PoolName] = Counter()
        # Leased slots that are still resident in `by_slot` (excludes deferred).
        self.resident_pinned_slots_by_pool: Counter[PoolName] = Counter()
        self.pins: dict[str, set[_PhysicalSlot]] = {}
        self.cancelled: set[str] = set()
        self.deadlines: list[tuple[float, str]] = []
        # Store the original allocator arguments until the last reader unpins.
        self.deferred_releases: dict[_PhysicalSlot, tuple[torch.Tensor, dict]] = {}
        self.releasers: dict[PoolName, Callable] = {}
        self._eviction_slots_by_pool: dict[
            PoolName, tuple[torch.Tensor, list[_PhysicalSlot]]
        ] = {}
        self._kv_allocator: PagedTokenToKVPoolAllocator | None = None

    def publish(self, entries) -> None:
        with self.lock:
            # Validate the whole batch before publishing any of its entries.
            updates = {}
            for pool, key, row, slot in entries:
                previous = updates.get((key, pool))
                if previous is None:
                    previous = self.published_by_key.get(key, {}).get(pool)
                if previous is not None and previous[1] != slot:
                    raise RuntimeError(
                        f"Cannot move published {key=} {pool=} from {previous[1]} "
                        f"to {slot} before eviction"
                    )
                if slot not in self.deferred_releases:
                    updates[key, pool] = (row, slot)

            changed = set()
            for (key, pool), (row, slot) in updates.items():
                self.published_by_key[key][pool] = (row, slot)
                if slot not in self.by_slot:
                    self.tracked_by_pool[slot[0]] += 1
                    if self.refs[slot]:
                        self.resident_pinned_slots_by_pool[slot[0]] += 1
                self.by_slot[slot].add((key, pool))
                changed.add(key)
            self.on_publication_change(changed)

    def lookup_prefix_coverage(
        self,
        keys: list[str],
        per_page_pools: set[PoolName],
        prefix_end_pools: set[PoolName],
    ) -> tuple[int, list[int]]:
        """Return contiguous page count and 1-based lengths where restore can stop."""
        with self.lock:
            contiguous_pages = 0
            valid_end_pages = []
            for page, key in enumerate(keys, start=1):
                record = self.published_by_key.get(key)
                if record is None or not per_page_pools.issubset(record.keys()):
                    break
                contiguous_pages = page
                # A missing checkpoint rules out this endpoint only. Later pages
                # can still complete the prefix if their KV pages are contiguous.
                if prefix_end_pools.issubset(record.keys()):
                    valid_end_pages.append(page)
            return contiguous_pages, valid_end_pages

    def pin(
        self,
        lease: str,
        ttl: float,
        transfers: dict,
        *,
        deadline: float | None = None,
    ) -> dict:
        with self.lock:
            now = time.monotonic()
            if deadline is not None:
                ttl = deadline - now
            while self.deadlines and self.deadlines[0][0] <= now:
                _, cancelled = heappop(self.deadlines)
                self.cancelled.discard(cancelled)
            if not 0 < ttl <= PIN_VALID_SECONDS:
                raise ValueError("Expired or invalid Pin request")
            if lease in self.pins or lease in self.cancelled:
                raise ValueError("Duplicate or cancelled Pin request")
            rows, slots = {}, set()
            for pool, keys in transfers.items():
                records = [self.published_by_key[key][pool] for key in keys]
                rows[pool] = [row for row, _ in records]
                slots.update(slot for _, slot in records)
            if not slots:
                raise ValueError("Pin request contains no slots")
            for slot in slots:
                if not self.refs[slot]:
                    self.pinned_slots_by_pool[slot[0]] += 1
                    if slot in self.by_slot:
                        self.resident_pinned_slots_by_pool[slot[0]] += 1
                self.refs[slot] += 1
            self.pins[lease] = slots
            return rows

    def unpin(
        self,
        lease: str,
        ttl: float,
        *,
        deadline: float | None = None,
    ) -> None:
        with self.lock:
            # Fence a Pin whose response timed out before the server handled it.
            now = time.monotonic()
            if deadline is not None:
                ttl = deadline - now
            if 0 < ttl <= PIN_VALID_SECONDS and lease not in self.cancelled:
                self.cancelled.add(lease)
                heappush(self.deadlines, (now + max(ttl, UNPIN_FENCE_SECONDS), lease))
            for slot in self.pins.pop(lease, ()):
                self.refs[slot] -= 1
                if self.refs[slot] == 0:
                    del self.refs[slot]
                    self.pinned_slots_by_pool[slot[0]] -= 1
                    if slot in self.by_slot:
                        self.resident_pinned_slots_by_pool[slot[0]] -= 1

    def pinned_slots_by_key(self, pool: PoolName) -> dict[str, int]:
        # Snapshot resident pins only. A deferred release has no published keys.
        with self.lock:
            return {
                key: slot_id
                for (allocator_pool, slot_id) in self.refs
                if allocator_pool == pool
                for key, _ in self.by_slot.get((pool, slot_id), ())
            }

    @contextmanager
    def eviction_scope(self, transfers: list[PoolTransfer]):
        with self.lock:
            # Use the current node's page order. Delayed frees must release by
            # slot, since a key may have been republished on a different page.
            eviction_slots = {}
            keys = set()
            for transfer in transfers:
                pool = transfer.name
                keys.update(transfer.keys)
                slots = []
                for key in transfer.keys:
                    record = self.published_by_key.get(key, {}).get(pool)
                    if record is None:
                        break
                    _, slot = record
                    slots.append(slot)
                else:
                    # A missing key would shift the remaining slot positions.
                    eviction_slots[pool] = (transfer.device_indices, slots)

            # Unpublish all pools for each evicted key, even on a partial free.
            # Existing leases still protect the physical slots until unpin.
            changes = set()
            for key in keys:
                records = self.published_by_key.pop(key, None)
                if not records:
                    continue
                for logical_pool, (_, slot) in records.items():
                    self.by_slot[slot].remove((key, logical_pool))
                    if not self.by_slot[slot]:
                        self._unpublish_slot(slot, changes)
                changes.add(key)
            if changes:
                self.on_publication_change(changes)

        # Allocator frees inside the scope can reuse this snapshot. Restore
        # the outer snapshot on exit, including when eviction raises.
        previous = self._eviction_slots_by_pool
        self._eviction_slots_by_pool = eviction_slots
        try:
            yield
        finally:
            self._eviction_slots_by_pool = previous

    def _unpublish_slot(self, slot: _PhysicalSlot, changes: set[str]) -> None:
        allocator_pool, _ = slot
        owners = self.by_slot.pop(slot, None)
        if owners is None:
            return
        self.tracked_by_pool[allocator_pool] -= 1
        if self.refs[slot]:
            self.resident_pinned_slots_by_pool[allocator_pool] -= 1
        for key, logical_pool in owners:
            del self.published_by_key[key][logical_pool]
            if not self.published_by_key[key]:
                del self.published_by_key[key]
            changes.add(key)

    def _resolve_release_slots(
        self, pool: PoolName, slot_ids: torch.Tensor, segment: torch.Tensor | None
    ) -> list[_PhysicalSlot]:
        # One physical slot per input position, including pinned slots.
        eviction = self._eviction_slots_by_pool.get(pool)
        if eviction is not None:
            evicted_indices, evicted_slots = eviction
            # KV page IDs come from a token segment. Mamba frees its slots directly.
            released_indices = segment if segment is not None else slot_ids
            # Rust may return a shallow clone. Compare storage, offset, shape
            # and strides without reading the device tensor.
            same_view = released_indices.is_set_to(evicted_indices)
            if same_view and len(evicted_slots) == slot_ids.numel():
                return evicted_slots

        # Partial or unrelated frees need the actual allocator IDs.
        return [(pool, slot_id) for slot_id in slot_ids.tolist()]

    def release(
        self, pool: PoolName, free_index: torch.Tensor, *, segment=None, **kwargs
    ) -> None:
        if not free_index.numel():
            return
        release = self.releasers[pool]
        with self.lock:
            tracked = (
                self.tracked_by_pool[pool]
                or self.pinned_slots_by_pool[pool]
                or any(p == pool for p, _ in self.deferred_releases)
            )
        # With no publications, pins or pending frees in this pool, there is
        # nothing to unpublish or withhold. Avoid reading slot IDs back.
        if not tracked:
            return release(free_index, **kwargs)

        slots = self._resolve_release_slots(pool, free_index, segment)
        blocked_positions = []
        with self.lock:
            changes = set()
            for i, slot in enumerate(slots):
                self._unpublish_slot(slot, changes)
                if self.refs[slot] and slot not in self.deferred_releases:
                    self.deferred_releases[slot] = (
                        free_index[i : i + 1].clone(),
                        kwargs,
                    )
                # Only drain returns a deferred slot, even after its last unpin.
                if slot in self.deferred_releases:
                    blocked_positions.append(i)
            if changes:
                self.on_publication_change(changes)

        reusable = _exclude_blocked_positions(free_index, blocked_positions)
        if reusable is not None:
            release(reusable, **kwargs)

    def drain(self) -> None:
        # Allocator tensors belong to the scheduler's device stream.
        if threading.get_ident() != self.owner or not self.deferred_releases:
            return
        with self.lock:
            for slot in list(self.deferred_releases):
                # Raw token frees are deduplicated at group end. Keep a
                # deferred page blocked until those frees have been checked.
                if (
                    slot[0] == PoolName.KV
                    and self._kv_allocator is not None
                    and self._kv_allocator.free_group is not None
                ):
                    continue
                if not self.refs[slot]:
                    slot_ids, kwargs = self.deferred_releases.pop(slot)
                    self.releasers[slot[0]](slot_ids, **kwargs)

    def clear(self, pool: PoolName | None = None) -> None:
        with self.lock:
            if pool is None:
                if self.pins:
                    raise RuntimeError("Cannot clear slots with active remote readers")
                old_keys = set(self.published_by_key.keys())
                self.published_by_key = defaultdict(dict)
                self.by_slot.clear()
                self.tracked_by_pool.clear()
                self.resident_pinned_slots_by_pool.clear()
                self.on_publication_change(old_keys)
                return
            if self.pinned_slots_by_pool[pool]:
                raise RuntimeError(
                    f"Cannot clear {pool} slots with active remote readers"
                )
            changed = set()
            for slot in [s for s in self.by_slot if s[0] == pool]:
                self._unpublish_slot(slot, changed)
            self.resident_pinned_slots_by_pool[pool] = 0
            self.deferred_releases = {
                slot: release_args
                for slot, release_args in self.deferred_releases.items()
                if slot[0] != pool
            }
            self.on_publication_change(changed)

    def attach(self, allocator, pool: PoolName, drain_methods) -> None:
        if pool == PoolName.KV:
            self._kv_allocator = allocator
            self.releasers[pool] = allocator.free_page_ids

            def guarded_free_page_ids(page_ids):
                self.release(pool, page_ids)

            # Page conversion creates a new tensor. Keep the source view for
            # matching against the eviction snapshot before grouping pages.
            def guarded_free_segment(free_index, *, start_pos):
                page_ids = allocator._segment_page_ids(free_index, start_pos=start_pos)
                self.release(pool, page_ids, segment=free_index)

            allocator.free_page_ids = guarded_free_page_ids
            allocator.free_segment = guarded_free_segment
        else:
            self.releasers[pool] = allocator.free
            allocator.free = partial(self.release, pool)

        for name in drain_methods:
            method = getattr(allocator, name)

            @wraps(method)
            def guarded_alloc(*args, _method=method, **kwargs):
                self.drain()
                return _method(*args, **kwargs)

            setattr(allocator, name, guarded_alloc)

        clear = allocator.clear

        @wraps(clear)
        def guarded_clear():
            with self.lock:
                self.clear(pool)
                return clear()

        allocator.clear = guarded_clear


# ---- Transport-Agnostic Peer Tier ----


class PeerTier:
    """Peer-to-peer L1 KV sharing over any pluggable :class:`PeerTransport`."""

    def __init__(
        self,
        server_args,
        params,
        components: set[ComponentType],
        config: dict[str, Any],
        record_transfer_ready: Callable[[], TransferReady],
        forward_stream=None,
        transport: PeerTransport | None = None,
    ):
        parallel = get_parallel()
        allocator = params.token_to_kv_pool_allocator
        if (
            type(allocator) is not PagedTokenToKVPoolAllocator
            or parallel.attn_dcp_size != 1
            or parallel.attn_dp_size != 1
            or params.pp_size != 1
            or components
            not in ({ComponentType.FULL}, {ComponentType.FULL, ComponentType.MAMBA})
        ):
            raise ValueError(
                "Peer L1 sharing requires static paged Full/DSA or Full+Mamba KV"
            )

        self.device_module = get_device_module()
        self.record_transfer_ready = record_transfer_ready
        self.device = self.device_module.current_device()
        self.page_size = params.page_size
        self.group = resolve_hybrid_device_pool_group(
            kvcache=allocator.get_kvcache(),
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.group.entry_map
        (
            pools_by_source,
            self.per_page_pools,
            self.prefix_end_pools,
            self.component_pools,
        ) = self._index_pools(params)
        if (
            self.prefix_end_pools
            and type(allocator.state_slots) is not MambaSlotAllocator
        ):
            raise ValueError("Peer L1 sharing requires static checkpoint slots")
        self.layer_done_counter = LayerWiseLoadCounter(self.group.num_layers)

        endpoint, self.peers, self.sources = self._resolve_peer_endpoints(
            config, parallel
        )
        self.domain = config["domain"]
        if not self.domain or not config["model_id"]:
            raise ValueError("Peer L1 sharing requires a domain and model revision")
        self.identity = uuid4().hex

        self.transport = (
            transport
            if transport is not None
            else create_peer_transport(self.device, config)
        )
        self.transport.validate_endpoints((endpoint, *self.peers.values()))
        self.buffers = {
            name.value: [self.transport.export(tensor) for tensor in entry.kv_buffer]
            for name, entry in self.pools.items()
        }
        self.layout_id = self._compute_layout_id(config["model_id"], parallel)

        self.guard = SlotGuard(self._publish_metadata_changes)
        self.guard.attach(
            allocator,
            PoolName.KV,
            drain_methods=("available_size", "alloc", "alloc_extend", "alloc_decode"),
        )
        if self.prefix_end_pools:
            (checkpoint_pool,) = pools_by_source.keys() - {PoolName.KV}
            self.guard.attach(
                allocator.state_slots,
                checkpoint_pool,
                drain_methods=("available_size", "_do_alloc"),
            )
        self.metadata = None
        if parallel.tp_rank == 0 and (
            ready_endpoint := config.get("ready_event_endpoint")
        ):
            self.metadata = ReadyEvents(ready_endpoint, self.page_size)
        self.copy_worker = ThreadPoolExecutor(1, thread_name_prefix="peer-copy")
        self.publish_worker = ThreadPoolExecutor(1, thread_name_prefix="peer-publish")
        self.unpin_worker = ThreadPoolExecutor(1, thread_name_prefix="peer-unpin")
        self.imported_descriptors: dict[str, tuple[str, dict]] = {}
        self._peer_clock: dict[str, tuple[str, float, float]] = {}
        self.control = ControlService(
            endpoint,
            self._dispatch,
            config.get("tls"),
            on_reply_failed=self._on_control_reply_failed,
        )

    def _index_pools(self, params):
        pools_by_source: dict[PoolName, set[PoolName]] = {}
        for name, source in self.group.sources.items():
            pools_by_source.setdefault(source, set()).add(name)
        per_page_pools = pools_by_source[PoolName.KV]
        prefix_end_pools = self.pools.keys() - per_page_pools
        component_pools = {
            slot.component.lower(): pools_by_source[
                slot.host_pool
                or (
                    PoolName.KV if slot.family == TREE_TOKEN else slot.component.lower()
                )
            ]
            for slot in params.tree_slots
        }
        return pools_by_source, per_page_pools, prefix_end_pools, component_pools

    @staticmethod
    def _resolve_peer_endpoints(config: dict[str, Any], parallel):
        rank_peers = config["peers"]
        if not all(
            isinstance(endpoints, list) and len(endpoints) == parallel.tp_size
            for endpoints in rank_peers.values()
        ):
            raise ValueError("Every peer worker must list one endpoint per TP rank")
        peers = {
            worker: endpoints[parallel.tp_rank]
            for worker, endpoints in sorted(rank_peers.items())
        }
        endpoint = peers.pop(config["worker_url"])
        # All TP ranks use the same peer order when reducing lookup bitmaps.
        return endpoint, peers, tuple(peers)

    def _compute_layout_id(self, model_id: str, parallel) -> str:
        layout = [
            (
                name.value,
                sorted(entry.layer_mapping.items()),
                [
                    (tuple(tensor.shape[1:]), tensor.stride(), str(tensor.dtype))
                    for tensor in entry.kv_buffer
                ],
            )
            for name, entry in self.pools.items()
        ]
        return hashlib.sha256(
            repr(
                (
                    model_id,
                    self.page_size,
                    parallel.tp_size,
                    parallel.tp_rank,
                    layout,
                )
            ).encode()
        ).hexdigest()

    def _publish_metadata_changes(self, keys) -> None:
        if self.metadata is None or not keys:
            return
        snapshots = {}
        for key in keys:
            record = self.guard.published_by_key.get(key, {})
            snapshots[key] = tuple(
                component
                for component, pools in self.component_pools.items()
                if pools <= record.keys()
            )
        self.metadata.publish(snapshots)

    def pinned_slots(self, pool: PoolName) -> int:
        # Exclude already-evicted deferred slots so tree evictable_size is not
        # double-deducted during state-slot admission accounting.
        return self.guard.resident_pinned_slots_by_pool[pool]

    def _call(self, endpoint: str, action: str, **fields) -> dict:
        return rpc(
            endpoint,
            dict(action=action, domain=self.domain, layout=self.layout_id, **fields),
            self.control.client_tls,
        )

    @staticmethod
    def _resolve_ttl_and_deadline(
        message: dict, identity: str | None = None
    ) -> tuple[float, float | None]:
        if "deadline_identity" in message:
            if identity is None or message["deadline_identity"] != identity:
                raise ValueError("Peer instance identity mismatch")
            if "deadline" not in message:
                raise ValueError("Missing Pin deadline")
            return 0.0, float(message["deadline"])
        if "ttl" in message:
            return float(message["ttl"]), None
        return float(message["expires"]) - time.time(), None

    def _on_control_reply_failed(self, message: dict) -> None:
        if message.get("action") == "pin" and isinstance(message.get("lease"), str):
            self.guard.unpin(message["lease"], PIN_VALID_SECONDS)

    def _dispatch(self, message: dict) -> dict:
        if message["domain"] != self.domain or message["layout"] != self.layout_id:
            raise ValueError("Peer domain or layout mismatch")
        action = message["action"]
        if action == "lookup":
            contiguous_pages, valid_end_pages = self.guard.lookup_prefix_coverage(
                message["keys"],
                per_page_pools=self.per_page_pools,
                prefix_end_pools=self.prefix_end_pools,
            )
            return {
                "full_pages": contiguous_pages,
                "pages": valid_end_pages,
                "identity": self.identity,
                "server_mono": time.monotonic(),
            }
        if action == "unpin":
            if (
                "deadline_identity" in message
                and message["deadline_identity"] != self.identity
            ):
                return {}
            ttl, deadline = self._resolve_ttl_and_deadline(message, self.identity)
            self.guard.unpin(message["lease"], ttl, deadline=deadline)
            return {}
        if action == "pin":
            ttl, deadline = self._resolve_ttl_and_deadline(message, self.identity)
            rows = self.guard.pin(
                message["lease"],
                ttl,
                message["transfers"],
                deadline=deadline,
            )
            response = {"rows": rows, "identity": self.identity}
            if message.get("known_identity") != self.identity:
                response["buffers"] = self.buffers
            return response
        raise ValueError("Unknown peer control action")

    def probe(
        self, hashes: list[str], peer_hint: str | None = None
    ) -> list[LookupCoverage]:
        def probe_worker(worker: str) -> LookupCoverage:
            available_pages, valid_end_pages = [], []
            endpoint = self.peers[worker]
            try:
                response = self._call(endpoint, "lookup", keys=hashes)
                available_pages = list(range(1, response["full_pages"] + 1))
                valid_end_pages = response["pages"]
                if "identity" in response and "server_mono" in response:
                    self._peer_clock[endpoint] = (
                        response["identity"],
                        float(response["server_mono"]),
                        time.monotonic(),
                    )
            except (OSError, ValueError):
                logger.debug("Supernode lookup failed for %s", worker, exc_info=True)
            return LookupCoverage(available_pages, valid_end_pages)

        hinted = probe_worker(peer_hint) if peer_hint in self.peers else None
        results: list[LookupCoverage] = []
        for worker in self.sources:
            if hinted and hinted.available_pages:
                hit = hinted if worker == peer_hint else LookupCoverage([], [])
            else:
                hit = hinted if worker == peer_hint else probe_worker(worker)
            results.append(hit)
        return results

    def prefetch(
        self, transfers: list[PoolTransfer], source_index: int
    ) -> Future[bool] | None:
        resolved = self.group.resolve_transfers(transfers, allow_partial=True)
        if not resolved:
            return None
        ready = self.record_transfer_ready()
        return self.copy_worker.submit(
            self._restore, resolved, self.peers[self.sources[source_index]], ready
        )

    def _restore(self, transfers, endpoint: str, ready: TransferReady) -> bool:
        self.device_module.set_device(self.device)
        lease = uuid4().hex
        identity, buffers = self.imported_descriptors.get(endpoint, (None, None))
        stream = self.device_module.Stream()
        # Prepare local rows outside the source pin window.
        ready.synchronize()
        targets = {
            t.name: self.pools[t.name].prepare_locations(t.host_indices)
            for t in transfers
        }
        # Legacy peers check expires against their own wall clock. Allow 2s of skew.
        legacy_expires = time.time() + PIN_VALID_SECONDS - 2
        try:
            pin_fields: dict[str, Any] = {
                "ttl": PIN_VALID_SECONDS,
                "expires": legacy_expires,
                "lease": lease,
                "known_identity": identity,
                "transfers": {t.name: t.keys for t in transfers},
            }
            peer_clock = self._peer_clock.get(endpoint)
            if peer_clock is not None:
                clock_id, server_mono, local_mono = peer_clock
                pin_fields["deadline_identity"] = clock_id
                pin_fields["deadline"] = (
                    server_mono + (time.monotonic() - local_mono) + PIN_VALID_SECONDS
                )
            grant = self._call(endpoint, "pin", **pin_fields)
            if grant["identity"] != identity:
                if identity is not None:
                    # Only the copy worker uses these mappings, after the last
                    # read synchronized. Drop imports held across peer restarts.
                    self.transport.close()
                buffers = grant["buffers"]
                self.imported_descriptors[endpoint] = grant["identity"], buffers
            with self.device_module.stream(stream):
                for transfer in transfers:
                    name = transfer.name
                    self.transport.copy(
                        grant["rows"][name],
                        targets[name],
                        self.pools[transfer.name],
                        buffers[name],
                        stream,
                    )
            return True
        except Exception:
            logger.warning(
                "Peer prefetch failed, falling back to compute", exc_info=True
            )
            return False
        finally:
            try:
                stream.synchronize()
            except Exception:
                # A failed fence cannot return destination slots to inference.
                logger.exception("Peer transfer stream failed to quiesce")
                os._exit(1)
            self.unpin_worker.submit(self._release, endpoint, lease, legacy_expires)

    def _release(self, endpoint: str, lease: str, legacy_expires: float) -> None:
        for delay in (0, 0.02, 0.1, 0.5):
            if delay:
                time.sleep(delay)
            try:
                self._call(
                    endpoint,
                    "unpin",
                    lease=lease,
                    ttl=PIN_VALID_SECONDS,
                    expires=legacy_expires,
                )
                return
            except (OSError, ValueError):
                continue
        logger.error("Peer Unpin unacknowledged; source must retain the slots")

    def publish_inserted_kv(self, transfers: list[PoolTransfer]) -> Future[None] | None:
        placement_transfers = self.group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        if not placement_transfers:
            return None
        with self.guard.lock:
            published = all(
                t.name in self.guard.published_by_key.get(key, {})
                for t in placement_transfers
                for key in t.keys
            )
        if published:
            return None
        return self.publish_worker.submit(
            self._publish, placement_transfers, self.record_transfer_ready()
        )

    def _publish(self, transfers, ready: TransferReady) -> None:
        self.device_module.set_device(self.device)
        try:
            ready.synchronize()
            entries = []
            for transfer in transfers:
                entry = self.pools[transfer.name]
                rows = entry.prepare_locations(transfer.host_indices)
                for key, row in zip(transfer.keys, rows, strict=True):
                    slot = (entry.indices_from_pool, row // entry._row_span)
                    entries.append((transfer.name, key, row, slot))
            self.guard.publish(entries)
        except Exception:
            logger.exception("Peer placement publication failed")

    def _quiesce_workers(self) -> None:
        for worker in (self.copy_worker, self.unpin_worker, self.publish_worker):
            worker.submit(lambda: None).result()
        self.guard.clear()
        self.guard.drain()

    def reset(self) -> None:
        self._quiesce_workers()

    def close(self) -> None:
        self._quiesce_workers()
        self.control.close()
        if self.metadata is not None:
            self.metadata.close()
        for worker in (self.copy_worker, self.unpin_worker, self.publish_worker):
            worker.shutdown()
        self.transport.close()


def create_peer_tier(
    server_args,
    params,
    components: set[ComponentType],
    config: dict[str, Any],
    record_transfer_ready: Callable[[], TransferReady],
    forward_stream=None,
) -> PeerTier | None:
    """Construct the configured :class:`PeerTier`, or ``None`` when disabled.

    Supports:
    - Legacy flat config (top-level ``peers`` key) -> :class:`PeerTier` with the
      configured ``transport`` (defaults to CUDA IPC).
    - Nested ``peer`` dict:
      - ``enabled=False`` or ``backend in ("none", "disabled")`` -> ``None``.
      - ``backend="default"`` (or omitted) -> generic :class:`PeerTier` backed by
        :func:`create_peer_transport` (``nvlink_ipc``, ``nvlink_fabric``, or ``dynamic``).
      - ``backend="dynamic"`` -> custom :class:`PeerTier` subclass via
        ``peer_module_path`` + ``peer_class`` when replacing the control plane too.
    """
    peer = resolve_supernode_peer(config)
    if peer is None:
        return None
    backend, resolved_cfg = peer

    if backend in ("default", "nvlink"):
        return PeerTier(
            server_args,
            params,
            components=components,
            config=resolved_cfg,
            record_transfer_ready=record_transfer_ready,
            forward_stream=forward_stream,
        )
    if backend == "dynamic":
        module_path = resolved_cfg.get("peer_module_path")
        class_name = resolved_cfg.get("peer_class")
        if not isinstance(module_path, str) or not module_path.strip():
            raise ValueError("Dynamic peer tier requires non-empty 'peer_module_path'")
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError("Dynamic peer tier requires non-empty 'peer_class'")
        module = importlib.import_module(module_path)
        tier_cls = getattr(module, class_name, None)
        if not inspect.isclass(tier_cls) or not issubclass(tier_cls, PeerTier):
            raise ValueError(f"{module_path}.{class_name} must be a PeerTier subclass")
        if inspect.isabstract(tier_cls):
            raise ValueError(
                f"{module_path}.{class_name} must implement all PeerTier methods: "
                f"{sorted(tier_cls.__abstractmethods__)}"
            )
        extra = resolved_cfg.get("config", {})
        if not isinstance(extra, dict):
            raise ValueError("Dynamic peer tier 'config' must be a JSON object")
        return tier_cls(
            server_args,
            params,
            components=components,
            config=dict(extra),
            record_transfer_ready=record_transfer_ready,
            forward_stream=forward_stream,
        )
    raise ValueError(f"Unknown supernode peer backend: {backend!r}")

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
from functools import wraps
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


class SlotGuard:
    """Protect published physical slots while another engine is reading them."""

    def __init__(self, on_change):
        self.lock = threading.RLock()
        self.owner = threading.get_ident()
        self.on_change = on_change
        self.catalog: dict[str, dict[PoolName, tuple[int, tuple]]] = defaultdict(dict)
        self.by_slot: dict[tuple, set[tuple[str, PoolName]]] = defaultdict(set)
        self.tracked_by_pool: Counter[PoolName] = Counter()
        self.refs: Counter[tuple] = Counter()
        # Total leased slots per pool (resident + already-evicted deferred slots).
        self.pinned_slots_by_pool: Counter[PoolName] = Counter()
        # Leased slots that are still resident in `by_slot` (excludes deferred).
        self.resident_pinned_slots_by_pool: Counter[PoolName] = Counter()
        self.pins: dict[str, set[tuple]] = {}
        self.cancelled: set[str] = set()
        self.deadlines: list[tuple[float, str]] = []
        self.deferred: dict[tuple, tuple[torch.Tensor, dict]] = {}
        self.releasers: dict[PoolName, object] = {}
        # Scheduler-thread state set by unpublishing_keys: slots of evicted keys
        # still pinned by remote readers, keyed by pool. None outside eviction.
        self._evict_pinned_by_pool: dict[PoolName, set[int]] | None = None
        self._evict_deferred_by_pool: dict[PoolName, set[int]] | None = None
        self._publish_gen: int = 0
        self._key_gen: dict[str, int] = {}
        self._orphaned_by_key: dict[object, list[tuple[int, tuple]]] = defaultdict(list)
        self._orphan_keys_by_slot: dict[tuple, set[object]] = defaultdict(set)

    def current_gen(self) -> int:
        with self.lock:
            return self._publish_gen

    def publish(self, entries) -> None:
        changed = set()
        with self.lock:
            self._publish_gen += 1
            gen = self._publish_gen
            prev_gens: dict[str, int] = {}
            for pool, key, row, slot in entries:
                prev_gen = prev_gens.setdefault(key, self._key_gen.get(key, 0))
                previous = self.catalog[key].get(pool)
                if previous is not None:
                    old_slot = previous[1]
                    owners = self.by_slot[old_slot]
                    owners.discard((key, pool))
                    if not owners:
                        del self.by_slot[old_slot]
                        self.tracked_by_pool[old_slot[0]] -= 1
                        if self.refs[old_slot] > 0:
                            self.resident_pinned_slots_by_pool[old_slot[0]] -= 1
                            if old_slot != slot:
                                self._orphaned_by_key[key].append((prev_gen, old_slot))
                                self._orphan_keys_by_slot[old_slot].add(key)
                self.catalog[key][pool] = (row, slot)
                self._key_gen[key] = gen
                if slot not in self.by_slot:
                    self.tracked_by_pool[slot[0]] += 1
                    if self.refs[slot] > 0:
                        self.resident_pinned_slots_by_pool[slot[0]] += 1
                self.by_slot[slot].add((key, pool))
                changed.add(key)
            self.on_change(changed)

    def restorable(self, keys, full_pools, terminal_pools) -> tuple[int, list[int]]:
        with self.lock:
            lengths = []
            full_pages = 0
            for i, key in enumerate(keys, 1):
                record = self.catalog.get(key)
                if record is None or not full_pools <= record.keys():
                    break
                full_pages = i
                if terminal_pools <= record.keys():
                    lengths.append(i)
            return full_pages, lengths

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
                records = [self.catalog[key][pool] for key in keys]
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
                    orphan_keys = self._orphan_keys_by_slot.pop(slot, None)
                    if orphan_keys is not None:
                        for orphan_key in orphan_keys:
                            entries = self._orphaned_by_key.get(orphan_key)
                            if entries is None:
                                continue
                            entries[:] = [
                                (gen, orphan_slot)
                                for gen, orphan_slot in entries
                                if orphan_slot != slot
                            ]
                            if not entries:
                                self._orphaned_by_key.pop(orphan_key, None)

    @contextmanager
    def unpublishing_keys(self, keys, max_gen: int | None = None):
        """Unpublish evicted keys up front so their free needs no slot scan.

        Slots still pinned by remote readers are remembered per pool, letting
        release() filter them on-device instead of copying batches to host.
        """
        pinned_by_pool: dict[PoolName, set[int]] = defaultdict(set)
        with self.lock:
            changes = set()
            for key in keys:
                orphans = self._orphaned_by_key.get(key)
                if orphans:
                    keep = []
                    for old_gen, old_slot in orphans:
                        if max_gen is not None and old_gen > max_gen:
                            keep.append((old_gen, old_slot))
                            continue
                        orphan_keys = self._orphan_keys_by_slot.get(old_slot)
                        if orphan_keys is not None:
                            orphan_keys.discard(key)
                            if not orphan_keys:
                                self._orphan_keys_by_slot.pop(old_slot, None)
                        if self.refs[old_slot] > 0:
                            pinned_by_pool[old_slot[0]].add(old_slot[1])
                    if keep:
                        self._orphaned_by_key[key] = keep
                    else:
                        self._orphaned_by_key.pop(key, None)
                if max_gen is not None and self._key_gen.get(key, 0) > max_gen:
                    continue
                records = self.catalog.pop(key, None)
                self._key_gen.pop(key, None)
                if records is None:
                    continue
                for name, (_row, slot) in records.items():
                    owners = self.by_slot.get(slot)
                    if owners is not None:
                        owners.discard((key, name))
                        if not owners:
                            del self.by_slot[slot]
                            self.tracked_by_pool[slot[0]] -= 1
                            if self.refs[slot] > 0:
                                self.resident_pinned_slots_by_pool[slot[0]] -= 1
                    changes.add(key)
                    if self.refs[slot] > 0:
                        pinned_by_pool[slot[0]].add(slot[1])
            if changes:
                self.on_change(changes)
        prev_pinned = self._evict_pinned_by_pool
        prev_deferred = self._evict_deferred_by_pool
        self._evict_pinned_by_pool = pinned_by_pool
        self._evict_deferred_by_pool = {pool: set() for pool in pinned_by_pool}
        try:
            yield
        finally:
            self._evict_pinned_by_pool = prev_pinned
            self._evict_deferred_by_pool = prev_deferred

    def release(self, pool: PoolName, batches, kwargs) -> None:
        release = self.releasers[pool]
        if self._evict_pinned_by_pool is not None:
            # Keys of this eviction were unpublished on entry, so nothing here
            # needs the catalog scan; only pinned slots are filtered on-device.
            pinned_ids = self._evict_pinned_by_pool.get(pool)
            deferred_here = self._evict_deferred_by_pool.get(pool)
            if deferred_here is None:
                deferred_here = self._evict_deferred_by_pool[pool] = set()
            if not pinned_ids and not deferred_here:
                release(*batches, **kwargs)
                return
            sample = next((b for b in batches if b.numel()), None)
            if sample is None:
                return
            with self.lock:
                active_candidates = (
                    [pid for pid in sorted(pinned_ids) if self.refs[(pool, pid)] > 0]
                    if pinned_ids
                    else []
                )
                if pinned_ids:
                    pinned_ids.intersection_update(active_candidates)
                already_deferred = sorted(deferred_here)
            if not active_candidates and not already_deferred:
                release(*batches, **kwargs)
                return
            matched_candidates: list[int] = []
            if active_candidates:
                cand_t = torch.tensor(
                    active_candidates, dtype=sample.dtype, device=sample.device
                )
                present = torch.zeros(
                    len(active_candidates), dtype=torch.bool, device=sample.device
                )
                for batch in batches:
                    if batch.numel():
                        present |= torch.isin(cand_t, batch)
                matched_candidates = [
                    pid
                    for pid, hit in zip(
                        active_candidates, present.tolist(), strict=True
                    )
                    if hit
                ]
            # Decide pin state and defer under the lock: an unpin racing the
            # presence check must either keep the slot deferred (drain frees it)
            # or release it inline here, never lose or prematurely defer it.
            with self.lock:
                for pid in matched_candidates:
                    pinned_ids.discard(pid)
                    if self.refs[(pool, pid)] > 0:
                        deferred_here.add(pid)
                        slot = (pool, pid)
                        if slot not in self.deferred:
                            self.deferred[slot] = (
                                torch.tensor(
                                    [pid], dtype=sample.dtype, device=sample.device
                                ),
                                kwargs,
                            )
                to_filter = sorted(deferred_here)
            if not to_filter:
                release(*batches, **kwargs)
                return
            pinned_t = torch.tensor(to_filter, dtype=sample.dtype, device=sample.device)
            ready = []
            for batch in batches:
                if not batch.numel():
                    continue
                filtered = batch[~torch.isin(batch, pinned_t)]
                if filtered.numel():
                    ready.append(filtered)
            if ready:
                release(*ready, **kwargs)
            return
        if not self.tracked_by_pool[pool] and not self.pinned_slots_by_pool[pool]:
            release(*batches, **kwargs)
            return
        rows = [
            batch.detach().cpu().tolist() if batch.numel() else [] for batch in batches
        ]
        with self.lock:
            changes, ready = set(), []
            for batch, slots in zip(batches, rows, strict=True):
                reusable = []
                for position, value in enumerate(slots):
                    slot = pool, value
                    owners = self.by_slot.pop(slot, None)
                    if owners is not None:
                        self.tracked_by_pool[pool] -= 1
                        if self.refs[slot] > 0:
                            self.resident_pinned_slots_by_pool[pool] -= 1
                        for key, name in owners:
                            del self.catalog[key][name]
                            if not self.catalog[key]:
                                del self.catalog[key]
                                self._key_gen.pop(key, None)
                            changes.add(key)
                    if self.refs[slot]:
                        if slot not in self.deferred:
                            self.deferred[slot] = (
                                batch[position : position + 1],
                                kwargs,
                            )
                    else:
                        reusable.append(position)
                if reusable:
                    ready.append(
                        batch if len(reusable) == len(batch) else batch[reusable]
                    )
            self.on_change(changes)
        if ready:
            release(*ready, **kwargs)

    def drain(self) -> None:
        # Allocator tensors belong to the scheduler's device stream.
        if threading.get_ident() != self.owner or not self.deferred:
            return
        with self.lock:
            for slot in list(self.deferred):
                if not self.refs[slot]:
                    values, kwargs = self.deferred.pop(slot)
                    self.releasers[slot[0]](values, **kwargs)

    def clear(self, pool: PoolName | None = None) -> None:
        with self.lock:
            if pool is None:
                if self.pins:
                    raise RuntimeError("Cannot clear slots with active remote readers")
                old_keys = set(self.catalog.keys())
                self.catalog = defaultdict(dict)
                self.by_slot.clear()
                self.tracked_by_pool.clear()
                self.resident_pinned_slots_by_pool.clear()
                self._key_gen.clear()
                self._orphaned_by_key.clear()
                self._orphan_keys_by_slot.clear()
                self.on_change(old_keys)
                return
            if self.pinned_slots_by_pool[pool]:
                raise RuntimeError(
                    f"Cannot clear {pool} slots with active remote readers"
                )
            changed = set()
            for slot in [s for s in self.by_slot if s[0] == pool]:
                owners = self.by_slot.pop(slot)
                self.tracked_by_pool[pool] -= 1
                for key, name in owners:
                    self.catalog[key].pop(name, None)
                    if not self.catalog[key]:
                        del self.catalog[key]
                        self._key_gen.pop(key, None)
                    changed.add(key)
            self.resident_pinned_slots_by_pool[pool] = 0
            for orphan_key in list(self._orphaned_by_key):
                entries = self._orphaned_by_key[orphan_key]
                keep = []
                for gen, orphan_slot in entries:
                    if orphan_slot[0] != pool:
                        keep.append((gen, orphan_slot))
                        continue
                    orphan_keys = self._orphan_keys_by_slot.get(orphan_slot)
                    if orphan_keys is not None:
                        orphan_keys.discard(orphan_key)
                        if not orphan_keys:
                            self._orphan_keys_by_slot.pop(orphan_slot, None)
                if keep:
                    self._orphaned_by_key[orphan_key] = keep
                else:
                    self._orphaned_by_key.pop(orphan_key, None)
            self.deferred = {
                slot: value for slot, value in self.deferred.items() if slot[0] != pool
            }
            self.on_change(changed)

    def attach(self, allocator, pool: PoolName, release_name, drain_methods) -> None:
        release = getattr(allocator, release_name)
        self.releasers[pool] = release

        @wraps(release)
        def guarded_release(*batches, **kwargs):
            self.release(pool, batches, kwargs)

        setattr(allocator, release_name, guarded_release)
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
            self.full_pools,
            self.terminal_pools,
            self.component_pools,
        ) = self._index_pools(params)
        if (
            self.terminal_pools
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

        self.guard = SlotGuard(self._metadata_changed)
        self.guard.attach(
            allocator,
            PoolName.KV,
            release_name="_release_page_ids",
            drain_methods=("available_size", "alloc", "alloc_extend", "alloc_decode"),
        )
        if self.terminal_pools:
            (checkpoint_pool,) = pools_by_source.keys() - {PoolName.KV}
            self.guard.attach(
                allocator.state_slots,
                checkpoint_pool,
                release_name="free",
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
        full_pools = pools_by_source[PoolName.KV]
        terminal_pools = self.pools.keys() - full_pools
        component_pools = {
            slot.component.lower(): pools_by_source[
                slot.host_pool
                or (
                    PoolName.KV if slot.family == TREE_TOKEN else slot.component.lower()
                )
            ]
            for slot in params.tree_slots
        }
        return pools_by_source, full_pools, terminal_pools, component_pools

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

    def _metadata_changed(self, keys) -> None:
        if self.metadata is None or not keys:
            return
        snapshots = {}
        for key in keys:
            record = self.guard.catalog.get(key, {})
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
            full_pages, pages = self.guard.restorable(
                message["keys"], self.full_pools, self.terminal_pools
            )
            return {
                "full_pages": full_pages,
                "pages": pages,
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
            available, valid_ends = [], []
            endpoint = self.peers[worker]
            try:
                response = self._call(endpoint, "lookup", keys=hashes)
                available = list(range(1, response["full_pages"] + 1))
                valid_ends = response["pages"]
                if "identity" in response and "server_mono" in response:
                    self._peer_clock[endpoint] = (
                        response["identity"],
                        float(response["server_mono"]),
                        time.monotonic(),
                    )
            except (OSError, ValueError):
                logger.debug("Supernode lookup failed for %s", worker, exc_info=True)
            return LookupCoverage(available, valid_ends)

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
        try:
            pin_fields: dict[str, Any] = {
                "ttl": PIN_VALID_SECONDS,
                "expires": time.time() + PIN_VALID_SECONDS,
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
            self.unpin_worker.submit(self._release, endpoint, lease)

    def _release(self, endpoint: str, lease: str) -> None:
        for delay in (0, 0.02, 0.1, 0.5):
            if delay:
                time.sleep(delay)
            try:
                self._call(
                    endpoint,
                    "unpin",
                    lease=lease,
                    ttl=PIN_VALID_SECONDS,
                    expires=time.time() + PIN_VALID_SECONDS,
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
                t.name in self.guard.catalog.get(key, {})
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
        :func:`create_peer_transport` (``ipc``, ``fabric``, or ``dynamic``).
      - ``backend="dynamic"`` -> custom :class:`PeerTier` subclass via
        ``peer_module_path`` + ``peer_class`` when replacing the control plane too.
    """
    peer_cfg = config.get("peer")
    if peer_cfg is None:
        if "peers" not in config:
            return None
        backend = "default"
        resolved_cfg = dict(config)
    else:
        if not isinstance(peer_cfg, dict):
            raise ValueError("Supernode 'peer' config must be a JSON object")
        if peer_cfg.get("enabled") is False:
            return None
        backend = peer_cfg.get("backend", "default")
        if backend in ("none", "disabled"):
            return None
        resolved_cfg = {
            **{
                k: config[k] for k in ("model_id", "domain", "transport") if k in config
            },
            **peer_cfg,
        }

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

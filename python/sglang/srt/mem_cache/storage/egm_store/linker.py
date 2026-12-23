# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to SGLang project

"""Direct linker over standalone EGM store services (FULL MHA NHD, DSA; TP, no PP / CP).

Loaded through the ``dynamic`` external-linker backend::

    --enable-unified-cache-external-linker --unified-cache-external-linker-backend dynamic
    --unified-cache-external-linker-config '{"linker": "EGMDirectLinker",
        "linker_module_path": "sglang.srt.mem_cache.storage.egm_store.linker",
        "linker_extra_config": {"stores": ["/tmp/egm-numa0.sock", "tcp://10.0.0.2:29600"],
                                "secret_file": "/shared/job/egm.secret", "namespace": "<model+weights>",
                                "master": "tcp://10.0.0.1:29700"}}'

The Engine never owns EGM: the services (``service.py``) do, so the Engine can
run CUDA Graph and read any NUMA's slab, on this node or another node of the same
NVLink domain. One page is one object holding every pool entry of the page, in
entry order: K of every layer then V (NHD MHA), or latent KV of every layer then
indexer K (DSA). Plain single-pool ``MLATokenToKVPool`` is rejected by
``resolve_hybrid_device_pool_group``; only KV-page-indexed pools (NHD MHA, DSA,
or compatible hybrid KV-indexed pool groups) are supported. A fully head-sharded
pool (MHA) keys its objects per TP rank and every rank writes its own. When GQA
replication makes consecutive ranks share a KV-head shard, one owner per
replication subgroup writes a subgroup-keyed object; a replicated pool (DSA)
shares one object across ranks and only its replica owner writes it. Every rank
reads by default; with ``"broadcast": true`` in layer-wise mode the owner reads
and broadcasts each layer to the other ranks.

Placement and discovery:

* With ``master`` (``master.py``): a lookup and the pre-write dedup are one
  master RPC each; the Engine connects to every store the master lists and
  re-imports a store's slab when it restarts. Offloads go to the write stores
  without evicting; pages that do not fit go to the store the master places them
  on, and only then to a write store with LRU eviction. If the master is
  unreachable, the Engine falls back to the mode below.
* Write stores: ``write_store`` alone by default. ``write_stores`` (indices into
  ``stores``, normally every store on this node) fills each of them and takes
  turns evicting them, so no store only ever receives spill and stops rotating.
* Without a master: offloads go to ``write_store`` (by default the first
  configured store, normally this GPU's NUMA); a lookup asks every connected
  store in parallel and loads each page from the first store that holds it.

Data plane: ``kv_peer_read``. Each store slab is imported once, writable, through
one ``KvPeerReader`` per Engine process (default ``num_read_streams=6`` and
``num_blocks=16``, spreading multi-store reads across CUDA streams by source
region while keeping CTA usage within SM budgets). A lookup on a reading rank
already leases the pages it found (``pin_on_lookup``, default on, like a Mooncake
lookup) and caches those leases per request (``reuse_lookup_lease``, default on)
so ``_load_batch`` reuses them without a second acquire RPC and releases them
immediately on load completion or cancellation; ``parallel_acquire`` (default on)
issues multi-store acquire RPCs concurrently. Loads wait for the forward, reuse
or pin every page (one lease per store), build the read plan, then submit one
batch with read groups of ``layers_per_group`` layers per store ("auto": every
layer in one group for a small load, else 4); layer ``l`` completes as soon as
its group lands, so the forward overlaps the remaining layers. Three switches are
off by default: ``overlap_load_prep`` builds the read plan once the page indices
exist and waits for the forward only before submitting; ``lease_renewals`` lets a
load still running with a quarter of its pins left renew them; ``freeze_gc``
freezes GC at the first load or offload. Offloads run on their own thread:
``alloc`` (skips keys already stored), one write batch of whole page objects,
``commit``. With ``touch_prefix`` (default on, gated by ``touch_gate="evict"``
and parallelized by ``parallel_touch``, default on) each offloaded chain is
followed, on the same thread, by one ``touch`` per evicting store holding pages
of its whole prefix, keeping a reused prefix's head newer than tails written
after it while skipping all touch RPCs when stores are not evicting. Master RPCs
default to binary ``msgspec`` msgpack (``master_protocol="msgpack"``) with
automatic JSON fallback on the master.
"""

import hashlib
import json
import logging
import math
import os
import socket
import threading
import time
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from typing import Any

import msgspec
import numpy as np
import torch

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
    KvPeerReader,
    PeerBuffer,
    PeerWriteBuffer,
    ReadGroup,
    ReadState,
    WriteGroup,
)
from sglang.srt.mem_cache.unified_cache.linker_mla_dedup import (
    LinkerMLADedupBroadcaster,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    LookupCoverage,
    UncertainCopyError,
    UnifiedCacheLinker,
)
from sglang.srt.utils import freeze_gc

from ._fanout import _FanoutClient, _FanoutCoordinator
from .service import EXISTS, FULL, MAX_TTL_MS, StoreClient, cluster_uuid

logger = logging.getLogger(__name__)

# Measured on Qwen2-1.5B: 32 pages (56 MiB) gain from one group, 256 pages (448 MiB) from 4 layers per group.
_AUTO_SINGLE_GROUP_BYTES = 128 << 20
_AUTO_LAYERS_PER_GROUP = 4
# Retire dynamically discovered stores absent from this many consecutive full master snapshots.
_MEMBER_RETIRE_MISSES = 3

_ALLOWED_CONFIG_KEYS = frozenset(
    {
        "store_path",
        "stores",
        "write_store",
        "write_stores",
        "pin_on_lookup",
        "pin_on_lookup_coverage",
        "secret_file",
        "lease_ttl_ms",
        "namespace",
        "audit_path",
        "fault_dir",
        "read_only",
        "master",
        "master_protocol",
        "refresh_s",
        "broadcast",
        "num_blocks",
        "num_read_streams",
        "layers_per_group",
        "single_group_bytes",
        "no_spill",
        "write_copy_engine",
        "offload_rank",
        "overlap_load_prep",
        "freeze_gc",
        "lease_renewals",
        "touch_prefix",
        "touch_gate",
        "parallel_acquire",
        "parallel_touch",
        "reuse_lookup_lease",
        "rpc_timeout_s",
        "prefetch_workers",
        "prefetch_fanout",
        "fanout_timeout_s",
        "fixed_fabric_pool",
        "transport",
    }
)


def _chunks(num_layers, per_group):
    return tuple(
        tuple(range(first, min(first + per_group, num_layers)))
        for first in range(0, num_layers, per_group)
    )


# kv_peer_read's alignment for page sizes, strides and offsets (PAGE_ALIGN_BYTES).
_PAGE_ALIGN = 128
# Arbitrary bound on remembered key -> store routes between lookup and load.
_ROUTE_CACHE_KEYS = 1 << 20
# Arbitrary; one thread per store asked in parallel, an NVL72 has at most 36 stores.
_FANOUT_THREADS = 36
_MASTER_ERRORS = (ConnectionError, RuntimeError, PermissionError)


def _ms(start, end):
    return round((end - start) * 1e3, 3)


def _parse_bool(config, key, default):
    if key not in config:
        return default
    value = config[key]
    if not isinstance(value, bool):
        raise ValueError(f"EGM linker setting {key!r} must be a bool, got {value!r}")
    return value


def _parse_int(config, key, default, min_value=None, max_value=None):
    if key not in config:
        value = default
    else:
        value = config[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"EGM linker setting {key!r} must be an int, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValueError(
            f"EGM linker setting {key!r} must be >= {min_value}, got {value!r}"
        )
    if max_value is not None and value > max_value:
        raise ValueError(
            f"EGM linker setting {key!r} must be <= {max_value}, got {value!r}"
        )
    return value


def _parse_float(config, key, default, positive=False, allow_none=False):
    value = config.get(key, default)
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"EGM linker setting {key!r} must be a number, got None")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"EGM linker setting {key!r} must be a number, got {value!r}")
    try:
        num = float(value)
    except OverflowError as error:
        raise ValueError(
            f"EGM linker setting {key!r} must be finite, got {value!r}"
        ) from error
    if not math.isfinite(num):
        raise ValueError(f"EGM linker setting {key!r} must be finite, got {value!r}")
    if positive and num <= 0.0:
        raise ValueError(f"EGM linker setting {key!r} must be > 0, got {value!r}")
    return num


def _parse_touch_gate(value):
    if value in ("evict", "always", None, False):
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            "EGM linker setting 'touch_gate' must be 'evict', 'always', None, False, "
            f"or a ratio in [0, 1], got {value!r}"
        )
    try:
        ratio = float(value)
    except OverflowError as error:
        raise ValueError(
            f"EGM linker setting 'touch_gate' must be finite, got {value!r}"
        ) from error
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError(
            f"EGM linker setting 'touch_gate' ratio must be in [0, 1], got {value!r}"
        )
    return ratio


class _EgmConfig(msgspec.Struct, frozen=True):
    addresses: tuple[str, ...]
    namespace: str
    write_store: int
    write_stores: tuple[int, ...]
    offload_rank: int
    num_blocks: int
    num_read_streams: int
    prefetch_workers: int
    prefetch_fanout: bool
    fanout_timeout_s: float
    auto_groups: bool
    layers_per_group: int
    single_group_bytes: int
    audit_path: str | None
    fault_dir: str | None
    read_only: bool
    touch_prefix: bool
    touch_gate: Any
    no_spill: bool
    lease_ttl_ms: float | None
    parallel_acquire: bool
    parallel_touch: bool
    reuse_lookup_lease: bool
    rpc_timeout_s: float | None
    overlap_load_prep: bool
    freeze_gc: bool
    lease_renewals: int
    secret_file: str | None
    master: str | None
    master_protocol: str
    refresh_s: float
    write_copy_engine: bool
    pin_on_lookup: bool
    pin_on_lookup_coverage: bool
    broadcast: bool


def _parse_optional_str(config, key):
    value = config.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"EGM linker setting {key!r} must be a non-empty string or None, got {value!r}"
        )
    return value


def _parse_egm_config(raw_config) -> _EgmConfig:
    config = dict(raw_config or {})
    unknown = set(config) - _ALLOWED_CONFIG_KEYS
    if unknown:
        raise ValueError(f"Unknown EGM linker settings: {sorted(unknown)}")

    raw_stores = config.get("stores")
    raw_store_path = config.get("store_path")
    if raw_stores is not None and raw_store_path is not None:
        raise ValueError(
            "EGM linker settings 'stores' and 'store_path' are mutually exclusive"
        )
    if raw_stores is not None:
        if not isinstance(raw_stores, (list, tuple)):
            raise ValueError(
                f"EGM linker setting 'stores' must be a list of addresses, got {type(raw_stores).__name__}"
            )
        if not raw_stores or any(
            not isinstance(a, str) or not a.strip() for a in raw_stores
        ):
            raise ValueError(
                "EGM linker setting 'stores' must contain non-empty strings"
            )
        addresses = tuple(raw_stores)
        if len(set(addresses)) != len(addresses):
            raise ValueError("EGM linker setting 'stores' must not contain duplicates")
    elif raw_store_path is not None:
        if not isinstance(raw_store_path, str) or not raw_store_path.strip():
            raise ValueError(
                "EGM linker setting 'store_path' must be a non-empty string"
            )
        addresses = (raw_store_path,)
    else:
        addresses = ()

    namespace = config.get("namespace")
    if not addresses or not isinstance(namespace, str) or not namespace.strip():
        raise ValueError("EGM linker needs stores (or store_path) and namespace")

    num_stores = len(addresses)
    write_store = _parse_int(
        config, "write_store", 0, min_value=0, max_value=num_stores - 1
    )
    if "write_stores" in config and config["write_stores"] is not None:
        raw_ws = config["write_stores"]
        if not isinstance(raw_ws, (list, tuple)) or not raw_ws:
            raise ValueError(
                "EGM linker setting 'write_stores' must be a non-empty list of store indices"
            )
        parsed_ws = []
        for idx in raw_ws:
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise ValueError(
                    f"EGM linker 'write_stores' index must be an int, got {idx!r}"
                )
            if not 0 <= idx < num_stores:
                raise ValueError(
                    f"EGM linker 'write_stores' index {idx} is out of range [0, {num_stores - 1}]"
                )
            parsed_ws.append(idx)
        if len(set(parsed_ws)) != len(parsed_ws):
            raise ValueError(
                "EGM linker setting 'write_stores' must not contain duplicate indices"
            )
        write_stores = tuple(parsed_ws)
    else:
        write_stores = (write_store,)

    raw_lpg = config.get("layers_per_group", "auto")
    if raw_lpg == "auto":
        auto_groups = True
        layers_per_group = _AUTO_LAYERS_PER_GROUP
    else:
        auto_groups = False
        layers_per_group = _parse_int(
            {"layers_per_group": raw_lpg},
            "layers_per_group",
            _AUTO_LAYERS_PER_GROUP,
            min_value=1,
        )

    master = _parse_optional_str(config, "master")
    audit_path = _parse_optional_str(config, "audit_path")
    fault_dir = _parse_optional_str(config, "fault_dir")
    secret_file = _parse_optional_str(config, "secret_file")

    master_protocol = config.get("master_protocol", "msgpack")
    if master_protocol not in ("msgpack", "json"):
        raise ValueError(
            f"EGM linker setting 'master_protocol' must be 'msgpack' or 'json', got {master_protocol!r}"
        )

    if "fixed_fabric_pool" in config:
        _parse_bool(config, "fixed_fabric_pool", False)
    if "transport" in config and config["transport"] is not None:
        if not isinstance(config["transport"], (str, dict)):
            raise ValueError("EGM linker setting 'transport' must be a string or dict")

    lease_ttl_ms = _parse_float(
        config, "lease_ttl_ms", None, positive=True, allow_none=True
    )
    if lease_ttl_ms is not None and not 1.0 <= lease_ttl_ms <= MAX_TTL_MS:
        raise ValueError(
            f"EGM linker setting 'lease_ttl_ms' must be in [1, {MAX_TTL_MS}], got {lease_ttl_ms!r}"
        )

    parallel_acquire = _parse_bool(config, "parallel_acquire", True)
    pin_on_lookup = _parse_bool(config, "pin_on_lookup", True)

    return _EgmConfig(
        addresses=addresses,
        namespace=namespace,
        write_store=write_store,
        write_stores=write_stores,
        offload_rank=_parse_int(config, "offload_rank", 0, min_value=0),
        num_blocks=_parse_int(config, "num_blocks", 16, min_value=1),
        num_read_streams=_parse_int(config, "num_read_streams", 6, min_value=1),
        prefetch_workers=_parse_int(config, "prefetch_workers", 4, min_value=1),
        prefetch_fanout=_parse_bool(config, "prefetch_fanout", False),
        fanout_timeout_s=_parse_float(config, "fanout_timeout_s", 15.0, positive=True),
        auto_groups=auto_groups,
        layers_per_group=layers_per_group,
        single_group_bytes=_parse_int(
            config, "single_group_bytes", _AUTO_SINGLE_GROUP_BYTES, min_value=0
        ),
        audit_path=audit_path,
        fault_dir=fault_dir,
        read_only=_parse_bool(config, "read_only", False),
        touch_prefix=_parse_bool(config, "touch_prefix", True),
        touch_gate=_parse_touch_gate(config.get("touch_gate", "evict")),
        no_spill=_parse_bool(config, "no_spill", False),
        lease_ttl_ms=lease_ttl_ms,
        parallel_acquire=parallel_acquire,
        parallel_touch=_parse_bool(config, "parallel_touch", parallel_acquire),
        reuse_lookup_lease=_parse_bool(config, "reuse_lookup_lease", True),
        rpc_timeout_s=_parse_float(
            config, "rpc_timeout_s", 5.0, positive=True, allow_none=True
        ),
        overlap_load_prep=_parse_bool(config, "overlap_load_prep", False),
        freeze_gc=_parse_bool(config, "freeze_gc", False),
        lease_renewals=_parse_int(config, "lease_renewals", 0, min_value=0),
        secret_file=secret_file,
        master=master,
        master_protocol=master_protocol,
        refresh_s=_parse_float(config, "refresh_s", 1.0, positive=True),
        write_copy_engine=_parse_bool(config, "write_copy_engine", False),
        pin_on_lookup=pin_on_lookup,
        pin_on_lookup_coverage=_parse_bool(
            config, "pin_on_lookup_coverage", pin_on_lookup
        ),
        broadcast=_parse_bool(config, "broadcast", False),
    )


class _PrefixTouch(msgspec.Struct, frozen=True):
    """An offload-queue task that touches a stored prefix; it reports no offload result."""

    keys: list[str]


class _EvictOffload(msgspec.Struct, frozen=True):
    """An eviction write-back offload whose completion is reported to its future only."""

    by_name: dict
    ready: Any
    queued: float
    future: Any


class _CachedLease(msgspec.Struct, frozen=True):
    """Lookup/coverage lease bound to one store slab epoch for reuse or explicit release."""

    store_id: str
    epoch: str
    keys: list[str]
    token: str
    offsets: list[int]
    deadline: float


class _Layout:
    """Page-object geometry over every pool entry, for ``kv_peer_read``.

    The object holds each entry's buffers in entry order, e.g. K of every layer
    then V for MHA, or latent KV of every layer then indexer K for DSA. A store
    slot holds one object, so ``slot offset // slot_bytes`` is the page id on the
    store side. ``rows`` is uint64 [entries, pages]: an entry's row of a page (its
    first token for a token-row pool, the page itself for a page-row pool such as
    the indexer).
    """

    def __init__(self, entries, num_layers):
        # (entry, local base, page bytes, local buffer capacity in pages, offset in the object)
        self.items = []
        rows_per_page = []
        per_layer = [[] for _ in range(num_layers)]
        offset = 0
        for e, entry in enumerate(entries):
            if not entry.packed or len(entry.components) != 1:
                raise ValueError(
                    f"EGM linker needs one packed component group per pool ({entry.name})"
                )
            spans, first = set(), len(self.items)
            for (base, stride, size), buffer in zip(
                entry.buffer_meta[0], entry.kv_buffer
            ):
                if size % stride or size % _PAGE_ALIGN or base % _PAGE_ALIGN:
                    raise ValueError(
                        f"EGM linker needs whole, {_PAGE_ALIGN}-byte aligned pages ({entry.name})"
                    )
                spans.add(size // stride)
                self.items.append((e, base, size, buffer.nbytes // size, offset))
                offset += size
            if len(spans) != 1:
                raise ValueError(
                    f"EGM linker needs one page geometry per pool ({entry.name})"
                )
            rows_per_page.append(spans.pop())
            for layer in range(num_layers):
                mapped = entry.layer_mapping.get(layer)
                if mapped is None:
                    continue
                mapped = [mapped] if isinstance(mapped, int) else list(mapped)
                per_layer[layer] += [first + i for i in mapped]
        self.object_bytes = offset
        # The store rounds a slot up to its alignment; every item size is aligned, so this is exact.
        self.slot_bytes = -(-offset // _PAGE_ALIGN) * _PAGE_ALIGN
        self.rows_per_page = np.array(rows_per_page, dtype=np.uint64)
        # A compact DSA indexer skips shared-topk layers, so layers may carry different item counts.
        self.layer_items = tuple(tuple(x) for x in per_layer)

    def local_pages(self, rows):
        """int64 [entries, pages]: page ids in each entry's own buffers."""
        per_page = self.rows_per_page[:, None]
        if (rows % per_page).any():
            raise ValueError("EGM linker: a page row is not on a page boundary")
        return (rows // per_page).astype(np.int64)

    @staticmethod
    def spaces(local):
        """Entries whose page ids agree, as tuples; one tuple when every pool is indexed alike."""
        groups = []
        for e in range(local.shape[0]):
            for group in groups:
                if np.array_equal(local[group[0]], local[e]):
                    group.append(e)
                    break
            else:
                groups.append([e])
        return tuple(tuple(g) for g in groups)


class _TimedCounter(LayerWiseLoadCounter):
    """Records how long the forward thread actually blocks on each load batch ("exposed wait")."""

    def __init__(self, num_layers, on_layer_ready=None):
        super().__init__(num_layers, on_layer_ready)
        self.exposed = {}
        self.uncertain_error = None

    def wait_until(self, threshold):
        index = self.consumer_index
        start = time.perf_counter()
        super().wait_until(threshold)
        if index in self.futures:
            self.exposed[index] = (
                self.exposed.get(index, 0.0) + time.perf_counter() - start
            )
        if self.uncertain_error is not None:
            raise self.uncertain_error


class _Stores:
    """Connected stores by store id; a replaced or retired client is closed once no copy still uses it.

    A store that restarts owns a new slab; its old import must stay mapped until
    every in-flight gather through it has drained.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._clients = {}  # store_id -> StoreClient
        self._busy = Counter()  # id(client) -> holders
        self._retired = {}  # id(client) -> client still held

    def ids(self):
        with self._lock:
            return list(self._clients)

    def get(self, store_id):
        with self._lock:
            return self._clients.get(store_id)

    def install(self, client):
        with self._lock:
            old = self._clients.get(client.store_id)
            self._clients[client.store_id] = client
            idle = None
            if old is not None:
                self._retired[id(old)] = old
                idle = self._take_idle(old)
        if idle is not None:
            _close_quietly(idle)

    def retire(self, store_id):
        """Remove ``store_id`` from active clients and close it once in-flight holders drain."""
        with self._lock:
            old = self._clients.pop(store_id, None)
            idle = None
            if old is not None:
                self._retired[id(old)] = old
                idle = self._take_idle(old)
        if idle is not None:
            _close_quietly(idle)
        return old is not None

    def hold(self, store_id):
        """The current client of ``store_id``, kept open until ``unhold``; None if unknown."""
        with self._lock:
            client = self._clients.get(store_id)
            if client is not None:
                self._busy[id(client)] += 1
            return client

    def unhold(self, client):
        with self._lock:
            self._busy[id(client)] -= 1
            idle = self._take_idle(client)
        if idle is not None:
            _close_quietly(
                idle
            )  # Outside the lock: closing unmaps and may wait on an RPC.

    def _take_idle(self, client):
        if id(client) in self._retired and self._busy[id(client)] <= 0:
            del self._retired[id(client)]
            self._busy.pop(id(client), None)
            return client
        return None

    def region_ids(self):
        """Region ids of every mapped slab, current or retired-but-held."""
        with self._lock:
            clients = list(self._clients.values()) + list(self._retired.values())
        return {c.region.region_id for c in clients if c.region is not None}

    def close_all(self):
        with self._lock:
            clients = list(self._clients.values()) + list(self._retired.values())
            self._clients, self._retired = {}, {}
        for client in clients:
            _close_quietly(client)


class _UncertainCopy(UncertainCopyError):
    """kv_peer_read could not tell whether a failed copy stopped writing."""


class _LeaseMiss(Exception):
    """Internal signal to fall back from cached lookup leases to _acquire_all."""


def _close_quietly(client):
    try:
        client.close()
    except Exception as error:  # noqa: BLE001 - an uncertain copy keeps its region mapped
        logger.error("EGM: keeping the slab of %s mapped: %s", client.store_id, error)


class EGMDirectLinker(UnifiedCacheLinker):
    supported_load_modes: tuple[str, ...] = ("layer_wise", "prefetch")

    def __init__(
        self,
        server_args,
        params,
        components=None,
        extra_config=None,
        forward_stream=None,
        load_mode=None,
    ):
        cfg = _parse_egm_config(extra_config)
        if load_mode is not None:
            self.load_mode = load_mode
        if params.pp_size != 1 or params.attn_cp_size != 1:
            raise ValueError("EGM linker supports PP1 / attention CP1 only")
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        self.pool_group = resolve_hybrid_device_pool_group(
            kvcache=kvcache,
            page_size=self.page_size,
            params=params,
            components=components,
        )
        self.pools = self.pool_group.entry_map
        self.entries = self.pool_group.entries
        # One object per page holds every entry, so every entry must be indexed by KV pages.
        if any(e.indices_from_pool != PoolName.KV for e in self.entries):
            raise ValueError(
                "EGM linker supports pools indexed by KV pages only (FULL MHA NHD, DSA), "
                f"got {sorted((str(e.name), str(e.indices_from_pool)) for e in self.entries)}"
            )
        self._validate_pool_layouts(kvcache)
        self.num_layers = self.pool_group.num_layers
        self.layout = _Layout(self.entries, self.num_layers)
        self.device = self.entries[0].kv_buffer[0].device.index
        # Debug switch: which TP rank owns replicated pages (default 0), to move the
        # write-back copy off TP0 while the owner still reads and broadcasts.
        self._init_tp(params, offload_rank=cfg.offload_rank)
        self.prefix = self._key_prefix(cfg.namespace)
        self.num_blocks = cfg.num_blocks
        self.num_read_streams = cfg.num_read_streams
        self.prefetch_workers = cfg.prefetch_workers
        self.prefetch_fanout = cfg.prefetch_fanout
        self.fanout_timeout_s = cfg.fanout_timeout_s
        self._auto_groups = cfg.auto_groups
        self._single_group_bytes = cfg.single_group_bytes
        self._layer_chunks = _chunks(self.num_layers, cfg.layers_per_group)
        self._one_chunk = _chunks(self.num_layers, self.num_layers)
        self._buffers_lock = threading.Lock()
        self._buffers = {}  # (direction, region id, residue, layers, space) -> buffer tuple
        self.audit_path = cfg.audit_path
        if self.audit_path and self.tp_size > 1:
            stem, dot, suffix = self.audit_path.rpartition(".")
            self.audit_path = (
                f"{stem}.tp{self.tp_rank}.{suffix}"
                if dot
                else f"{self.audit_path}.tp{self.tp_rank}"
            )
        self._audit_lock = threading.Lock()
        self._audit_stream = None
        self._audit_error_logged = False
        self.fault_dir = cfg.fault_dir
        # A consumer-only Engine: restores from the store but never offloads to it.
        self.read_only = cfg.read_only
        # Only the rank that writes touches; the others would repeat its RPCs.
        # Enabled by default with touch_gate="evict" (zero touch RPCs while stores are not evicting).
        self.wants_prefix_touch = (
            cfg.touch_prefix and self.offload_owner and not self.read_only
        )
        # Gate prefix touches: "evict" (default, only stores that have evicted),
        # "always", or a usage ratio in (0, 1] (e.g. 0.85).
        self.touch_gate = cfg.touch_gate
        # key -> store an offload wrote it to or found it in; read by touch_prefix only.
        self._offloaded = OrderedDict()
        self._offload_io_lock = threading.Lock()
        self._store_evicting = {}
        self._store_usage = {}
        # Debug switch: evict the local store instead of spilling through the master.
        self.no_spill = cfg.no_spill
        self.lease_ttl_ms = cfg.lease_ttl_ms
        # Parallelize multi-store acquire / touch RPCs via _fanout_pool (default on).
        self.parallel_acquire = cfg.parallel_acquire
        self.parallel_touch = cfg.parallel_touch
        # Cache lookup leases per rid and reuse them in _load_batch instead of re-acquiring (default on).
        self.reuse_lookup_lease = cfg.reuse_lookup_lease
        self.rpc_timeout_s = cfg.rpc_timeout_s
        self._lookup_leases_lock = threading.Lock()
        self._lookup_leases = {}
        # Like the Mooncake linker: build each load (rows, pins, read plan) once the page
        # indices exist, wait for the forward only before submitting the copy.
        self.overlap_load_prep = cfg.overlap_load_prep
        # Keep the model's long-lived objects out of cyclic GC scans once traffic starts.
        self.freeze_gc = cfg.freeze_gc
        self.gc_frozen = False
        # A load that outlives its pins renews them between layers, at most this many times.
        self.lease_renewals = cfg.lease_renewals
        self.master_protocol = cfg.master_protocol
        self.refresh_s = cfg.refresh_s
        self.write_copy_engine = cfg.write_copy_engine
        self.pin_on_lookup = cfg.pin_on_lookup
        self.pin_on_lookup_coverage = cfg.pin_on_lookup_coverage
        self.host = socket.gethostname()
        self._routes = OrderedDict()  # key -> id of the store that held it at lookup
        self._routes_lock = threading.Lock()
        self._evict_turn = 0
        self._static_store_ids = frozenset()
        self._dynamic_missed = {}
        self._member_retire_misses = _MEMBER_RETIRE_MISSES

        # Initialize every owned resource handle before acquiring any, so partial
        # initialization failures roll back cleanly in close().
        self.master = None
        self.reader = None
        self._pinned_reader = None
        self.stores = _Stores()
        self._addresses = {}  # store_id -> configured address (Unix socket for local stores)
        self._fanout_pool = None
        self.broadcaster = None
        self.broadcast_loads = {}
        self.layer_done_counter = None
        self.pending_loads = {}
        self.load_queue, self.offload_queue, self.offload_results = (
            Queue(),
            Queue(),
            Queue(),
        )
        self.stats = Counter(lookup=0, load=0, offload=0)
        self._stopping = threading.Event()
        self._fail_stopped = threading.Event()
        self._uncertain_error = None
        self._fanout = None
        self._fanout_mode = None
        self._fanout_regions = []
        self._fanout_items = []
        self._fanout_seq = 0
        self._fanout_seq_lock = threading.Lock()
        self._prefetch_pool = None
        self.load_thread = None
        self.offload_thread = None
        self.membership_thread = None

        try:
            # Opened once: lookup audits run on the scheduler thread, and an open per
            # event costs ~0.6 ms on a network filesystem (Lustre, measured).
            self._audit_stream = (
                open(self.audit_path, "a", buffering=1) if self.audit_path else None
            )
            self.secret = (
                Path(cfg.secret_file).read_text().strip() if cfg.secret_file else None
            )
            if cfg.secret_file and not self.secret:
                raise ValueError(f"EGM secret file {cfg.secret_file!r} is empty")
            if cfg.master:
                from .master import MasterClient

                self.master = MasterClient(
                    cfg.master,
                    secret=self.secret,
                    timeout=self.rpc_timeout_s,
                    protocol=self.master_protocol,
                )
            start = time.perf_counter()
            self.domain = (
                cluster_uuid()
                if self.master is not None
                or any(a.startswith("tcp://") for a in cfg.addresses)
                else None
            )
            # One reader per Engine process (its device); every store slab is imported through it.
            # Write-throughs on the copy engines take no SMs from the forward beside them.
            self.reader = KvPeerReader(
                self.device,
                num_blocks=self.num_blocks,
                num_read_streams=self.num_read_streams,
                copy_engine_writes=self.write_copy_engine,
            )
            configured = []
            for address in cfg.addresses:
                client = self._connect(address)
                self.stores.install(client)
                self._addresses[client.store_id] = address
                configured.append(client)
            self._static_store_ids = frozenset(c.store_id for c in configured)
            write_client = configured[cfg.write_store]
            self.write_id, self.numa = write_client.store_id, write_client.numa
            # write_store first: it is filled first and is this GPU's own NUMA.
            self.write_ids = list(
                dict.fromkeys(
                    [self.write_id] + [configured[i].store_id for i in cfg.write_stores]
                )
            )
            self._fanout_pool = ThreadPoolExecutor(
                max_workers=_FANOUT_THREADS, thread_name_prefix="egm-lookup"
            )
            connect_import_ms = (time.perf_counter() - start) * 1e3

            kv_sharded = any(pool.placement is not None for pool in self.pools.values())
            if (
                cfg.broadcast
                and self.load_mode == "layer_wise"
                and self.rank_replicated
                and self.tp_size > 1
            ):
                self.broadcaster = LinkerMLADedupBroadcaster.build(
                    self.pool_group,
                    params.tp_cache_group,
                    params.attn_tp_cache_group,
                    kv_sharded=kv_sharded,
                )
            self.layer_done_counter = _TimedCounter(
                self.num_layers,
                self._broadcast_loaded_layers if self.broadcaster is not None else None,
            )
            self._prefetch_pool = self._create_prefetch_pool()
            self._init_prefetch_fanout()
            self.load_thread = threading.Thread(
                target=self._load_loop, daemon=True, name="egm-load"
            )
            self.offload_thread = threading.Thread(
                target=self._offload_loop, daemon=True, name="egm-offload"
            )
            self.load_thread.start()
            self.offload_thread.start()
            if self.master is not None:
                self._sync_members()
                self.membership_thread = threading.Thread(
                    target=self._membership_loop, daemon=True, name="egm-members"
                )
                self.membership_thread.start()
        except BaseException:
            self.close()
            raise

        # The slab is imported once here, so per-load "lease" is the acquire RPC only.
        self._audit(
            "init",
            device=self.device,
            numa=self.numa,
            prefix=self.prefix,
            object_bytes=self.layout.object_bytes,
            pools=[
                dict(name=str(e.name), buffers=len(e.kv_buffer)) for e in self.entries
            ],
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            rank_replicated=self.rank_replicated,
            replica_group_size=self.replica_group_size,
            replica_group_id=self.replica_group_id,
            replica_owner_rank=self.replica_owner_rank,
            offload_owner=self.offload_owner,
            broadcast=self.broadcaster is not None,
            data_plane="kv_peer_read",
            num_blocks=self.num_blocks,
            num_read_streams=self.num_read_streams,
            write_copy_engine=self.write_copy_engine,
            layers_per_group="auto"
            if self._auto_groups
            else len(self._layer_chunks[0]),
            single_group_bytes=self._single_group_bytes if self._auto_groups else None,
            stores=[
                dict(store_id=c.store_id, address=a, host=c.host, numa=c.numa)
                for c, a in zip(configured, cfg.addresses)
            ],
            write_store=self.write_id,
            write_stores=self.write_ids,
            pin_on_lookup=self.pin_on_lookup,
            pin_on_lookup_coverage=self.pin_on_lookup_coverage,
            prefetch_workers=self.prefetch_workers,
            prefetch_fanout=self._fanout_mode,
            touch_prefix=self.wants_prefix_touch,
            touch_gate=self.touch_gate,
            parallel_acquire=self.parallel_acquire,
            parallel_touch=self.parallel_touch,
            reuse_lookup_lease=self.reuse_lookup_lease,
            master=cfg.master,
            cluster_uuid=self.domain,
            connect_import_ms=round(connect_import_ms, 3),
        )
        logger.info(
            "EGM direct linker: stores=%s write_stores=%s master=%s device=%d object=%d B "
            "pools=%s tp=%d/%d replicated=%s replica_group=%d size=%d owner=%d broadcast=%s",
            list(cfg.addresses),
            self.write_ids,
            cfg.master,
            self.device,
            self.layout.object_bytes,
            [str(e.name) for e in self.entries],
            self.tp_rank,
            self.tp_size,
            self.rank_replicated,
            self.replica_group_id,
            self.replica_group_size,
            self.replica_owner_rank,
            self.broadcaster is not None,
        )

    def _validate_pool_layouts(self, kvcache):
        pools = [kvcache, *(entry.device_pool for entry in self.entries)]
        for pool in pools:
            if isinstance(pool, MHATokenToKVPool) and (
                pool.use_hnd or pool.kv_cache_layout != "nhd"
            ):
                raise ValueError(
                    "EGM linker requires NHD layout for MHA KV pools, "
                    f"got kv_cache_layout={pool.kv_cache_layout!r} (use_hnd={pool.use_hnd})"
                )

    def _init_tp(self, params, offload_rank):
        group = params.attn_tp_cache_group or params.tp_cache_group
        self.tp_group = group
        self.tp_rank, self.tp_size = 0, 1
        if torch.distributed.is_initialized():
            self.tp_rank = torch.distributed.get_rank(group=group)
            self.tp_size = torch.distributed.get_world_size(group=group)
        if not 0 <= offload_rank < self.tp_size:
            raise ValueError(
                f"EGM offload_rank {offload_rank} is outside TP size {self.tp_size}"
            )
        # DSA KV is identical on every rank: one rank writes it, every rank may read it.
        # A partially replicated GQA pool (total kv heads < TP size) likewise needs only
        # one writer per replication subgroup; fully sharded pools keep one owner per rank.
        self.rank_replicated = self.pool_group.rank_replicated
        kvcache = params.token_to_kv_pool_allocator.get_kvcache()
        total_kv_heads = (
            kvcache.total_num_kv_heads
            if isinstance(kvcache, MHATokenToKVPool)
            else None
        )
        if self.rank_replicated:
            self.replica_group_size = self.tp_size
            self.replica_group_id = 0
            self.replica_owner_rank = offload_rank
        elif (
            isinstance(total_kv_heads, int)
            and 0 < total_kv_heads < self.tp_size
            and self.tp_size % total_kv_heads == 0
        ):
            self.replica_group_size = self.tp_size // total_kv_heads
            self.replica_group_id = self.tp_rank // self.replica_group_size
            self.replica_owner_rank = self.replica_group_id * self.replica_group_size
        else:
            self.replica_group_size = 1
            self.replica_group_id = self.tp_rank
            self.replica_owner_rank = self.tp_rank
        self.offload_owner = self.tp_rank == self.replica_owner_rank

    def _bind_cuda_device(self):
        if (
            isinstance(self.device, int)
            and self.device >= 0
            and torch.cuda.is_available()
        ):
            torch.cuda.set_device(self.device)

    def _create_prefetch_pool(self):
        if not (self.load_mode == "prefetch" and self.prefetch_workers > 1):
            return None
        pool = ThreadPoolExecutor(
            max_workers=self.prefetch_workers,
            thread_name_prefix="egm-prefetch",
            initializer=self._bind_cuda_device,
        )
        try:
            self._prewarm_prefetch_pool(
                pool, connect_fanout=isinstance(self._fanout, _FanoutClient)
            )
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        return pool

    def _prewarm_prefetch_pool(self, pool, connect_fanout=False):
        if pool is None:
            return
        timeout = min(self.fanout_timeout_s, 5.0)
        barrier = threading.Barrier(self.prefetch_workers)

        def prewarm_worker():
            try:
                self._bind_cuda_device()
                if connect_fanout and isinstance(self._fanout, _FanoutClient):
                    if not self._fanout.ping(timeout=timeout):
                        raise RuntimeError("EGM fanout worker ping failed")
                barrier.wait(timeout=timeout)
            except BaseException:
                barrier.abort()
                raise

        futures = [pool.submit(prewarm_worker) for _ in range(self.prefetch_workers)]
        first_error = None
        for future in futures:
            try:
                future.result()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def _key_prefix(self, namespace):
        schema = [
            namespace,
            self.page_size,
            [
                [
                    str(entry.name),
                    sorted(entry.layer_mapping.items()),
                    [(str(t.dtype), list(t.shape[1:])) for t in entry.kv_buffer],
                ]
                for entry in self.entries
            ],
        ]
        if not self.rank_replicated:
            if self.replica_group_size > 1:
                schema.append(
                    f"tp_group{self.replica_group_id}/{self.tp_size // self.replica_group_size}"
                )
            else:
                schema.append(f"tp{self.tp_rank}/{self.tp_size}")  # A head-sharded pool
        return hashlib.sha256(json.dumps(schema).encode()).hexdigest()[:32] + ":"

    def _audit(self, op, **fields):
        if self._audit_stream is None:
            return
        line = json.dumps(dict(op=op, time_ns=time.time_ns(), **fields)) + "\n"
        with self._audit_lock:
            stream = self._audit_stream
            if stream is None:
                return
            try:
                stream.write(line)
            except OSError as error:
                if not self._audit_error_logged:
                    self._audit_error_logged = True
                    logger.warning("EGM audit write failed: %s", error)

    def _keys(self, keys):
        return [self.prefix + key for key in keys]

    def _connect(self, address):
        return StoreClient(
            address,
            device=self.device,
            secret=self.secret,
            local_cluster_uuid=self.domain,
            reader=self.reader,
            writable=not self.read_only,
            rpc_timeout=self.rpc_timeout_s,
        )

    # ---- intra-node prefetch fanout ----

    def _export_fanout_bundle(self):
        """Export the CUDA allocations backing this rank's local KV buffers."""
        from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
            PeerRegionDescriptor,
        )
        from sglang.srt.utils.cuda_vmm_utils import (
            _get_cuda_driver,
            check_drv,
            export_fabric_handle,
        )

        drv = _get_cuda_driver()
        success = drv.CUresult.CUDA_SUCCESS
        owner_id = f"egm-fanout-{socket.gethostname()}-{os.getpid()}"
        regions = []
        region_index = {}
        item_map = []
        for _, base, size, pages, _ in self.layout.items:
            nbytes = size * pages
            if nbytes <= 0:
                raise ValueError("EGM fanout cannot export an empty KV buffer")
            err, alloc_base, alloc_size = drv.cuMemGetAddressRange(base)
            if err != success:
                raise RuntimeError(f"cuMemGetAddressRange: {err}")
            alloc_base, alloc_size = int(alloc_base), int(alloc_size)
            if base < alloc_base or base + nbytes > alloc_base + alloc_size:
                raise ValueError("EGM fanout KV buffer spans multiple CUDA allocations")
            index = region_index.get(alloc_base)
            if index is None:
                handle = check_drv(
                    drv.cuMemRetainAllocationHandle(alloc_base),
                    "retain fanout allocation",
                )
                try:
                    fabric_handle = export_fabric_handle(handle)
                finally:
                    check_drv(drv.cuMemRelease(handle), "release fanout allocation")
                index = len(regions)
                region_index[alloc_base] = index
                regions.append(
                    PeerRegionDescriptor(
                        version=1,
                        owner_id=owner_id,
                        region_id=f"alloc-{index}",
                        lease_id=uuid.uuid4().hex,
                        size=alloc_size,
                        fabric_handle=fabric_handle,
                        fabric_clique=self.reader._clique,
                        writable=False,
                    )
                )
            item_map.append((index, base - alloc_base))
        return regions, item_map

    def _init_prefetch_fanout(self):
        if not (
            self.prefetch_fanout
            and self.load_mode == "prefetch"
            and self.replica_group_size > 1
            and self.tp_size > 1
            and torch.distributed.is_initialized()
        ):
            return

        payload = None
        coordinator = None
        if self.tp_rank == self.replica_owner_rank:
            try:
                descriptors, item_map = self._export_fanout_bundle()
                group_start = self.replica_group_id * self.replica_group_size
                expected_peers = [
                    rank
                    for rank in range(
                        group_start, group_start + self.replica_group_size
                    )
                    if rank != self.replica_owner_rank
                ]
                coordinator = _FanoutCoordinator(expected_peers=expected_peers)
                # Track immediately so a collective failure below still closes and unlinks it.
                self._fanout = coordinator
                payload = {
                    "ok": True,
                    "path": coordinator.path,
                    "descriptors": [d.to_bytes() for d in descriptors],
                    "items": item_map,
                }
            except Exception as error:  # noqa: BLE001 - every rank must agree below
                logger.warning("EGM prefetch fanout export failed: %s", error)
                if coordinator is not None:
                    self._teardown_prefetch_fanout()
                    coordinator = None
                payload = {"ok": False, "reason": str(error)}

        gathered = [None] * self.tp_size
        local_entry = (self.replica_owner_rank, payload)
        torch.distributed.all_gather_object(gathered, local_entry, group=self.tp_group)
        owner_payloads = {owner: p for owner, p in gathered if p is not None}
        owners_ready = (
            self.replica_owner_rank in owner_payloads
            and bool(owner_payloads)
            and all(p.get("ok") for p in owner_payloads.values())
        )

        ready = False
        if owners_ready and self.tp_rank == self.replica_owner_rank:
            self._fanout = coordinator
            self._fanout_mode = "src"
            ready = True
        elif owners_ready:
            payload = owner_payloads[self.replica_owner_rank]
            try:
                from sglang.srt.mem_cache.storage.supernode.kv_peer_read import (
                    PeerRegionDescriptor,
                )

                imported = []
                try:
                    for data in payload["descriptors"]:
                        imported.append(
                            self.reader.import_region(
                                PeerRegionDescriptor.from_bytes(data), writable=False
                            )
                        )
                except Exception:
                    for region in imported:
                        try:
                            self.reader.unmap(region)
                        except Exception:
                            pass
                    raise
                self._fanout_regions = imported
                self._fanout_items = [tuple(item) for item in payload["items"]]
                self._fanout = _FanoutClient(payload["path"])
                self._fanout_mode = "peer"
                if not self._fanout.ping(timeout=min(self.fanout_timeout_s, 5.0)):
                    raise RuntimeError("EGM fanout coordinator ping failed")
                spaces = [tuple(range(len(self.entries)))]
                if len(self.entries) > 1:
                    spaces.extend((i,) for i in range(len(self.entries)))
                for space in spaces:
                    buffers = self._fanout_read_buffers(space)
                    self.reader.prewarm_read_buffers(buffers)
                if self._prefetch_pool is not None:
                    self._prewarm_prefetch_pool(
                        self._prefetch_pool, connect_fanout=True
                    )
                ready = True
            except Exception as error:  # noqa: BLE001 - consensus below tears down cleanly
                logger.warning("EGM prefetch fanout import failed: %s", error)
                self._teardown_prefetch_fanout()
        elif coordinator is not None:
            self._teardown_prefetch_fanout()

        vote = torch.tensor([int(ready)], dtype=torch.int, device="cpu")
        torch.distributed.all_reduce(
            vote, op=torch.distributed.ReduceOp.MIN, group=self.tp_group
        )
        if vote.item():
            logger.info(
                "EGM prefetch fanout enabled on TP rank %d/%d as %s "
                "(replica_group=%d size=%d owner=%d)",
                self.tp_rank,
                self.tp_size,
                self._fanout_mode,
                self.replica_group_id,
                self.replica_group_size,
                self.replica_owner_rank,
            )
            return
        self._teardown_prefetch_fanout()
        logger.warning(
            "EGM prefetch fanout disabled; ranks fall back to direct EGM reads "
            "(replica_group=%d size=%d owner=%d)",
            self.replica_group_id,
            self.replica_group_size,
            self.replica_owner_rank,
        )

    def _teardown_prefetch_fanout(self):
        fanout = self._fanout
        self._fanout = None
        self._fanout_mode = None
        if isinstance(fanout, (_FanoutCoordinator, _FanoutClient)):
            try:
                fanout.close()
            except Exception:
                logger.warning("EGM fanout endpoint close failed", exc_info=True)
        remaining = []
        for region in self._fanout_regions:
            try:
                self.reader.unmap(region)
            except Exception:
                logger.warning("EGM fanout region unmap failed", exc_info=True)
                remaining.append(region)
        self._fanout_regions = remaining
        if not remaining:
            self._fanout_items = []

    # ---- membership (master only) ----

    def _membership_loop(self):
        self._bind_cuda_device()
        while not self._stopping.wait(self.refresh_s):
            self._sync_members()

    def _sync_members(self):
        """Import new/restarted stores and retire disappeared dynamic stores after grace misses."""
        try:
            members = self.master.rpc("members")
        except _MASTER_ERRORS as error:
            self._audit("members_failed", error=str(error))
            return
        live_ids = set()
        for member in members:
            sid = member["store_id"]
            live_ids.add(sid)
            self._dynamic_missed.pop(sid, None)
            if member.get("evicted"):
                self._store_evicting[sid] = True
            cap = member.get("capacity") or 0
            if cap > 0 and "free" in member:
                self._store_usage[sid] = max(0.0, 1.0 - member["free"] / cap)
            current = self.stores.get(sid)
            if current is not None and current.epoch == member["epoch"]:
                continue
            address = self._addresses.get(sid, member["address"])
            if not address.startswith("tcp://") and member["host"] != self.host:
                continue  # A Unix-only store on another node is out of reach.
            try:
                client = self._connect(address)
            except (
                ConnectionError,
                RuntimeError,
                ValueError,
                PermissionError,
            ) as error:
                self._audit("import_failed", store=sid, error=str(error))
                continue
            if client.epoch != member["epoch"]:
                _close_quietly(
                    client
                )  # Restarted again in between; the next round catches up.
                continue
            self.stores.install(client)
            self.stats["imports"] += 1
            if current is not None:
                self._forget_buffers(self.stores.region_ids())
            self._audit(
                "import",
                store=client.store_id,
                epoch=client.epoch,
                replaced=current is not None,
            )

        retired_any = False
        for sid in self.stores.ids():
            if sid in self._static_store_ids or sid in live_ids:
                continue
            misses = self._dynamic_missed.get(sid, 0) + 1
            if misses < self._member_retire_misses:
                self._dynamic_missed[sid] = misses
                continue
            self._dynamic_missed.pop(sid, None)
            if self.stores.retire(sid):
                self._store_evicting.pop(sid, None)
                self._store_usage.pop(sid, None)
                retired_any = True
                self._audit("retire_store", store=sid)
        if retired_any:
            self._forget_buffers(self.stores.region_ids())

    # ---- lookup / load ----

    def lookup(self, rid, transfers):
        kv = next((t for t in transfers if t.name == PoolName.KV), None)
        if kv is None or not kv.keys:
            return []
        start = time.perf_counter()
        keys = self._keys(kv.keys)
        holders, source = self._locate(rid, keys)
        found = len(holders)
        reads_here = (
            self._reads_prefetch()
            if self.load_mode == "prefetch"
            else self._reads_loads()
        )
        if holders and self.pin_on_lookup and reads_here:
            holders = self._lease_prefix(rid, keys, holders)
        lookup_ms = (time.perf_counter() - start) * 1e3
        for key, holder in zip(keys, holders):
            self._remember(key, holder)
        self.stats["lookup"] += 1
        self._audit(
            "lookup",
            rid=rid,
            pages=len(kv.keys),
            hit_pages=len(holders),
            lost_pages=found - len(holders),
            stores_hit=sorted(set(holders)),
            source=source,
            lookup_ms=round(lookup_ms, 3),
        )
        return list(range(1, len(holders) + 1))

    @property
    def fail_stopped(self) -> bool:
        return self._fail_stopped.is_set()

    def _raise_if_fail_stopped(self):
        if self._fail_stopped.is_set():
            raise _UncertainCopy(
                self._uncertain_error
                or "EGM direct linker fail-stopped after uncertain device copy"
            )

    def _mark_fail_stopped(self, reason):
        if self._uncertain_error is None:
            self._uncertain_error = str(reason)
        self._fail_stopped.set()
        if (
            self.layer_done_counter is not None
            and self.layer_done_counter.uncertain_error is None
        ):
            self.layer_done_counter.uncertain_error = _UncertainCopy(
                self._uncertain_error
            )

    def _is_undrained_error(self, error) -> bool:
        if isinstance(error, _UncertainCopy):
            return True
        if isinstance(self.reader, KvPeerReader):
            if self.reader.fail_stopped:
                return True
        elif not isinstance(error, (ValueError, TypeError)):
            return True
        try:
            notes = error.__notes__
        except AttributeError:
            notes = ()
        return any("did not drain" in str(note) for note in notes)

    def _submit_read(self, read_groups):
        try:
            return self.reader.read(read_groups)
        except BaseException as error:
            if self._is_undrained_error(error):
                self._mark_fail_stopped(str(error))
                raise _UncertainCopy(str(error)) from error
            raise

    def _reads_loads(self):
        """False on a rank that only receives loads through the broadcast."""
        return self.broadcaster is None or self.broadcaster.is_src

    def _release_cached_leases(self, entries):
        for entry in entries:
            client = self.stores.hold(entry.store_id)
            if client is None:
                continue
            try:
                if client.epoch == entry.epoch:
                    self._release_quietly(client, entry.token)
            finally:
                self.stores.unhold(client)

    def _pop_lookup_lease(self, rid):
        with self._lookup_leases_lock:
            return self._lookup_leases.pop(rid, None)

    def release_lookup_lease(self, rid):
        """Release and forget any lookup lease cached for ``rid``."""
        cached = self._pop_lookup_lease(rid)
        if cached:
            self._release_cached_leases(cached)
            return True
        return False

    def _store_lookup_lease(self, rid, entries):
        now = time.monotonic()
        with self._lookup_leases_lock:
            old = self._lookup_leases.pop(rid, None)
            if entries:
                self._lookup_leases[rid] = entries
            if len(self._lookup_leases) > 64:
                stale = [
                    k
                    for k, v in self._lookup_leases.items()
                    if all(item.deadline <= now for item in v)
                ]
                for k in stale:
                    self._lookup_leases.pop(k, None)
        if old:
            self._release_cached_leases(old)

    def _lease_prefix(self, rid, keys, holders):
        """Lease the found pages so they survive until the load pins them; returns the leased prefix."""
        by_store = OrderedDict()
        for i, store_id in enumerate(holders):
            by_store.setdefault(store_id, []).append(i)
        items = list(by_store.items())

        def acquire_one(item):
            store_id, pos = item
            client = self.stores.hold(store_id)
            if client is None:
                return store_id, pos, None
            store_keys = [keys[i] for i in pos]
            epoch = client.epoch
            try:
                lease = client.acquire(store_keys, self.lease_ttl_ms)
            except (ConnectionError, RuntimeError) as error:
                self._audit(
                    "lookup_lease_failed", rid=rid, store=store_id, error=str(error)
                )
                lease = None
            finally:
                self.stores.unhold(client)
            return (
                store_id,
                pos,
                (epoch, store_keys, lease) if lease is not None else None,
            )

        if self.parallel_acquire and len(items) > 1 and self._fanout_pool is not None:
            results = list(self._fanout_pool.map(acquire_one, items))
        else:
            results = [acquire_one(item) for item in items]

        end = len(holders)
        acquired = []
        for store_id, pos, got in results:
            if got is None:
                # A page was evicted since the locate: a miss from there on.
                end = min(end, pos[0])
            else:
                epoch, store_keys, (token, offsets, deadline) = got
                acquired.append(
                    (
                        pos,
                        _CachedLease(
                            store_id=store_id,
                            epoch=epoch,
                            keys=store_keys,
                            token=token,
                            offsets=list(offsets),
                            deadline=deadline,
                        ),
                    )
                )

        kept = []
        discarded = []
        for pos, entry in acquired:
            if end > 0 and pos[0] < end:
                kept.append(entry)
            else:
                discarded.append(entry)
        if discarded:
            self._release_cached_leases(discarded)
        self._store_lookup_lease(rid, kept if kept else None)
        return holders[:end]

    def _reads_prefetch(self) -> bool:
        """False on a fanout peer rank, which copies its owner rank's HBM instead of EGM."""
        return self._fanout is None or self.tp_rank == self.replica_owner_rank

    def _lease_coverage(self, rid, keys, holders):
        """Lease every coverage hit, preserving non-contiguous hit positions."""
        holders = list(holders)
        by_store = OrderedDict()
        for i, store_id in enumerate(holders):
            if store_id is not None:
                by_store.setdefault(store_id, []).append(i)
        items = list(by_store.items())

        def acquire_one(item):
            store_id, pos = item
            client = self.stores.hold(store_id)
            if client is None:
                return store_id, pos, None
            store_keys = [keys[i] for i in pos]
            epoch = client.epoch
            try:
                lease = client.acquire(store_keys, self.lease_ttl_ms)
                if lease is None:
                    self._audit(
                        "lookup_lease_failed",
                        rid=rid,
                        store=store_id,
                        error="acquire returned no lease",
                    )
            except (ConnectionError, RuntimeError) as error:
                self._audit(
                    "lookup_lease_failed", rid=rid, store=store_id, error=str(error)
                )
                lease = None
            finally:
                self.stores.unhold(client)
            return (
                store_id,
                pos,
                (epoch, store_keys, lease) if lease is not None else None,
            )

        if self.parallel_acquire and len(items) > 1 and self._fanout_pool is not None:
            results = list(self._fanout_pool.map(acquire_one, items))
        else:
            results = [acquire_one(item) for item in items]

        acquired = []
        for store_id, pos, got in results:
            if got is None:
                for i in pos:
                    holders[i] = None
                continue
            epoch, store_keys, (token, offsets, deadline) = got
            acquired.append(
                _CachedLease(
                    store_id=store_id,
                    epoch=epoch,
                    keys=store_keys,
                    token=token,
                    offsets=list(offsets),
                    deadline=deadline,
                )
            )

        if acquired:
            self._store_lookup_lease(rid or f"cov:{id(holders)}", acquired)
        elif rid:
            self._store_lookup_lease(rid, None)
        return holders

    def _locate(self, rid, keys):
        """Store id per page of the longest held prefix, and where the answer came from."""
        if self.master is not None:
            try:
                got = self.master.rpc(
                    "lookup", keys=keys, host=self.host, numa=self.numa
                )
            except _MASTER_ERRORS as error:
                self._audit("master_failed", rid=rid, call="lookup", error=str(error))
            else:
                known = set(self.stores.ids())
                holders = []
                for page in got["pages"]:
                    if got["stores"][page] not in known:
                        break  # Not imported yet: a miss until the next membership round.
                    holders.append(got["stores"][page])
                return holders, "master"
        return self._locate_fanout(rid, keys), "fanout"

    def _store_order(self):
        return self.write_ids + [
            s for s in self.stores.ids() if s not in self.write_ids
        ]

    def _exists_on(self, rid, store_ids, keys):
        """One exists RPC per store, in parallel; None for a store that is down (a miss)."""

        def ask(store_id):
            client = self.stores.hold(store_id)
            if client is None:
                return None
            try:
                return client.exists_many(keys)
            except (ConnectionError, RuntimeError) as error:
                self._audit("lookup_failed", rid=rid, store=store_id, error=str(error))
                return None
            finally:
                self.stores.unhold(client)

        if len(store_ids) == 1:
            return [ask(store_ids[0])]
        return list(self._fanout_pool.map(ask, store_ids))

    def _locate_fanout(self, rid, keys):
        order = self._store_order()
        per_store = self._exists_on(rid, order, keys)
        holders = []
        for i in range(len(keys)):
            # Prefer the store this Engine writes to (local NUMA), then the rest.
            holder = next(
                (
                    s
                    for s, flags in zip(order, per_store)
                    if flags is not None and flags[i]
                ),
                None,
            )
            if holder is None:
                break
            holders.append(holder)
        return holders

    def _holders(self, keys):
        """Id of a store holding each page (write stores preferred), or None."""
        if self.master is not None:
            try:
                got = self.master.rpc(
                    "lookup", keys=keys, host=self.host, numa=self.numa, prefix=False
                )
            except _MASTER_ERRORS as error:
                self._audit("master_failed", call="dedup", error=str(error))
            else:
                stores = got["stores"]
                return [stores[p] if p >= 0 else None for p in got["pages"]]
        holders = [None] * len(keys)
        order = self._store_order()
        for store_id, flags in zip(order, self._exists_on(None, order, keys)):
            for i, held in enumerate(flags or ()):
                if held and holders[i] is None:
                    holders[i] = store_id
        return holders

    def _remember(self, key, holder):
        with self._routes_lock:
            self._routes[key] = holder
            self._routes.move_to_end(key)
            while len(self._routes) > _ROUTE_CACHE_KEYS:
                self._routes.popitem(last=False)

    def _route_for(self, key, default=None):
        with self._routes_lock:
            return self._routes.get(key, default)

    def lookup_coverage(
        self, transfers: list[PoolTransfer], hashes: list[str], rid: str = ""
    ) -> LookupCoverage:
        """Per-page availability scan (misses never stop the scan); pins hits when enabled."""
        if not hashes or PoolName.KV not in {t.name for t in transfers}:
            return LookupCoverage([], [])
        keys = self._keys(hashes)
        holders = None
        if self.master is not None:
            try:
                got = self.master.rpc(
                    "lookup", keys=keys, host=self.host, numa=self.numa, prefix=False
                )
            except _MASTER_ERRORS as error:
                self._audit("master_failed", call="lookup_coverage", error=str(error))
            else:
                stores = got["stores"]
                known = set(self.stores.ids())
                holders = [
                    stores[p] if p >= 0 and stores[p] in known else None
                    for p in got["pages"]
                ]
        if holders is None:
            order = self._store_order()
            holders = [None] * len(keys)
            for store_id, flags in zip(order, self._exists_on(rid, order, keys)):
                for i, held in enumerate(flags or ()):
                    if held and holders[i] is None:
                        holders[i] = store_id
        if (
            self.pin_on_lookup_coverage
            and self._reads_prefetch()
            and any(h is not None for h in holders)
        ):
            holders = self._lease_coverage(rid, keys, holders)
        for key, holder in zip(keys, holders):
            if holder is not None:
                self._remember(key, holder)
        available_pages = [i + 1 for i, h in enumerate(holders) if h is not None]
        # Every entry of a page object is stored and read together, so a KV hit
        # is valid through the end of its page.
        valid_end_pages = list(available_pages)
        self.stats["lookup"] += 1
        self._audit(
            "lookup_coverage",
            rid=rid,
            pages=len(keys),
            hits=len(available_pages),
        )
        return LookupCoverage(
            available_pages=available_pages, valid_end_pages=valid_end_pages
        )

    def prefetch(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Whole-prefix load in prefetch mode, using intra-node fanout when enabled."""
        return self._submit_prefetch(transfers, allow_fanout=True)

    def prefetch_direct(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Whole-prefix load that always reads EGM directly and never joins fanout."""
        return self._submit_prefetch(transfers, allow_fanout=False)

    @staticmethod
    def _fanout_plan_digest(by_name) -> bytes:
        h = hashlib.sha256()
        for name in sorted(by_name, key=lambda n: str(n)):
            h.update(str(name).encode())
            h.update(b"\x00")
            for key in by_name[name].keys:
                h.update(str(key).encode())
                h.update(b"\x00")
        return h.digest()

    def _abort_fanout_seq(self, seq):
        if seq is None or self._fanout is None:
            return
        if self.tp_rank == self.replica_owner_rank:
            try:
                self._fanout.publish(seq, False, None, digest=b"")
                self._fanout.wait_acks(seq, 0, timeout=0.0)
            except Exception:
                logger.warning(
                    "EGM fanout abort publish failed for seq=%d", seq, exc_info=True
                )
        else:
            try:
                self._fanout.abort(seq, self.tp_rank)
            except Exception:
                logger.warning(
                    "EGM fanout peer abort failed for seq=%d", seq, exc_info=True
                )

    def _submit_prefetch(self, transfers, allow_fanout=True):
        self._raise_if_fail_stopped()
        if (
            self.load_mode != "prefetch"
            or self._stopping.is_set()
            or (
                self._prefetch_pool is None
                and (self.load_thread is None or not self.load_thread.is_alive())
            )
        ):
            return None
        seq = None
        if allow_fanout and self._fanout is not None:
            with self._fanout_seq_lock:
                seq = self._fanout_seq
                self._fanout_seq += 1
        try:
            expanded = self.pool_group.resolve_transfers(
                transfers, allow_partial=True, allow_missing_kv=True
            )
            by_name = self._by_entry(expanded)
            if by_name is None:
                self._abort_fanout_seq(seq)
                return None
            self.freeze_gc_once()
            ready = self.record_transfer_ready()
            future: Future[bool] = Future()
            future.set_running_or_notify_cancel()
            queued = time.perf_counter()
            if self._prefetch_pool is not None:
                self._prefetch_pool.submit(
                    self._run_prefetch_task, future, by_name, ready, queued, seq
                )
            else:
                self.load_queue.put(("prefetch", future, by_name, ready, queued, seq))
        except BaseException:
            self._abort_fanout_seq(seq)
            raise
        self.stats["load"] += 1
        return future

    def _run_prefetch_task(self, future, by_name, ready, queued, seq=None):
        uncertain_error = None
        try:
            if seq is not None and self._fanout is not None:
                if self.tp_rank == self.replica_owner_rank:
                    uncertain = bool(
                        self._prefetch_fanout_src(future, by_name, ready, queued, seq)
                    )
                else:
                    uncertain = bool(
                        self._prefetch_fanout_peer(future, by_name, ready, queued, seq)
                    )
            else:
                uncertain = bool(self._prefetch_one(future, by_name, ready, queued))
            if uncertain:
                uncertain_error = _UncertainCopy(
                    self._uncertain_error
                    or "EGM prefetch ended in uncertain device state"
                )
        except _UncertainCopy as error:
            uncertain_error = error
            self._mark_fail_stopped(str(error))
            logger.exception("EGM prefetch ended in uncertain device state")
        except BaseException:
            logger.exception("EGM prefetch task failed")
        finally:
            if not future.done():
                if uncertain_error is not None:
                    future.set_exception(uncertain_error)
                else:
                    future.set_result(False)

    def _prefetch_one(self, future, by_name, ready, queued):
        """Load one prefetch batch: acquire at load time, read all layers in one chunk."""
        t0 = time.perf_counter()
        # Acquire before the stream wait: leases pinned first cannot be
        # evicted while the GPU catches up, shrinking the lose-the-page window.
        try:
            keys = self._keys(by_name[PoolName.KV].keys)
            groups = (
                self._try_reuse_prefetch_leases(keys)
                if self.reuse_lookup_lease
                else None
            )
            if groups is None:
                groups = self._acquire_all(keys)
                self._release_prefetch_lookup_leases(keys)
        except BaseException as error:
            logger.warning("EGM prefetch acquire/plan failed: %s", error)
            now = time.perf_counter()
            self._audit(
                "prefetch",
                rid="",
                ok=False,
                error=str(error),
                acquire_ms=_ms(t0, now),
                ready_ms=0.0,
                copy_ms=0.0,
                queue_ms=_ms(queued, t0),
                total_ms=_ms(queued, now),
            )
            future.set_result(False)
            return False
        t_acquire = time.perf_counter()
        batch = None
        landed = False
        uncertain = False
        error_msg = None
        t_ready = t_copy = None
        try:
            ready.synchronize()
            t_ready = time.perf_counter()
            rows = self._entry_rows(by_name)
            deadline = min(g[4] for g in groups)
            read_groups, _ = self._read_plan(
                groups, self.layout.local_pages(rows), chunks=self._one_chunk
            )
            batch = self._submit_read(read_groups)
            pending_batch, batch = batch, None
            status = self._finish_batch(pending_batch)
            t_copy = time.perf_counter()
            if status is not None and status.state == ReadState.FAILED_UNCERTAIN:
                uncertain = True
                self._mark_fail_stopped(status.error or status.state.value)
                error_msg = f"{status.state.value} {status.error}"
            else:
                landed = (
                    status.state == ReadState.SUCCESS and time.monotonic() <= deadline
                )
            if not landed:
                logger.warning(
                    "EGM prefetch read failed: %s %s",
                    status.state.value,
                    status.error,
                )
        except _UncertainCopy as error:
            logger.exception("EGM prefetch ended in uncertain device state")
            uncertain = True
            self._mark_fail_stopped(str(error))
            error_msg = str(error)
            landed = False
        except BaseException as error:
            logger.exception("EGM prefetch failed")
            error_msg = str(error)
            landed = False
        finally:
            if batch is not None:
                try:
                    finish_status = self._finish_batch(batch)
                except _UncertainCopy as error:
                    uncertain = True
                    error_msg = error_msg or str(error)
                else:
                    if (
                        finish_status is not None
                        and finish_status.state == ReadState.FAILED_UNCERTAIN
                    ):
                        uncertain = True
                        error_msg = error_msg or (
                            finish_status.error or finish_status.state.value
                        )
                        self._mark_fail_stopped(error_msg)
            if not uncertain:
                for client, _, token, _, _ in groups:
                    self._release_quietly(client, token)
                    self.stores.unhold(client)
        now = time.perf_counter()
        self._audit(
            "prefetch",
            pages=len(keys),
            stores=[dict(store=g[0].store_id, pages=len(g[1])) for g in groups],
            ok=bool(landed),
            acquire_ms=_ms(t0, t_acquire),
            ready_ms=_ms(t_acquire, t_ready or t_acquire),
            copy_ms=_ms(t_ready or t_acquire, t_copy or now),
            queue_ms=_ms(queued, t0),
            total_ms=_ms(queued, now),
            **({"error": error_msg} if error_msg is not None else {}),
        )
        if uncertain:
            future.set_exception(
                _UncertainCopy(
                    error_msg
                    or self._uncertain_error
                    or "EGM prefetch ended in uncertain device state"
                )
            )
        else:
            future.set_result(bool(landed))
        return uncertain

    def _fanout_read_buffers(self, space):
        """Buffers copying owner-rank HBM pages of ``space`` into this rank's HBM."""
        key = ("fanout", tuple(space))
        with self._buffers_lock:
            got = self._buffers.get(key)
        if got is None:
            items = self.layout.items
            buffers = []
            for layer in range(self.num_layers):
                for item_index in self.layout.layer_items[layer]:
                    entry_index, base, size, pages, _ = items[item_index]
                    if entry_index not in space:
                        continue
                    region_index, alloc_offset = self._fanout_items[item_index]
                    buffers.append(
                        PeerBuffer(
                            src_region=self._fanout_regions[region_index],
                            src_offset=alloc_offset,
                            dst_base=base,
                            page_bytes=size,
                            dst_num_pages=pages,
                            src_stride=size,
                        )
                    )
            got = tuple(buffers)
            with self._buffers_lock:
                self._buffers[key] = got
        return got

    def _prefetch_fanout_src(self, future, by_name, ready, queued, seq):
        t0 = time.perf_counter()
        keys = []
        groups = []
        batch = None
        landed = False
        uncertain = False
        local_pages = None
        error_msg = None
        digest = b""
        t_acquire = t_ready = t_copy = t0
        try:
            digest = self._fanout_plan_digest(by_name)
            keys = self._keys(by_name[PoolName.KV].keys)
            reused = (
                self._try_reuse_prefetch_leases(keys)
                if self.reuse_lookup_lease
                else None
            )
            if reused is not None:
                groups = reused
            else:
                groups = self._acquire_all(keys)
                self._release_prefetch_lookup_leases(keys)
            t_acquire = time.perf_counter()
            ready.synchronize()
            t_ready = time.perf_counter()
            rows = self._entry_rows(by_name)
            deadline = min(g[4] for g in groups)
            local_pages = self.layout.local_pages(rows)
            read_groups, _ = self._read_plan(
                groups, local_pages, chunks=self._one_chunk
            )
            batch = self._submit_read(read_groups)
            pending_batch, batch = batch, None
            status = self._finish_batch(pending_batch)
            t_copy = time.perf_counter()
            if status is not None and status.state == ReadState.FAILED_UNCERTAIN:
                uncertain = True
                self._mark_fail_stopped(status.error or status.state.value)
                error_msg = f"{status.state.value} {status.error}"
            else:
                landed = (
                    status.state == ReadState.SUCCESS and time.monotonic() <= deadline
                )
        except _UncertainCopy as error:
            logger.exception(
                "EGM fanout source prefetch ended in uncertain device state"
            )
            uncertain = True
            self._mark_fail_stopped(str(error))
            error_msg = str(error)
            landed = False
        except BaseException as error:
            logger.exception("EGM fanout source prefetch failed")
            error_msg = str(error)
            landed = False
        finally:
            if batch is not None:
                try:
                    finish_status = self._finish_batch(batch)
                except _UncertainCopy as error:
                    uncertain = True
                    error_msg = error_msg or str(error)
                else:
                    if (
                        finish_status is not None
                        and finish_status.state == ReadState.FAILED_UNCERTAIN
                    ):
                        uncertain = True
                        error_msg = error_msg or (
                            finish_status.error or finish_status.state.value
                        )
                        self._mark_fail_stopped(error_msg)
            if not uncertain:
                for client, _, token, _, _ in groups:
                    self._release_quietly(client, token)
                    self.stores.unhold(client)

        published = False
        try:
            self._fanout.publish(
                seq,
                bool(landed and not uncertain),
                local_pages.tolist() if (landed and not uncertain) else None,
                digest=digest,
            )
            published = True
        except Exception as error:  # noqa: BLE001 - peers still finish by timeout
            logger.exception("EGM fanout publish failed")
            error_msg = str(error)
            landed = False

        acked = False
        if landed and published and not uncertain:
            acked = self._fanout.wait_acks(
                seq, self.replica_group_size - 1, timeout=self.fanout_timeout_s
            )
        else:
            self._fanout.wait_acks(seq, 0, timeout=0.0)
        fanout_wait_end = time.perf_counter()
        self._audit(
            "prefetch",
            fanout="src",
            seq=seq,
            pages=len(keys),
            stores=[dict(store=g[0].store_id, pages=len(g[1])) for g in groups],
            ok=bool(landed),
            acked=bool(acked),
            acquire_ms=_ms(t0, t_acquire),
            ready_ms=_ms(t_acquire, t_ready),
            copy_ms=_ms(t_ready, t_copy),
            fanout_wait_ms=_ms(t_copy, fanout_wait_end),
            queue_ms=_ms(queued, t0),
            total_ms=_ms(queued, time.perf_counter()),
            **({"error": error_msg} if error_msg is not None else {}),
        )
        if uncertain:
            future.set_exception(
                _UncertainCopy(
                    error_msg
                    or self._uncertain_error
                    or "EGM fanout source prefetch ended in uncertain device state"
                )
            )
        else:
            future.set_result(bool(landed))
        return uncertain

    def _prefetch_fanout_peer(self, future, by_name, ready, queued, seq):
        t0 = time.perf_counter()
        wait_start = time.perf_counter()
        digest = self._fanout_plan_digest(by_name)
        result = self._fanout.fetch(seq, timeout=self.fanout_timeout_s)
        t_fetch = time.perf_counter()
        if not result or not result.get("ok"):
            self._audit(
                "prefetch",
                fanout="peer",
                seq=seq,
                ok=False,
                wait_src_ms=_ms(wait_start, t_fetch),
                queue_ms=_ms(queued, t0),
                total_ms=_ms(queued, time.perf_counter()),
                error="fanout source unavailable",
            )
            future.set_result(False)
            return False

        remote_digest = result.get("digest")
        if remote_digest != digest:
            logger.warning(
                "EGM fanout plan digest mismatch for seq=%d; rejecting copy", seq
            )
            self._abort_fanout_seq(seq)
            self._audit(
                "prefetch",
                fanout="peer",
                seq=seq,
                ok=False,
                wait_src_ms=_ms(wait_start, t_fetch),
                queue_ms=_ms(queued, t0),
                total_ms=_ms(queued, time.perf_counter()),
                error="fanout plan digest mismatch",
            )
            future.set_result(False)
            return False

        landed = False
        uncertain = False
        error_msg = None
        batch = None
        t_ready = t_copy = None
        try:
            ready.synchronize()
            t_ready = time.perf_counter()
            rows = self._entry_rows(by_name)
            dst_local = self.layout.local_pages(rows)
            src_local = [np.asarray(row, dtype=np.int64) for row in result["src_pages"]]
            read_groups = []
            for space in self.layout.spaces(dst_local):
                src_pages = src_local[space[0]]
                dst_pages = dst_local[space[0]]
                if len(src_pages) != len(dst_pages):
                    raise ValueError(
                        "EGM fanout source/destination page count mismatch"
                    )
                read_groups.append(
                    ReadGroup(
                        buffers=self._fanout_read_buffers(space),
                        src_pages=src_pages,
                        dst_pages=dst_pages,
                    )
                )
            batch = self._submit_read(read_groups)
            pending_batch, batch = batch, None
            status = self._finish_batch(pending_batch)
            t_copy = time.perf_counter()
            if status is not None and status.state == ReadState.FAILED_UNCERTAIN:
                uncertain = True
                self._mark_fail_stopped(status.error or status.state.value)
                error_msg = f"{status.state.value} {status.error}"
            else:
                landed = status.state == ReadState.SUCCESS
            if not landed:
                logger.warning(
                    "EGM fanout peer copy failed: %s %s",
                    status.state.value,
                    status.error,
                )
        except _UncertainCopy as error:
            logger.exception("EGM fanout peer prefetch ended in uncertain device state")
            uncertain = True
            self._mark_fail_stopped(str(error))
            error_msg = str(error)
            landed = False
        except BaseException as error:
            logger.exception("EGM fanout peer prefetch failed")
            error_msg = str(error)
            landed = False
        finally:
            if batch is not None:
                try:
                    finish_status = self._finish_batch(batch)
                except _UncertainCopy as error:
                    uncertain = True
                    error_msg = error_msg or str(error)
                else:
                    if (
                        finish_status is not None
                        and finish_status.state == ReadState.FAILED_UNCERTAIN
                    ):
                        uncertain = True
                        error_msg = error_msg or (
                            finish_status.error or finish_status.state.value
                        )
                        self._mark_fail_stopped(error_msg)
            if not uncertain:
                try:
                    self._fanout.ack(seq, self.tp_rank)
                except Exception:
                    logger.warning("EGM fanout peer ACK failed", exc_info=True)
        now = time.perf_counter()
        self._audit(
            "prefetch",
            fanout="peer",
            seq=seq,
            pages=len(src_local[0]) if "src_local" in locals() else 0,
            ok=bool(landed),
            wait_src_ms=_ms(wait_start, t_fetch),
            ready_ms=_ms(t_fetch, t_ready or t_fetch),
            copy_ms=_ms(t_ready or t_fetch, t_copy or now),
            queue_ms=_ms(queued, t0),
            total_ms=_ms(queued, now),
            **({"error": error_msg} if error_msg is not None else {}),
        )
        if uncertain:
            future.set_exception(
                _UncertainCopy(
                    error_msg
                    or self._uncertain_error
                    or "EGM fanout peer prefetch ended in uncertain device state"
                )
            )
        else:
            future.set_result(bool(landed))
        return uncertain

    def load(self, rid, transfers):
        self._raise_if_fail_stopped()
        expanded = self.pool_group.resolve_transfers(
            transfers, allow_partial=True, allow_missing_kv=True
        )
        by_name = self._by_entry(expanded)
        if by_name is None:
            return False
        if rid in self.pending_loads:
            raise RuntimeError(f"EGM load for rid={rid} is already queued")
        self.pending_loads[rid] = by_name
        return True

    def _by_entry(self, expanded):
        """{pool name: transfer} when every entry of the page object is present, else None."""
        by_name = {t.name: t for t in expanded if t.keys}
        if set(by_name) != set(self.pools):
            # A partial set cannot fill a page object; the caller recomputes (load) or skips (offload).
            if PoolName.KV in by_name:
                logger.warning(
                    "EGM linker skips a transfer without every pool: %s",
                    sorted(str(n) for n in by_name),
                )
            return None
        if len(by_name) > 1:
            kv = by_name[PoolName.KV]
            expected_pages = len(kv.keys)
            expected_idx_len = None if kv.host_indices is None else len(kv.host_indices)
            for name, transfer in by_name.items():
                if len(transfer.keys) != expected_pages:
                    logger.warning(
                        "EGM linker skips transfer with mismatched page counts: %s has %d vs %d",
                        name,
                        len(transfer.keys),
                        expected_pages,
                    )
                    return None
                if (
                    expected_idx_len is not None
                    and transfer.host_indices is not None
                    and len(transfer.host_indices) != expected_idx_len
                ):
                    logger.warning(
                        "EGM linker skips transfer with mismatched index counts: %s has %d vs %d",
                        name,
                        len(transfer.host_indices),
                        expected_idx_len,
                    )
                    return None
        return by_name

    def _entry_rows(self, by_name):
        """uint64 [entries, pages]; runs on a linker thread (moves the indices to the host)."""
        return np.stack(
            [
                np.asarray(
                    entry.prepare_locations(by_name[entry.name].host_indices),
                    dtype=np.uint64,
                )
                for entry in self.entries
            ]
        )

    def cancel_queued_load(self, rid):
        self.release_lookup_lease(rid)
        return self.pending_loads.pop(rid, None) is not None

    def freeze_gc_once(self):
        if self.freeze_gc and not self.gc_frozen:
            freeze_gc("EGM direct linker")
            self.gc_frozen = True

    def start_layer_wise_loading(self):
        self._raise_if_fail_stopped()
        self.freeze_gc_once()
        broadcaster = self._agreed_broadcaster()
        if not self.pending_loads:
            return -1
        pending, self.pending_loads = self.pending_loads, {}
        index = self.layer_done_counter.update_producer()
        ready = self.record_transfer_ready()
        if broadcaster is not None:
            prepared = broadcaster.prepare_broadcast(
                {
                    name: torch.cat([t[name].host_indices for t in pending.values()])
                    for name in self.pools
                },
                torch.cuda.current_stream(),
            )
            self.broadcast_loads[index] = (0, prepared, ready)
            if not broadcaster.is_src:
                # The data arrives through the source's per-layer broadcast on the forward stream.
                for layer in range(self.num_layers):
                    self.layer_done_counter.complete(index, layer)
        if broadcaster is None or broadcaster.is_src:
            self.load_queue.put((index, pending, ready, time.perf_counter()))
        self.stats["load"] += len(pending)
        return index

    def _agreed_broadcaster(self):
        """The broadcaster when every rank queued the same logical loads, else None (all ranks read)."""
        if self.broadcaster is None:
            return None
        # Collective on every rank, empty batches included, before deciding.
        plan = [
            (rid, [(str(name), list(t.keys)) for name, t in by_name.items()])
            for rid, by_name in self.pending_loads.items()
        ]
        digest = hashlib.sha256(repr(plan).encode()).digest()
        digests = [None] * self.tp_size
        torch.distributed.all_gather_object(digests, digest, group=self.tp_group)
        if any(other != digest for other in digests):
            logger.warning("EGM load plans differ across ranks; every rank reads.")
            return None
        return self.broadcaster

    def _broadcast_loaded_layers(self, index, threshold):
        batch = self.broadcast_loads.get(index)
        if batch is None:
            return
        first, prepared, ready = batch
        if first == 0:
            ready.wait(torch.cuda.current_stream())
        # The forward may wait on a layer more than once, or skip layers; broadcast each once, in order.
        for layer in range(first, threshold + 1):
            self.broadcaster.broadcast_loaded_layer(layer, prepared)
        if threshold == self.num_layers - 1:
            del self.broadcast_loads[index]
        else:
            self.broadcast_loads[index] = (max(first, threshold + 1), prepared, ready)

    def finish_layer_wise_loading(self, counter_index):
        landed = self.layer_done_counter.finish(counter_index)
        exposed = self.layer_done_counter.exposed.pop(counter_index, 0.0)
        self._audit(
            "load_finish",
            index=counter_index,
            landed=landed,
            exposed_wait_ms=round(exposed * 1e3, 3),
        )
        if self._uncertain_error is not None:
            raise _UncertainCopy(self._uncertain_error)
        return landed

    def _load_loop(self):
        self._bind_cuda_device()
        if self._prefetch_pool is None and isinstance(self._fanout, _FanoutClient):
            try:
                self._fanout.ping(timeout=min(self.fanout_timeout_s, 5.0))
            except Exception:
                logger.warning(
                    "EGM fanout load-thread pre-connect failed", exc_info=True
                )
        while True:
            task = self.load_queue.get()
            try:
                if task is None:
                    return
                if task[0] == "prefetch":
                    seq = None if len(task) == 5 else task[5]
                    self._run_prefetch_task(task[1], task[2], task[3], task[4], seq)
                    continue
                index, pending, ready, queued = task
                try:
                    self._load_batch(index, pending, ready, queued)
                except BaseException as error:
                    self.layer_done_counter.fail(index, error)
                    logger.exception("EGM layer-wise load batch failed")
            finally:
                self.load_queue.task_done()

    def _take_fault(self, name):
        if not self.fault_dir:
            return None
        trigger = os.path.join(self.fault_dir, name)
        try:
            with open(trigger) as f:
                spec = json.load(f)
            os.unlink(trigger)
        except FileNotFoundError:
            return None
        with open(os.path.join(self.fault_dir, "injected.jsonl"), "a") as f:
            f.write(
                json.dumps(dict(time=time.time(), pid=os.getpid(), fault=name, **spec))
                + "\n"
            )
        return spec

    def _load_batch(self, index, pending, ready, queued):
        t0 = time.perf_counter()
        if self.overlap_load_prep:
            ready.synchronize_indices()
        else:
            ready.synchronize()
        t_indices = time.perf_counter()
        transfers = list(pending.values())
        keys = [k for t in transfers for k in self._keys(t[PoolName.KV].keys)]
        rows = np.concatenate([self._entry_rows(t) for t in transfers], axis=1)
        fault = self._take_fault("fail-next-load")
        mode = None if fault is None else fault.get("mode", "copy")
        if mode == "evict":
            self.stores.get(self._route_for(keys[0], self.write_id)).drop(keys)
        t1 = time.perf_counter()
        pinned_at = time.monotonic()
        # [(client, page positions, token, offsets, deadline)], each client held until released.
        groups = (
            self._try_reuse_lookup_leases(pending)
            if self.reuse_lookup_lease and mode != "evict"
            else None
        )
        reused_lease = groups is not None
        if groups is None:
            groups = self._acquire_all(keys)
            for rid in pending:
                self.release_lookup_lease(rid)
        t2 = time.perf_counter()
        renewals = 0
        batch = None
        uncertain = False
        try:
            read_groups, layer_end = self._read_plan(
                groups, self.layout.local_pages(rows)
            )
            t3 = time.perf_counter()
            fail_layer = int(fault["layer"]) if mode == "copy" else None
            if self.overlap_load_prep:
                ready.synchronize()  # The copy writes slots the forward may still use.
            t_forward = time.perf_counter()
            batch = self._submit_read(read_groups)
            t4 = time.perf_counter()
            if mode == "stall":
                time.sleep(
                    float(fault.get("ms", 0)) / 1e3
                )  # A stuck reader: its lease must expire.
            deadline = min(g[4] for g in groups)
            # Renew once a quarter of the lease is left, so a renewal lands before it lapses.
            margin = (deadline - pinned_at) / 4
            first = None
            for layer in range(self.num_layers):
                status = self.reader.wait_group(batch, layer_end[layer])
                if status.state == ReadState.FAILED_UNCERTAIN:
                    uncertain = True
                    self._mark_fail_stopped(status.error or status.state.value)
                    raise _UncertainCopy(
                        f"EGM read ended in {status.state.value} before layer {layer}: {status.error}"
                    )
                if (
                    status.state == ReadState.FAILED_DRAINED
                    or status.groups_done <= layer_end[layer]
                ):
                    raise RuntimeError(
                        f"EGM read failed before layer {layer} landed: "
                        f"{status.state.value} {status.error}"
                    )
                if fail_layer is not None and layer >= fail_layer:
                    raise RuntimeError(f"injected EGM load failure at layer {layer}")
                now = time.monotonic()
                if now > deadline:
                    # The store may already have unpinned and reused these slots.
                    raise RuntimeError(f"EGM lease expired before layer {layer} landed")
                if now > deadline - margin and renewals < self.lease_renewals:
                    groups = self._renew_groups(groups)
                    deadline = min(g[4] for g in groups)
                    renewals += 1
                self.layer_done_counter.complete(index, layer)
                first = first or time.perf_counter()
            pending_batch, batch = batch, None
            finish_status = self._finish_batch(pending_batch)
            if (
                finish_status is not None
                and finish_status.state == ReadState.FAILED_UNCERTAIN
            ):
                uncertain = True
                self._mark_fail_stopped(
                    finish_status.error or finish_status.state.value
                )
                raise _UncertainCopy(
                    f"EGM read ended in {finish_status.state.value}: {finish_status.error}"
                )
            if finish_status is not None and finish_status.state != ReadState.SUCCESS:
                raise RuntimeError(
                    f"EGM read failed on drain: {finish_status.state.value} {finish_status.error}"
                )
            t5 = time.perf_counter()
        except _UncertainCopy:
            uncertain = True
            raise
        finally:
            if batch is not None:
                try:
                    finish_status = self._finish_batch(
                        batch
                    )  # Drains every group, including those after a failure.
                except _UncertainCopy:
                    uncertain = True
                else:
                    if (
                        finish_status is not None
                        and finish_status.state == ReadState.FAILED_UNCERTAIN
                    ):
                        uncertain = True
                        self._mark_fail_stopped(
                            finish_status.error or finish_status.state.value
                        )
            if not uncertain:
                for client, _, token, _, _ in groups:
                    self._release_quietly(client, token)
                    self.stores.unhold(client)
        if uncertain:
            raise _UncertainCopy(
                self._uncertain_error or "EGM copy ended in FAILED_UNCERTAIN"
            )
        t6 = time.perf_counter()
        # Segments: lease_ms / read_ms (build + submit + every layer landed) / finalize_ms;
        # lookup_ms is in the lookup event, exposed_wait_ms in load_finish (joined by index).
        self._audit(
            "load",
            index=index,
            reqs=len(transfers),
            pages=len(keys),
            stores=[dict(store=g[0].store_id, pages=len(g[1])) for g in groups],
            queue_ms=_ms(queued, t0),
            # ready_ms: waiting for the page indices and the forward (both before t1, or
            # indices first and the forward after the read plan with overlap_load_prep).
            ready_ms=_ms(t0, t_indices) + _ms(t3, t_forward),
            indices_ms=_ms(t0, t_indices),
            forward_ms=_ms(t3, t_forward),
            lease_ms=_ms(t1, t2),
            reused_lease=reused_lease,
            read_ms=_ms(t2, t5),
            build_ms=_ms(t2, t3),
            submit_ms=_ms(t_forward, t4),
            renewals=renewals,
            first_layer_ms=_ms(t4, first),
            copy_ms=_ms(t4, t5),
            finalize_ms=_ms(t5, t6),
            total_ms=_ms(queued, t5),
        )

    def _read_plan(self, groups, local, chunks=None):
        """ReadGroups in layer-major order, and the index of the last group carrying each layer."""
        slot = self.layout.slot_bytes
        spaces = self.layout.spaces(local)
        parts = []  # (region, residue, store page ids, local page ids per space)
        for client, pos, _, offsets, _ in groups:
            offsets, pos = np.asarray(offsets, dtype=np.int64), np.asarray(pos)
            residues = offsets % slot
            for residue in np.unique(residues).tolist():
                mask = residues == residue
                dst = [local[space[0]][pos[mask]] for space in spaces]
                parts.append((client.region, residue, offsets[mask] // slot, dst))
        read_groups, layer_end = [], [0] * self.num_layers
        if chunks is None:
            chunks = self._layer_chunks
            if (
                self._auto_groups
                and local.shape[1] * self.layout.object_bytes
                <= self._single_group_bytes
            ):
                chunks = self._one_chunk
        for layers in chunks:
            for region, residue, src, dst in parts:
                for space, dst_pages in zip(spaces, dst):
                    buffers = self._read_buffers(region, residue, layers, space)
                    if buffers:
                        read_groups.append(
                            ReadGroup(
                                buffers=buffers, src_pages=src, dst_pages=dst_pages
                            )
                        )
            for layer in layers:
                layer_end[layer] = len(read_groups) - 1
        return read_groups, layer_end

    def _read_buffers(self, region, residue, layers, space):
        """One tuple per (region, layers, space), reused so kv_peer_read's per-buffer checks are cached."""
        key = ("r", region.region_id, residue, layers, space)
        with self._buffers_lock:
            got = self._buffers.get(key)
        if got is None:
            items = self.layout.items
            got = tuple(
                PeerBuffer(
                    src_region=region,
                    src_offset=residue + items[i][4],
                    dst_base=items[i][1],
                    page_bytes=items[i][2],
                    dst_num_pages=items[i][3],
                    src_stride=self.layout.slot_bytes,
                )
                for layer in layers
                for i in self.layout.layer_items[layer]
                if items[i][0] in space
            )
            with self._buffers_lock:
                self._buffers[key] = got
        return got

    def _write_buffers(self, region, residue, space):
        """Every buffer of the entries in ``space``: an offload writes whole page objects."""
        key = ("w", region.region_id, residue, space)
        with self._buffers_lock:
            got = self._buffers.get(key)
        if got is None:
            got = tuple(
                PeerWriteBuffer(
                    dst_region=region,
                    dst_offset=residue + offset,
                    src_base=base,
                    page_bytes=size,
                    src_num_pages=pages,
                    dst_stride=self.layout.slot_bytes,
                )
                for entry, base, size, pages, offset in self.layout.items
                if entry in space
            )
            with self._buffers_lock:
                self._buffers[key] = got
        return got

    def _forget_buffers(self, live_regions):
        """Drop cached buffer tuples of regions no longer mapped (a restarted store)."""
        with self._buffers_lock:
            for key in [k for k in self._buffers if k[1] not in live_regions]:
                del self._buffers[key]

    def _finish_batch(self, batch):
        """Wait out every group, then release; an uncertain batch stays pinned by the reader."""
        try:
            status = self.reader.wait(batch)
            if status.state in (ReadState.SUCCESS, ReadState.FAILED_DRAINED):
                self.reader.release(batch)
            else:
                logger.error("EGM copy left %s: %s", status.state.value, status.error)
                self._mark_fail_stopped(status.error or status.state.value)
            return status
        except BaseException as error:
            self._mark_fail_stopped(str(error))
            raise _UncertainCopy(f"EGM copy drain/release failed: {error}") from error

    def _try_reuse_lookup_leases(self, pending, margin_s=1.0):
        """Build load pin groups from unexpired lookup leases on matching slab epochs, or return None."""
        popped = [(rid, self._pop_lookup_lease(rid)) for rid in pending]
        all_cached = [entry for _, entries in popped if entries for entry in entries]
        if any(not entries for _, entries in popped):
            if all_cached:
                self._release_cached_leases(all_cached)
            return None
        now = time.monotonic()
        groups = []
        used_tokens = set()
        base = 0
        try:
            for (rid, entries), by_name in zip(popped, pending.values()):
                req_keys = self._keys(by_name[PoolName.KV].keys)
                by_key = {}
                for entry in entries:
                    if entry.deadline <= now + margin_s:
                        raise _LeaseMiss
                    for k, off in zip(entry.keys, entry.offsets):
                        by_key.setdefault(k, (entry, off))
                per_entry = OrderedDict()
                for local_i, k in enumerate(req_keys):
                    hit = by_key.get(k)
                    if hit is None:
                        raise _LeaseMiss
                    entry, off = hit
                    rec = per_entry.setdefault(id(entry), (entry, [], []))
                    rec[1].append(base + local_i)
                    rec[2].append(off)
                for entry, pos_list, off_list in per_entry.values():
                    client = self.stores.hold(entry.store_id)
                    if client is None or client.epoch != entry.epoch:
                        if client is not None:
                            self.stores.unhold(client)
                        raise _LeaseMiss
                    groups.append(
                        (
                            client,
                            np.asarray(pos_list, dtype=np.int64),
                            entry.token,
                            off_list,
                            entry.deadline,
                        )
                    )
                    used_tokens.add((entry.store_id, entry.epoch, entry.token))
                base += len(req_keys)
        except _LeaseMiss:
            for client, _, _, _, _ in groups:
                self.stores.unhold(client)
            if all_cached:
                self._release_cached_leases(all_cached)
            return None
        unused = [
            e for e in all_cached if (e.store_id, e.epoch, e.token) not in used_tokens
        ]
        if unused:
            self._release_cached_leases(unused)
        return groups

    def _release_prefetch_lookup_leases(self, keys):
        """Pop and release any cached lookup/coverage lease set covering ``keys``."""
        popped = None
        key_set = set(keys)
        with self._lookup_leases_lock:
            for lease_id, entries in self._lookup_leases.items():
                leased = {k for entry in entries for k in entry.keys}
                if key_set.issubset(leased):
                    popped = self._lookup_leases.pop(lease_id)
                    break
        if popped:
            self._release_cached_leases(popped)

    def _try_reuse_prefetch_leases(self, keys, margin_s=1.0):
        """Pop one cached lookup/coverage lease set covering ``keys`` on matching epochs and build pin groups."""
        now = time.monotonic()
        with self._lookup_leases_lock:
            expired = [
                lease_id
                for lease_id, entries in self._lookup_leases.items()
                if all(entry.deadline <= now for entry in entries)
            ]
            for lease_id in expired:
                self._lookup_leases.pop(lease_id, None)
            popped = None
            for lease_id, entries in self._lookup_leases.items():
                by_key = {}
                live = True
                for entry in entries:
                    if entry.deadline <= now + margin_s:
                        live = False
                        break
                    for key, offset in zip(entry.keys, entry.offsets):
                        by_key.setdefault(key, (entry, offset))
                if live and all(key in by_key for key in keys):
                    popped = self._lookup_leases.pop(lease_id)
                    break
        if popped is None:
            return None

        groups = []
        used_tokens = set()
        try:
            by_key = {}
            for entry in popped:
                for key, offset in zip(entry.keys, entry.offsets):
                    by_key.setdefault(key, (entry, offset))
            per_entry = OrderedDict()
            for local_i, key in enumerate(keys):
                hit = by_key.get(key)
                if hit is None:
                    raise _LeaseMiss
                entry, offset = hit
                rec = per_entry.setdefault(id(entry), (entry, [], []))
                rec[1].append(local_i)
                rec[2].append(offset)
            for entry, pos_list, off_list in per_entry.values():
                client = self.stores.hold(entry.store_id)
                if client is None or client.epoch != entry.epoch:
                    if client is not None:
                        self.stores.unhold(client)
                    raise _LeaseMiss
                groups.append(
                    (
                        client,
                        np.asarray(pos_list, dtype=np.int64),
                        entry.token,
                        off_list,
                        entry.deadline,
                    )
                )
                used_tokens.add((entry.store_id, entry.epoch, entry.token))
        except _LeaseMiss:
            for client, _, _, _, _ in groups:
                self.stores.unhold(client)
            self._release_cached_leases(popped)
            return None

        unused = [
            entry
            for entry in popped
            if (entry.store_id, entry.epoch, entry.token) not in used_tokens
        ]
        if unused:
            self._release_cached_leases(unused)
        return groups

    def _acquire_all(self, keys):
        """Pin every page on the store the lookup found it in; all-or-nothing."""
        by_store = OrderedDict()
        for i, key in enumerate(keys):
            by_store.setdefault(self._route_for(key, self.write_id), []).append(i)
        items = list(by_store.items())

        def acquire_one(item):
            store_id, pos = item
            client = self.stores.hold(store_id)
            if client is None:
                return (
                    store_id,
                    pos,
                    None,
                    RuntimeError(f"EGM store {store_id} is no longer connected"),
                )
            try:
                lease = client.acquire([keys[i] for i in pos], self.lease_ttl_ms)
            except BaseException as error:
                self.stores.unhold(client)
                return store_id, pos, None, error
            if lease is None:
                self.stores.unhold(client)
                return (
                    store_id,
                    pos,
                    None,
                    RuntimeError(
                        f"EGM objects evicted before load ({len(pos)} pages on {store_id})"
                    ),
                )
            token, offsets, deadline = lease
            return (
                store_id,
                pos,
                (client, np.asarray(pos, dtype=np.int64), token, offsets, deadline),
                None,
            )

        if self.parallel_acquire and len(items) > 1 and self._fanout_pool is not None:
            results = list(self._fanout_pool.map(acquire_one, items))
            groups, first_err = [], None
            for _, _, group, err in results:
                if group is not None:
                    groups.append(group)
                elif first_err is None:
                    first_err = err
            if first_err is not None:
                for client, _, token, _, _ in groups:
                    self._release_quietly(client, token)
                    self.stores.unhold(client)
                raise first_err
            return groups

        groups = []
        try:
            for item in items:
                _, _, group, err = acquire_one(item)
                if err is not None:
                    raise err
                groups.append(group)
        except BaseException:
            for client, _, token, _, _ in groups:
                self._release_quietly(client, token)
                self.stores.unhold(client)
            raise
        return groups

    def _renew_groups(self, groups):
        """Extend every pin of a load in flight; the slots, tokens and offsets stay the same."""
        renewed = []
        for client, pos, token, offsets, _ in groups:
            deadline = client.renew(token, self.lease_ttl_ms)
            if deadline is None:
                raise RuntimeError(
                    f"EGM lease on {client.store_id} lapsed before it was renewed"
                )
            renewed.append((client, pos, token, offsets, deadline))
        return renewed

    def _release_quietly(self, client, token):
        try:
            client.release(token)
        except (ConnectionError, RuntimeError) as error:
            # The lease still expires on the service side.
            self._audit("release_failed", store=client.store_id, error=str(error))

    # ---- offload ----

    def _prepare_evict_ready(self, by_name, wait_ready: bool):
        if wait_ready:
            return self.record_transfer_ready()
        has_cuda_indices = any(
            (t.host_indices is not None and t.host_indices.is_cuda)
            or (t.device_indices is not None and t.device_indices.is_cuda)
            for t in by_name.values()
        )
        return self.record_transfer_ready() if has_cuda_indices else None

    def offload(self, transfers, session_id=None):
        self._raise_if_fail_stopped()
        if self.read_only:
            return False
        by_name = self._by_entry(
            self.pool_group.resolve_transfers(transfers, allow_partial=True)
        )
        if by_name is None:
            return False
        if not self.offload_owner:
            # Rank 0 writes the replicated pages; every rank reports so the per-rank counts match.
            self.offload_results.put(True)
            return True
        self.freeze_gc_once()
        self.offload_queue.put(
            (by_name, self.record_transfer_ready(), time.perf_counter())
        )
        return True

    def offload_async_evict(self, transfers, wait_ready: bool = True):
        """Queue one eviction write-back offload and expose completion as a future."""
        self._raise_if_fail_stopped()
        if self.read_only or not self.offload_owner:
            future = Future()
            future.set_running_or_notify_cancel()
            future.set_result(True)
            return future
        offload_alive = (
            self.offload_thread is not None and self.offload_thread.is_alive()
        )
        if self._stopping.is_set() or not offload_alive:
            return None
        by_name = self._by_entry(
            self.pool_group.resolve_transfers(transfers, allow_partial=True)
        )
        if by_name is None:
            future = Future()
            future.set_running_or_notify_cancel()
            future.set_result(False)
            return future
        self.freeze_gc_once()
        future = Future()
        future.set_running_or_notify_cancel()
        ready = self._prepare_evict_ready(by_name, wait_ready)
        self.offload_queue.put(
            _EvictOffload(
                by_name,
                ready,
                time.perf_counter(),
                future,
            )
        )
        return future

    def offload_sync(self, transfers, wait_ready: bool = True):
        """Synchronous eviction safety-net write; non-owner ranks have nothing to write."""
        self._raise_if_fail_stopped()
        if self.read_only or not self.offload_owner:
            return True
        by_name = self._by_entry(
            self.pool_group.resolve_transfers(transfers, allow_partial=True)
        )
        if by_name is None:
            return False
        self.freeze_gc_once()
        try:
            success = self._offload_one(
                by_name,
                ready=self._prepare_evict_ready(by_name, wait_ready),
                queued=time.perf_counter(),
                sync=True,
                evict=True,
            )
        except _UncertainCopy:
            raise
        except BaseException:
            logger.exception("EGM synchronous offload failed")
            success = False
        self.stats["offload"] += success
        return success

    def touch_prefix(self, keys):
        # Queued behind the chain's offloads, so the touch lands after their commits.
        self.offload_queue.put(_PrefixTouch(self._keys(keys)))

    def _offload_loop(self):
        self._bind_cuda_device()
        while True:
            task = self.offload_queue.get()
            try:
                if task is None:
                    return
                if isinstance(task, _PrefixTouch):
                    try:
                        self._touch_stored(task.keys)
                    except Exception:
                        logger.exception("EGM prefix touch failed")
                    continue
                if isinstance(task, _EvictOffload):
                    uncertain_error = None
                    try:
                        success = self._offload_one(
                            task.by_name,
                            task.ready,
                            task.queued,
                            sync=False,
                            evict=True,
                        )
                        self.stats["offload"] += success
                    except _UncertainCopy as error:
                        uncertain_error = error
                        self._mark_fail_stopped(str(error))
                        logger.exception(
                            "EGM eviction offload left uncertain device copy"
                        )
                        success = False
                    except BaseException:
                        logger.exception("EGM eviction offload failed")
                        success = False
                    if not task.future.done():
                        if uncertain_error is not None:
                            task.future.set_exception(uncertain_error)
                        else:
                            task.future.set_result(bool(success))
                    continue
                try:
                    success = self._offload_one(*task)
                    self.stats["offload"] += success
                except _UncertainCopy as error:
                    self._mark_fail_stopped(str(error))
                    logger.exception("EGM offload left uncertain device copy")
                    self.offload_results.put(error)
                    continue
                except BaseException:
                    logger.exception("EGM offload failed")
                    success = False
                self.offload_results.put(success)
            finally:
                self.offload_queue.task_done()

    def _offload_one(self, by_name, ready, queued, sync=False, evict=False):
        # Async watermark writes and the eviction safety net can overlap. Serialize
        # placement and the copy itself so two writers cannot dedup/place the same
        # pages through one unordered store-client/control-plane view.
        with self._offload_io_lock:
            return self._offload_one_locked(
                by_name, ready, queued, sync=sync, evict=evict
            )

    def _offload_one_locked(self, by_name, ready, queued, sync=False, evict=False):
        t0 = time.perf_counter()
        if ready is not None:
            ready.synchronize()
        keys = self._keys(by_name[PoolName.KV].keys)
        rows = self._entry_rows(by_name)
        t1 = time.perf_counter()
        holders = self._holders(keys)
        # A page a write store holds is only touched there (alloc reports it as
        # existing), never copied to another write store; other stores' pages are skipped.
        bound = [h if h in self.write_ids else None for h in holders]
        pending = np.array(
            [h is None or b is not None for h, b in zip(holders, bound)], dtype=bool
        )
        dedup_remote = int((~pending).sum())
        if self.wants_prefix_touch:
            for i in np.flatnonzero(~pending):
                self._note_offloaded(keys[i], holders[i])
        t2 = time.perf_counter()
        steps = []
        for store_id, store_evict in self._write_plan():
            if not pending.any() or self._fail_stopped.is_set():
                break
            if store_id is None:
                unbound = pending & np.array([b is None for b in bound], dtype=bool)
                store_id = self._place(int(unbound.sum()))
                if store_id is None:
                    continue
            mask = pending & np.array(
                [b is None or b == store_id for b in bound], dtype=bool
            )
            if not mask.any():
                continue
            left, step = self._write_step(
                store_id=store_id,
                keys=keys,
                rows=rows,
                pending=mask,
                evict=store_evict,
            )
            pending = (pending & ~mask) | left
            bound = [None if b == store_id else b for b in bound]
            steps.append(step)
        self._audit(
            "offload",
            pages=len(keys),
            new=sum(s["new"] for s in steps),
            dedup=sum(s["dedup"] for s in steps),
            dedup_remote=dedup_remote,
            full=int(pending.sum()),
            steps=steps,
            queue_ms=_ms(queued, t0),
            ready_ms=_ms(t0, t1),
            dedup_ms=_ms(t1, t2),
            total_ms=_ms(queued, time.perf_counter()),
            sync=bool(sync),
            **({"evict": True} if evict else {}),
        )
        return not pending.any()

    def _write_plan(self):
        """(store id, evict) attempts in order; None means "ask the master where"."""
        evict = [(store_id, True) for store_id in self._evict_order()]
        if self.master is None and len(self.write_ids) == 1:
            return evict
        fill = [(store_id, False) for store_id in self.write_ids]
        if self.master is None or self.no_spill:
            return fill + evict
        # Fill free space anywhere in the domain before evicting a write store.
        return fill + [(None, False)] + evict

    def _evict_order(self):
        """Write stores starting from the next one in turn, so each of them keeps rotating."""
        turn = self._evict_turn % len(self.write_ids)
        self._evict_turn += 1
        return self.write_ids[turn:] + self.write_ids[:turn]

    def _place(self, pages):
        try:
            store_id = self.master.rpc(
                "place",
                nbytes=pages * self.layout.object_bytes,
                exclude=self.write_ids,
                host=self.host,
                numa=self.numa,
            )
        except _MASTER_ERRORS as error:
            self._audit("master_failed", call="place", error=str(error))
            return None
        return store_id if store_id in self.stores.ids() else None

    def _write_step(self, store_id, keys, rows, pending, evict):
        """Write the pending pages to one store; returns (pages still pending, audit record)."""
        client = self.stores.hold(store_id)
        if client is None:
            return pending, dict(store=store_id, evict=evict, new=0, dedup=0, full=0)
        try:
            return self._write_to(client, keys, rows, pending, evict)
        except _UncertainCopy:
            raise
        except (ConnectionError, RuntimeError) as error:
            # A dead store must not take the whole offload down; try the next one.
            self._audit("offload_store_failed", store=store_id, error=str(error))
            return pending, dict(
                store=store_id, evict=evict, new=0, dedup=0, full=0, error=str(error)
            )
        finally:
            self.stores.unhold(client)

    def _write_to(self, client, keys, rows, pending, evict):
        t0 = time.perf_counter()
        idx = np.flatnonzero(pending)
        token, offsets, deadline = client.alloc(
            [keys[i] for i in idx], self.layout.object_bytes, evict=evict
        )
        offsets = np.asarray(offsets, dtype=np.int64)
        new = offsets >= 0
        t1 = time.perf_counter()
        fault = self._take_fault("stall-next-offload")
        if fault is not None:
            time.sleep(
                float(fault.get("ms", 0)) / 1e3
            )  # A stuck writer: its reservation must expire.
        if new.any():
            try:
                if time.monotonic() > deadline:
                    # Too late to start: the service may already have quarantined these slots.
                    raise RuntimeError(
                        "EGM write reservation expired before the copy started"
                    )
                self._write_pages(client, rows[:, idx[new]], offsets[new])
            except BaseException as error:
                is_uncertain = isinstance(error, _UncertainCopy)
                if is_uncertain:
                    self._mark_fail_stopped(str(error))
                # A copy that may still land must not find its slots handed to someone else.
                try:
                    client.abort(token, quarantine=is_uncertain)
                except BaseException:
                    logger.warning(
                        "EGM write abort(quarantine=%s) failed for store %s",
                        is_uncertain,
                        client.store_id,
                        exc_info=True,
                    )
                    if not is_uncertain:
                        raise
                raise
            if time.monotonic() > deadline:
                # The service has quarantined these slots; committing would publish nothing useful.
                client.abort(token)
                raise RuntimeError(
                    "EGM write reservation expired before the copy landed"
                )
            # A reservation with no new slot is never recorded, so only commit when one was taken.
            client.commit(token)
        t2 = time.perf_counter()
        full = offsets == FULL
        remaining = pending.copy()
        remaining[idx[~full]] = False
        if self.wants_prefix_touch:
            for i in idx[~full]:
                self._note_offloaded(keys[i], client.store_id)
        return remaining, dict(
            store=client.store_id,
            evict=evict,
            new=int(new.sum()),
            dedup=int((offsets == EXISTS).sum()),
            full=int(full.sum()),
            alloc_ms=_ms(t0, t1),
            copy_commit_ms=_ms(t1, t2),
        )

    def _write_pages(self, client, rows, offsets):
        """Scatter whole page objects into the store's reserved slots; returns once they landed."""
        groups = self._write_groups(client.region, rows, offsets)
        try:
            batch = self.reader.write(groups)
        except BaseException as error:
            if self._is_undrained_error(error):
                self._mark_fail_stopped(str(error))
                raise _UncertainCopy(str(error)) from error
            raise
        status = self._finish_batch(batch)
        if status.state == ReadState.FAILED_UNCERTAIN:
            self._mark_fail_stopped(status.error or status.state.value)
            raise _UncertainCopy(status.error)
        if status.state != ReadState.SUCCESS:
            raise RuntimeError(f"EGM write failed: {status.state.value} {status.error}")

    def _write_groups(self, region, rows, offsets):
        """WriteGroups for pages at ``rows`` going to the slots at byte ``offsets`` of ``region``."""
        local = self.layout.local_pages(rows)
        slot = self.layout.slot_bytes
        residues = offsets % slot
        groups = []
        for residue in np.unique(residues).tolist():
            mask = residues == residue
            for space in self.layout.spaces(local[:, mask]):
                groups.append(
                    WriteGroup(
                        buffers=self._write_buffers(region, residue, space),
                        src_pages=local[space[0]][mask],
                        dst_pages=offsets[mask] // slot,
                    )
                )
        return groups

    def _note_offloaded(self, key, store_id):
        self._offloaded[key] = store_id
        self._offloaded.move_to_end(key)
        while len(self._offloaded) > _ROUTE_CACHE_KEYS:
            self._offloaded.popitem(last=False)

    def _should_touch_store(self, store_id, client):
        gate = self.touch_gate
        if gate in ("always", None, False, 0, 0.0):
            return True
        evicting = self._store_evicting.get(store_id, False) or client.evicting
        if gate == "evict":
            return evicting
        if evicting:
            return True
        usage = self._store_usage.get(store_id, 0.0)
        return usage >= float(gate)

    def _touch_stored(self, keys):
        """One touch per store known to hold pages of the prefix; unknown pages are skipped."""
        by_store = OrderedDict()
        for key in keys:
            store_id = self._offloaded.get(key) or self._route_for(key)
            if store_id is not None:
                by_store.setdefault(store_id, []).append(key)

        targets = []
        skipped = 0
        for store_id, store_keys in by_store.items():
            client = self.stores.hold(store_id)
            if client is None:
                continue
            try:
                should_touch = self._should_touch_store(store_id, client)
            except BaseException:
                self.stores.unhold(client)
                raise
            if not should_touch:
                self.stores.unhold(client)
                skipped += 1
                continue
            targets.append((store_id, client, store_keys))

        def touch_one(item):
            store_id, client, store_keys = item
            try:
                return client.touch(store_keys)
            except (ConnectionError, RuntimeError) as error:
                self._audit("touch_failed", store=store_id, error=str(error))
                return 0
            finally:
                self.stores.unhold(client)

        if self.parallel_touch and len(targets) > 1 and self._fanout_pool is not None:
            touched = sum(self._fanout_pool.map(touch_one, targets))
        else:
            touched = sum(touch_one(item) for item in targets)

        self.stats["touch"] += 1
        self._audit(
            "touch",
            pages=len(keys),
            located=sum(len(k) for k in by_store.values()),
            touched=touched,
            stores=len(targets),
            skipped_stores=skipped,
        )

    def num_completed_offloads(self):
        return self.offload_results.qsize()

    def pop_completed_offload(self):
        result = self.offload_results.get_nowait()
        if isinstance(result, BaseException):
            raise result
        return bool(result)

    # ---- lifecycle ----

    def _fail_pending_offload_tasks(self):
        """Resolve queued eviction futures when the offload worker is already gone."""
        while True:
            try:
                task = self.offload_queue.get_nowait()
            except Empty:
                return
            try:
                if task is None or isinstance(task, _PrefixTouch):
                    continue
                if isinstance(task, _EvictOffload):
                    if not task.future.done():
                        task.future.set_result(False)
                else:
                    self.offload_results.put(False)
            finally:
                self.offload_queue.task_done()

    def reset(self):
        self.pending_loads.clear()
        self.broadcast_loads.clear()
        with self._lookup_leases_lock:
            leftover = [e for entries in self._lookup_leases.values() for e in entries]
            self._lookup_leases.clear()
        if leftover:
            self._release_cached_leases(leftover)
        if self.load_thread is not None and self.load_thread.is_alive():
            self.load_queue.join()
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True)
            if isinstance(self._fanout, _FanoutClient):
                self._fanout.close()
            self._prefetch_pool = (
                None if self._stopping.is_set() else self._create_prefetch_pool()
            )
        offload_alive = (
            self.offload_thread is not None and self.offload_thread.is_alive()
        )
        if not offload_alive:
            self._fail_pending_offload_tasks()
        else:
            self.offload_queue.join()
        while True:
            try:
                self.offload_results.get_nowait()
            except Empty:
                break
        if self.layer_done_counter is not None:
            self.layer_done_counter.reset()

    def close(self):
        self._stopping.set()
        self.reset()
        if self.load_thread is not None and self.load_thread.is_alive():
            self.load_queue.put(None)
            self.load_thread.join()
        if self.offload_thread is not None and self.offload_thread.is_alive():
            self.offload_queue.put(None)
            self.offload_thread.join()
        self._fail_pending_offload_tasks()
        if self._prefetch_pool is not None:
            self._prefetch_pool.shutdown(wait=True)
            self._prefetch_pool = None
        self._teardown_prefetch_fanout()
        if self.membership_thread is not None and self.membership_thread.is_alive():
            self.membership_thread.join()
        if self._fanout_pool is not None:
            self._fanout_pool.shutdown(wait=True)
            self._fanout_pool = None
        if self.broadcaster is not None:
            self.broadcaster.destroy()
            self.broadcaster = None
        self.stores.close_all()
        if self.master is not None:
            try:
                self.master.close()
            except Exception:
                logger.warning("EGM master client close failed", exc_info=True)
            self.master = None
        if self.reader is not None:
            try:
                self.reader.close()
            except Exception as error:  # noqa: BLE001 - an uncertain batch keeps it open
                self._pinned_reader = self.reader
                logger.error("EGM: kv_peer_read reader left open: %s", error)
            self.reader = None
        logger.info("EGM direct linker stats: %s", dict(self.stats))
        if self._audit_stream is not None:
            with self._audit_lock:
                if self._audit_stream is not None:
                    self._audit_stream.close()
                    self._audit_stream = None

"""CPU contracts for indexed HiCache IO, with KVCR and NIXL faked at their modules."""

import atexit
import copy
import ctypes
import dataclasses
import functools
import hashlib
import json
import math
import mmap
import re
import socket
import sys
import threading
import time
import types
import unittest
from array import array
from enum import Enum
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgspec
import torch
import zmq

from sglang.srt.disaggregation.kv_events import (
    BlockRemoved,
    BlockStored,
    KVEventBatch,
    StorageMedium,
    namespaced_block_hash,
)
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.managers.kv_hints import decode_kv_hints_envelope
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache, CacheRequestHandle
from sglang.srt.mem_cache.events import KVCacheEventRecorder
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    HiCacheStorageFailureInjector,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    StorageOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.kvcr.endpoints import (
    control_address,
    require_routable_host,
)
from sglang.srt.mem_cache.storage.kvcr.hints import parse_router_hint, peer_hint
from sglang.srt.mem_cache.storage.kvcr.host_layout import (
    block_key,
    describe_pool,
    page_slots,
    resume_boundaries,
    storage_namespace,
)
from sglang.srt.mem_cache.storage.kvcr.inventory import KVCRInventory
from sglang.srt.mem_cache.storage.kvcr.kvcr_store import (
    KVCRStore,
    _allocate_dram_pool,
)
from sglang.srt.mem_cache.storage.kvcr.telemetry import IntervalStats, TelemetryLog
from sglang.srt.mem_cache.storage_events import StorageEventReducer
from sglang.srt.mem_cache.storage_key_binding import storage_key_to_event_hashes
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import (
    get_event_hash_str,
    get_hash_str,
    get_storage_hash_str,
    hash_str_to_int64,
)
from sglang.srt.multimodal.cache.prefix_identity import (
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, find_available_port

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _route(info, offset, page_keys):
    """A request's router hint for one shard, narrowed to these pages."""
    extra = info.extra_info
    hint = peer_hint(
        parse_router_hint(extra["kv_hints"], offset),
        page_keys,
        extra.get("storage_key_to_event_hash"),
    )
    return None if hint is None else msgspec.to_builtins(hint)


def _page(router_hash):
    """A full storage-page key whose router hash is router_hash."""
    return f"{router_hash:016x}" + "0" * 48


class _HostPool:
    def __init__(self, sizes=(8, 3), page_size=2, pages=8):
        self.page_size, self.size = page_size, pages * page_size
        self.layout, self.dtype = "page_first", torch.uint8
        self.buffers = [torch.zeros((pages, size), dtype=self.dtype) for size in sizes]
        self.kv_buffer = self.buffers[0]

    def get_page_buffer_meta(self, indices):
        pointers, sizes = [], []
        for start in indices.tolist()[:: self.page_size]:
            for buffer in self.buffers:
                slot = start // self.page_size
                pointers.append(buffer[slot].data_ptr())
                sizes.append(buffer.shape[1])
        return pointers, sizes


class _MemoryRef(msgspec.Struct, frozen=True, kw_only=True):
    end_point_name: str
    label: str
    element_index: int


class _QueryStatus(Enum):
    HIT = "hit"
    FETCHABLE = "fetchable"
    MISS = "miss"


class _CopyTransport:
    """External API substitute that copies the addresses selected by real adapter logic."""

    def __init__(self, layouts):
        self.components = {
            part.name: part for p in layouts.values() for part in p.components
        }
        self.storage, self.completed, self.hints = {}, {}, {}
        self.next_handle = 0

    def deposit(self, blocks):
        for key, refs in blocks.items():
            self.storage[key] = {
                ref.label: ctypes.string_at(
                    self.components[ref.label].address
                    + ref.element_index * self.components[ref.label].stride,
                    self.components[ref.label].size,
                )
                for ref in refs
            }
        return self._complete({key: SimpleNamespace(success=True) for key in blocks})

    def deliver(self, blocks, request_id=None):
        results = {}
        for key, refs in blocks.items():
            data = self.storage.get(key)
            ok = data is not None and all(ref.label in data for ref in refs)
            if ok:
                for ref in refs:
                    part = self.components[ref.label]
                    ctypes.memmove(
                        part.address + ref.element_index * part.stride,
                        data[ref.label],
                        part.size,
                    )
            results[key] = SimpleNamespace(success=ok)
        return self._complete(results)

    def _complete(self, result):
        self.next_handle += 1
        self.completed[self.next_handle] = result
        return self.next_handle

    def poll_completed(self):
        result = list(self.completed.items())
        self.completed.clear()
        return result

    def query(self, keys, request_id=None):
        return [
            (_QueryStatus.HIT if k in self.storage else _QueryStatus.MISS, None)
            for k in keys
        ]

    def submit_hint(self, hint, request_id=None):
        # KVCR's public API requires typed envelopes and typed actions.
        if not isinstance(hint, msgspec.Struct) or not all(
            isinstance(action, msgspec.Struct) for action in hint.actions
        ):
            raise ValueError("invalid router hint")
        self.hints[request_id] = msgspec.to_builtins(hint)

    def discard_hint(self, request_id):
        del self.hints[request_id]

    def close(self):
        pass


class _StrictPeerTransport(_CopyTransport):
    """Native-style hint membership at the external dependency boundary."""

    def __init__(self, layouts, peers):
        super().__init__(layouts)
        self.peers, self.reads = peers, []

    def _hinted(self, request_id):
        hint = self.hints.get(request_id)
        if hint is None:
            return None, set()
        payload = hint["actions"][0]["payload"]
        return payload["source_control_endpoint"], set(payload["block_hashes"])

    def _authorized(self, request_id):
        source, allowed = self._hinted(request_id)
        return {
            key: data
            for key, data in self.peers.get(source, {}).items()
            if int(key[:16], 16) in allowed
        }

    def query(self, keys, request_id=None):
        # Like KVCR, FETCHABLE means only that the hint names the page.
        _, allowed = self._hinted(request_id)
        return [
            (
                _QueryStatus.HIT
                if key in self.storage
                else _QueryStatus.FETCHABLE
                if int(key[:16], 16) in allowed
                else _QueryStatus.MISS,
                None,
            )
            for key in keys
        ]

    def deliver(self, blocks, request_id=None):
        self.reads.append(tuple(blocks))
        prior = self.storage
        try:
            self.storage = {**self._authorized(request_id), **prior}
            return super().deliver(blocks, request_id)
        finally:
            self.storage = prior

    def fetch(self, keys, request_id=None, expected_layout=None):
        """Copy hinted peer pages into local storage."""
        self.fetches = getattr(self, "fetches", 0) + 1
        available = self._authorized(request_id)
        self.storage.update({k: available[k] for k in keys if k in available})
        return self._complete(
            {
                k: SimpleNamespace(
                    success=k in self.storage,
                    release_handle=k,
                    reason=None if k in self.storage else "not_resident",
                )
                for k in keys
            }
        )

    def release(self, handles):
        return [(handle, True) for handle in handles]


def _hint_gate(backend, recorder, page_size=2):
    """The UnifiedRadixCache state its kv_hints gate reads, and nothing else."""
    cache = object.__new__(UnifiedRadixCache)
    cache.tree_core = SimpleNamespace(
        enable_storage=True,
        page_size=page_size,
        kv_events=recorder,
        keep_request_cache_salt=lambda: None,
    )
    cache.cache_controller = SimpleNamespace(
        storage_backend=backend, storage_config=SimpleNamespace(dcp_size=1)
    )
    cache.pp_size = 1
    cache._init_storage_kv_events()
    return cache


_STORE = "sglang.srt.mem_cache.storage.kvcr.kvcr_store"
_TELEMETRY = "sglang.srt.mem_cache.storage.kvcr.telemetry"


def _config(**fields):
    """A single-rank page-first storage config with these fields replaced."""
    return dataclasses.replace(
        HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=False,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="glm-test",
        ),
        **fields,
    )


def _envelope(hashes, endpoint="tcp://peer:32100", **payload):
    """A router's kv.fetch hint naming these block hashes at endpoint."""
    return {
        "protocol_version": "0.1",
        "message_id": "m",
        "actions": [
            {
                "action_id": "a",
                "action_type": "kv.fetch",
                "action_version": "1.0",
                "payload": {
                    "source_control_endpoint": endpoint,
                    "block_hashes": list(hashes),
                    **payload,
                },
            }
        ],
    }


def _start_until_kvcr_raises(test, backend, error, startup_error=None, channel=None):
    """Run _start against a KVCR whose constructor raises error.

    Returns the constructor's arguments; the failure must be fatal.
    """
    calls = []

    def construct(**kwargs):
        calls.append(kwargs)
        raise error

    modules = _fake_kvcr_modules()
    modules["kvcr"].KVCR = construct
    if channel is not None:
        modules["kvcr"].ZmqPeerControlChannel = channel
    if startup_error is not None:
        modules["kvcr.types"].KVCRStartupError = startup_error
    with (
        patch.dict("sys.modules", modules),
        patch(f"{_STORE}.os._exit", side_effect=SystemExit(1)),
        test.assertLogs(_STORE, "CRITICAL"),
        test.assertRaises(SystemExit) as fatal,
    ):
        backend._start()
    test.assertEqual(fatal.exception.code, 1)
    (kwargs,) = calls
    return kwargs


class TestKVCRStorage(CustomTestCase):
    def setUp(self):
        self.config = _config(tp_size=2)
        # A standalone replica on one node: no DP controller numbered this process.
        self.enterContext(get_parallel().override(dp_rank=None, nnodes=1))
        # Real port reservations are covered by TestPortReservation.
        self.enterContext(patch.object(KVCRStore, "_reserve_ports"))
        self.enterContext(patch.dict("sys.modules", _fake_kvcr_modules()))
        self.pool = _HostPool()
        self.backend = KVCRStore(self.config, self.pool)
        self.backend._namespace = storage_namespace(self.config, self.backend._layouts)
        self.transport = self.backend._runner = _CopyTransport(self.backend._layouts)
        self.keys = [f"{i + 1:064x}" for i in range(4)]

    def test_rank_local_backup_preserves_upstream_writer_selection(self):
        controller = object.__new__(HiCacheController)
        controller.storage_config = SimpleNamespace(is_storage_writer=False)
        controller.storage_backend = SimpleNamespace(requires_rank_local_backup=False)
        self.assertTrue(controller.backup_skip)
        controller.storage_backend.requires_rank_local_backup = True
        self.assertFalse(controller.backup_skip)
        controller.storage_backend.requires_rank_local_backup = False
        controller.storage_config.is_storage_writer = True
        self.assertFalse(controller.backup_skip)

    def test_cp_shards_without_attention_dp_use_dense_offsets(self):
        """TP4/CP2 source endpoints must cover exactly four shards."""
        backends = []
        for rank in range(4):
            cp_rank, attn_tp_rank = divmod(rank, 2)
            # Without attention DP, HiCache numbers TP across the CP group.
            config = dataclasses.replace(
                self.config,
                tp_rank=rank,
                tp_size=4,
                attn_cp_rank=cp_rank,
                attn_cp_size=2,
                extra_config={"control_advertise_host": "source.example"},
            )
            with get_parallel().override(attn_tp_rank=attn_tp_rank, attn_tp_size=2):
                backends.append(KVCRStore(config, self.pool))
                self.addCleanup(backends[-1].close)
        self.assertEqual([b._offset for b in backends], [0, 1, 2, 3])
        self.assertEqual(
            [control_address(b.config, b._extra)[1] for b in backends],
            [32100, 32101, 32102, 32103],
        )
        # The same dense shards gate inventory: all four must hold a page.
        self.assertEqual([b.kv_event_shard for b in backends], [0, 1, 2, 3])
        self.assertEqual([b.kv_event_shard_count for b in backends], [4] * 4)
        batches = {backend.kv_event_shard: [] for backend in backends[1:]}
        self.assertEqual(
            StorageEventReducer(4).update(batches, local_shard=0, local_events=[]), []
        )

    def test_whole_page_components_round_trip_to_different_slots(self):
        """A restore must move every unequal-sized component, not only primary KV."""
        for part, buffer in enumerate(self.pool.buffers):
            buffer[0].fill_(17 + part)
            buffer[1].fill_(29 + part)
        self.assertEqual(
            self.backend.batch_set_v1(self.keys[:2], torch.arange(4)), [True, True]
        )
        self.assertEqual(
            self.backend.batch_get_v1(self.keys[:2], torch.arange(8, 12)), [True, True]
        )
        for buffer in self.pool.buffers:
            self.assertTrue(torch.equal(buffer[:2], buffer[4:6]))
        # Missing one component must not produce a valid page.
        identity = block_key(self.keys[0], self.backend._namespace, "kv")
        self.transport.storage[identity].pop("kv_1")
        self.assertEqual(
            self.backend.batch_get_v1(self.keys[:1], torch.arange(12, 14)), [False]
        )

    def test_cache_salt_isolates_v2_kv_indexer_and_mamba_bytes(self):
        """Removing the namespace seed must expose a cross-tenant L3 hit here."""
        self.backend = KVCRStore(self.config, self.pool)
        pools = {PoolName.KV: self.pool}
        for name, sizes in ((PoolName.INDEXER, (5,)), (PoolName.MAMBA, (9, 3))):
            pools[name] = _HostPool(sizes=sizes)
            self.backend.register_mem_host_pool_v2(pools[name], name)
        self.backend._namespace = storage_namespace(self.config, self.backend._layouts)
        self.transport = self.backend._runner = _CopyTransport(self.backend._layouts)

        def keys(salt):
            return get_storage_hash_str(
                RadixKey(array("q", range(1, 9)), cache_salt=salt), page_size=2
            )

        def transfers(hashes, destination=False):
            return [
                PoolTransfer(
                    name,
                    host_indices=(
                        torch.arange(2, 4) if destination else torch.arange(2)
                    )
                    if name == PoolName.MAMBA
                    else (torch.arange(8, 16) if destination else torch.arange(8)),
                    keys=hashes[-1:] if name == PoolName.MAMBA else hashes,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES
                    if name == PoolName.MAMBA
                    else PoolHitPolicy.ALL_PAGES,
                )
                for name in pools
            ]

        a, b = keys("tenant-a"), keys("tenant-b")
        self.assertTrue(set(a).isdisjoint(b))
        for number, pool in enumerate(pools.values()):
            for component, buffer in enumerate(pool.buffers):
                for page in range(1 if list(pools)[number] == PoolName.MAMBA else 4):
                    buffer[page].fill_(31 + 7 * number + component + page)
        written = self.backend.batch_set_v2(transfers(a))
        self.assertTrue(all(all(flags) for flags in written.values()))
        positive = self.backend.batch_exists_v2(a, transfers(a)[1:])
        self.assertEqual(positive.kv_hit_pages, 4)
        self.assertEqual(positive.restorable_prefix_pages, [4])
        negative = self.backend.batch_exists_v2(b, transfers(b)[1:])
        self.assertEqual(negative.kv_hit_pages, 0)
        self.assertFalse(negative.restorable_prefix_pages)
        missed = self.backend.batch_get_v2(transfers(b, destination=True))
        self.assertFalse(any(any(flags) for flags in missed.values()))
        for name, pool in pools.items():
            for buffer in pool.buffers:
                self.assertFalse(
                    torch.count_nonzero(
                        buffer[1:2] if name == PoolName.MAMBA else buffer[4:8]
                    )
                )
        restored = self.backend.batch_get_v2(transfers(a, destination=True))
        self.assertTrue(all(all(flags) for flags in restored.values()))
        for name, pool in pools.items():
            for buffer in pool.buffers:
                self.assertTrue(
                    torch.equal(buffer[0:1], buffer[1:2])
                    if name == PoolName.MAMBA
                    else torch.equal(buffer[:4], buffer[4:8])
                )

    def test_storage_controller_keeps_salt_in_lookup_and_prefix_continuation(self):
        """List-converting a RadixKey at the storage boundary must fail closed."""
        a = RadixKey(array("q", range(1, 9)), cache_salt="tenant-a")
        b = RadixKey(array("q", range(1, 9)), cache_salt="tenant-b")
        hashes = get_storage_hash_str(a, page_size=2)
        self.assertEqual(self.backend.batch_set_v1(hashes, torch.arange(8)), [True] * 4)
        for controller_type in (HiCacheController, HybridCacheController):
            controller = controller_type.__new__(controller_type)
            controller.page_size, controller.storage_backend = 2, self.backend
            for key, expected in ((a, 8), (b, 0)):
                operation = StorageOperation(None, key)
                operation.assume_stored = False
                self.assertEqual(controller._storage_hit_query(operation)[1], expected)
            head = get_storage_hash_str(a[:4], page_size=2)
            tail = StorageOperation(None, a[4:], last_hash=head[-1], prefix_keys=head)
            tail.assume_stored = False
            found, count = controller._storage_hit_query(tail)
            self.assertEqual(found, hashes[2:])
            self.assertEqual(count, 4)

    def test_storage_salt_namespaces_preserve_legacy_and_avoid_join_collisions(self):
        """Tenant/adapter tuple framing must not collapse distinct identities."""
        tokens = array("q", range(1, 9))
        plain = get_storage_hash_str(RadixKey(tokens), page_size=2)
        self.assertEqual(plain, get_hash_str(tokens, page_size=2))
        self.assertEqual(
            plain, get_storage_hash_str(RadixKey(tokens, cache_salt=""), page_size=2)
        )
        identities = (
            (None, "tenant-a"),
            (None, "tenant-b"),
            (None, "租户-α"),
            ("a", "bc"),
            ("ab", "c"),
            ("adapter-a", "tenant-a"),
        )
        chains = [
            get_storage_hash_str(
                RadixKey(tokens, extra_key=extra, cache_salt=salt), page_size=2
            )
            for extra, salt in identities
        ]
        for page in range(len(plain)):
            self.assertEqual(
                len({plain[page], *(chain[page] for chain in chains)}), 1 + len(chains)
            )

    def test_peer_hint_binds_media_across_cached_prefix(self):
        def key_with_image(image):
            return RadixKey(
                array("q", range(8)),
                cache_salt="tenant",
                media_identity=MediaPrefixIdentity.from_spans(
                    [MediaCacheSpan(2, 3, bytes([image]) * 32)]
                ),
            )

        a, b = key_with_image(1), key_with_image(2)
        pages = get_storage_hash_str(a, page_size=2)
        entire = storage_key_to_event_hashes(a, 2, [], None, namespace_seed=None)
        self.assertEqual(list(entire), pages)
        for key, expected in ((a, {k: entire[k] for k in pages[2:]}), (b, {})):
            binding = storage_key_to_event_hashes(
                a[4:],
                2,
                range(4),
                pages[1],
                namespace_seed=None,
                media_identity=key.media_identity,
            )
            self.assertEqual(binding, expected)
        self.assertEqual(
            storage_key_to_event_hashes(
                a[4:], 2, range(4), pages[1], namespace_seed=None
            ),
            {},
        )

    def test_peer_hint_translates_only_bound_requested_pages(self):
        key = RadixKey(array("q", range(8)), cache_salt="tenant-a")
        mapping = storage_key_to_event_hashes(key, 2, None, None, namespace_seed=None)
        pages = list(mapping)
        hint = _envelope(list(mapping.values())[:2])
        saved = copy.deepcopy(hint)
        info = HiCacheStorageExtraInfo(
            extra_info={"kv_hints": hint, "storage_key_to_event_hash": mapping}
        )
        translated = _route(info, 1, pages)
        payload = translated["actions"][0]["payload"]
        self.assertEqual(payload["source_control_endpoint"], "tcp://peer:32101")
        self.assertEqual(payload["block_hashes"], [int(h[:16], 16) for h in pages[:2]])
        self.assertEqual(hint, saved)
        other = get_storage_hash_str(
            RadixKey(array("q", range(8)), cache_salt="tenant-b"), page_size=2
        )
        self.assertIsNone(_route(info, 0, other))
        # Narrowed to the batch: a page outside the hint is not named.
        self.assertEqual(
            _route(info, 0, pages[1:])["actions"][0]["payload"]["block_hashes"],
            [int(pages[1][:16], 16)],
        )
        for invalid in ({}, [], {pages[0]: True}, {pages[0]: -1}):
            info.extra_info["storage_key_to_event_hash"] = invalid
            self.assertIsNone(_route(info, 0, pages))

    def test_salted_peer_prefetch_restores_kv_and_indexer_bytes(self):
        """Separate owners, strict advertised membership, actual continuation bytes."""
        writer = KVCRStore(self.config, self.pool)
        source_pools = {PoolName.KV: self.pool}
        for name, sizes in ((PoolName.INDEXER, (5,)), (PoolName.MAMBA, (9, 3))):
            source_pools[name] = _HostPool(sizes=sizes)
            writer.register_mem_host_pool_v2(source_pools[name], name)
        writer._namespace = storage_namespace(self.config, writer._layouts)
        source = writer._runner = _CopyTransport(writer._layouts)
        key = RadixKey(array("q", range(8)), cache_salt="tenant-a")
        hashes = get_storage_hash_str(key, page_size=2)

        def transfers(pools, hashes=hashes):
            return [
                PoolTransfer(
                    name,
                    host_indices=torch.arange(2 if name == PoolName.MAMBA else 8),
                    keys=hashes[-1:] if name == PoolName.MAMBA else hashes,
                    hit_policy=PoolHitPolicy.TRAILING_PAGES
                    if name == PoolName.MAMBA
                    else PoolHitPolicy.ALL_PAGES,
                    indices_from_pool=PoolName.KV if name == PoolName.INDEXER else None,
                )
                for name in pools
            ]

        for number, pool in enumerate(source_pools.values()):
            for component, buffer in enumerate(pool.buffers):
                for page in range(1 if pool is source_pools[PoolName.MAMBA] else 4):
                    buffer[page].fill_(31 + 7 * number + component + page)
        written = writer.batch_set_v2(transfers(source_pools))
        self.assertTrue(all(all(flags) for flags in written.values()))
        destination_pools = {
            name: _HostPool(sizes=tuple(b.shape[1] for b in pool.buffers))
            for name, pool in source_pools.items()
        }
        reader = KVCRStore(
            dataclasses.replace(self.config, extra_config={"enable_remote_hint": True}),
            destination_pools[PoolName.KV],
        )
        for name, pool in destination_pools.items():
            if name != PoolName.KV:
                reader.register_mem_host_pool_v2(pool, name)
        reader._namespace = storage_namespace(self.config, reader._layouts)
        transport = reader._runner = _StrictPeerTransport(
            reader._layouts, {"tcp://peer:32100": source.storage}
        )
        c = HybridCacheController.__new__(HybridCacheController)
        c.page_size, c.storage_backend = 2, reader
        c.page_get_func = c._page_get_zero_copy
        c.pp_prefetch_command_group = None
        c.prefetch_queue, c.prefetch_sync_queue = Queue(), Queue()
        c.storage_stop_event = Event()
        # The source publishes event IDs namespaced by the request's salt.
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        seed = recorder.namespace_seed(None, "tenant-a")
        published = [
            namespaced_block_hash(hash_str_to_int64(h), namespace_seed=seed)
            & ((1 << 64) - 1)
            for h in get_event_hash_str(key, page_size=2)
        ]
        hint = decode_kv_hints_envelope(_envelope(published))

        # Build read metadata through the scheduler-side hint gate.
        gate = _hint_gate(reader, recorder)

        def submit(rid, radix_key, pool_transfers):
            metadata = gate._storage_read_metadata(hint, radix_key, [], None)
            self.assertIn("storage_key_to_event_hash", metadata)
            operation = c.submit_prefetch(
                CacheRequestHandle(rid, 0),
                radix_key,
                None,
                None,
                [],
                pool_transfers,
                storage_read_metadata=metadata,
            ).operation
            self.assertIs(c.prefetch_queue.get_nowait(), operation)
            return operation

        operation = submit("peer", key, transfers(destination_pools)[1:2])
        operation.hash_value, count = c._storage_hit_query(operation)
        self.assertEqual(count, 8)
        operation.host_indices = torch.arange(8)
        c._page_transfer_with_stable_layout(operation)
        self.assertEqual(c.prefetch_sync_queue.get_nowait().completed_tokens, 8)
        for name in (PoolName.KV, PoolName.INDEXER):
            for expected, actual in zip(
                source_pools[name].buffers, destination_pools[name].buffers
            ):
                self.assertTrue(torch.equal(expected[:4], actual[:4]))
        self.assertFalse(transport.storage)  # All bytes came from the other owner.
        self.assertFalse(transport.hints)  # No request authorization leaked.

        # By default the hinted page's Mamba state is fetched from the peer too.
        hybrid = submit("hybrid", key, transfers(destination_pools)[1:])
        self.assertEqual(c._storage_hit_query(hybrid)[1], 8)
        hinted = HiCacheStorageExtraInfo(extra_info=hybrid.storage_read_metadata)
        mamba = [t for t in transfers(destination_pools) if t.name == PoolName.MAMBA]
        got = reader.batch_get_v2(mamba, extra_info=hinted)
        self.assertEqual(list(got.values()), [[True]])
        for expected, actual in zip(
            source_pools[PoolName.MAMBA].buffers,
            destination_pools[PoolName.MAMBA].buffers,
        ):
            self.assertTrue(torch.equal(expected[:1], actual[:1]))
        # The lookup confirmed the window by copying only that state locally.
        self.assertEqual([k.rsplit(b"#", 1)[1] for k in transport.storage], [b"mamba"])
        self.assertEqual(transport.fetches, 1)
        self.assertFalse(transport.hints)

        # A window the peer lost falls back to the last one it still holds.
        for buffer in source_pools[PoolName.MAMBA].buffers:
            buffer[1].fill_(77)
        checkpoint = PoolTransfer(
            PoolName.MAMBA,
            host_indices=torch.arange(2, 4),
            keys=hashes[1:2],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        writer.batch_set_v2([checkpoint])
        del source.storage[writer._key(hashes[-1], "mamba")]
        transport.storage.clear()  # This replica evicted what it fetched.
        fallback = submit("fallback", key, transfers(destination_pools)[1:])
        self.assertEqual(c._storage_hit_query(fallback)[1], 4)
        checkpoint.host_indices = torch.arange(2)
        got = reader.batch_get_v2([checkpoint], extra_info=hinted)
        self.assertEqual(list(got.values()), [[True]])
        for actual in destination_pools[PoolName.MAMBA].buffers:
            self.assertTrue(bool((actual[0] == 77).all()))

        other = RadixKey(array("q", range(8)), cache_salt="tenant-b")
        denied = submit("other", other, None)
        self.assertEqual(c._storage_hit_query(denied)[1], 0)
        before = {
            name: [buffer.clone() for buffer in pool.buffers]
            for name, pool in destination_pools.items()
        }
        foreign = transfers(destination_pools, get_storage_hash_str(other, page_size=2))
        missed = reader.batch_get_v2(
            foreign,
            extra_info=HiCacheStorageExtraInfo(extra_info=denied.storage_read_metadata),
        )
        self.assertFalse(any(any(flags) for flags in missed.values()))
        for name, pool in destination_pools.items():
            for prior, actual in zip(before[name], pool.buffers):
                self.assertTrue(torch.equal(prior, actual))

    def test_static_misconfiguration_fails_construction(self):
        """A missing package or bad option fails the attach, not every later IO."""
        no_adopt = types.ModuleType("kvcr")
        no_adopt.ZmqPeerControlChannel = object
        for module in (None, types.ModuleType("kvcr"), no_adopt):
            # Missing, or older than 0.2.0 (no top-level ZmqPeerControlChannel,
            # or a control channel that cannot adopt a reserved listener).
            with (
                self.subTest(kvcr=module),
                patch.dict("sys.modules", {"kvcr": module}),
                self.assertRaisesRegex(ImportError, "kvcr>=0.2.0"),
            ):
                KVCRStore(self.config, self.pool)
        for extra, message in (
            ({"local_dram_bytes": "8G"}, "local DRAM budget"),
            ({"local_dram_bytes": 0}, "local DRAM budget"),
            ({"local_dram_pool_pages": [1]}, "local DRAM budget"),
            ({"local_dram_pool_pages": {"kv": 0}}, "local DRAM budget"),
            ({"local_dram_pool_pages": {"kv": "100"}}, "local DRAM budget"),
            (
                {"operation_timeout_ms": 40000, "abandon_timeout_ms": 60000},
                "at least twice",
            ),
            ({"operation_timeout_ms": 0}, "operation_timeout_ms"),
            ({"operation_timeout_ms": "30000"}, "operation_timeout_ms"),
            ({"abandon_timeout_ms": True}, "abandon_timeout_ms"),
            # Too short to derive an operation deadline from.
            ({"abandon_timeout_ms": 1}, "at least twice"),
            ({"nixl_listen_port": 70000}, "nixl_listen_port"),
            ({"nixl_listen_port": True}, "nixl_listen_port"),
            ({"control_port": 70000}, "control_port"),
            # KVCR 0.2.0's control channel binds IPv4 only.
            ({"control_host": "::"}, "IPv4"),
            ({"control_host": "fd00::1"}, "IPv4"),
            (
                {"enable_remote_hint": True, "control_advertise_host": "2001:db8::1"},
                "control_advertise_host must be an IPv4",
            ),
            ({"control_port": 65535}, "control-port range"),
            ({"control_port": 40000, "nixl_listen_port": 40000}, "overlaps"),
            # Shard 1's control port would be shard 0's NIXL port.
            ({"control_port": 40000, "nixl_listen_port": 40001}, "overlaps"),
            ({"control_advertise_host": "0.0.0.0"}, "unspecified"),
            ({"control_advertise_host": "tcp://worker-a"}, "not a URL"),
            ({"control_port": True}, "control_port must be a valid integer port"),
            # An invalid optional deadline must not reach native registration.
            *(
                ({"startup_timeout_seconds": budget}, "startup_timeout_seconds")
                for budget in (0, -1, True, 1.5, "30000", None)
            ),
            # Boolean options are strict: a string or an int is not a switch.
            *(
                ({name: value}, f"{name} must be a boolean")
                for name in ("enable_remote_hint", "enable_telemetry")
                for value in ("false", 1, None)
            ),
            ({"publish_inventory": "true"}, "publish_inventory must be a boolean"),
            # A backend tag, when set, is a non-empty string.
            ({"extra_backend_tag": ""}, "extra_backend_tag"),
            ({"extra_backend_tag": 7}, "extra_backend_tag"),
        ):
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, message),
            ):
                KVCRStore(
                    dataclasses.replace(self.config, extra_config=extra), self.pool
                )
        # Set past the config's own validation, as a DCP launch would.
        dcp = copy.copy(self.config)
        dcp.dcp_size = 2
        with self.assertRaisesRegex(ValueError, "does not support DCP"):
            KVCRStore(dcp, self.pool)
        # A budget below one page fails the attach once the pools are known.
        tiny = KVCRStore(
            dataclasses.replace(self.config, extra_config={"local_dram_bytes": 1}),
            self.pool,
        )
        self.addCleanup(tiny.close)
        with self.assertRaisesRegex(ValueError, "cannot hold one page"):
            tiny.on_host_pools_registered()
        # A pool registered after the attach (a draft sidecar) is checked
        # against the shrunken split when it registers, not at the first IO.
        late = KVCRStore(
            dataclasses.replace(
                self.config,
                # 88 host bytes per pool: 12 bytes give the KV pool one page
                # alone, and no pool a page once a second one joins.
                extra_config={"local_dram_bytes": 12},
            ),
            self.pool,
        )
        self.addCleanup(late.close)
        late.on_host_pools_registered()
        with self.assertRaisesRegex(ValueError, "cannot hold one page"):
            late.register_mem_host_pool_v2(_HostPool(), "draft_kv")
        self.assertNotIn("draft_kv", late._layouts)
        # Native startup (registration, binds) still waits for the first IO.
        backend = KVCRStore(self.config, self.pool)
        self.addCleanup(backend.close)
        backend.on_host_pools_registered()
        self.assertIsNone(backend._runner)
        self.assertIsNone(backend._poll_thread)

    def test_default_deadlines_scale_with_one_storage_batch(self):
        """Large pages get more time before a slow transfer becomes uncertain."""

        def pools(page_bytes):
            component = SimpleNamespace(size=page_bytes)
            return {"kv": SimpleNamespace(components=[component])}

        def timeouts(page_bytes, **extra):
            store = KVCRStore(
                dataclasses.replace(self.config, extra_config=extra), self.pool
            )
            self.addCleanup(store.close)
            return store._timeouts(pools(page_bytes))

        # The test pool, and 8 MiB pages (1 GiB batches), keep the floors.
        self.assertEqual(self.backend._timeouts(), (5000, 30000))
        self.assertEqual(timeouts(8 << 20), (5000, 30000))
        # 64 MiB pages: an 8 GiB batch at 250 MB/s.
        operation = math.ceil(128 * (64 << 20) * 1000 / (250 * 1000**2))
        self.assertEqual(timeouts(64 << 20), (operation, 3 * operation))
        # Setting one derives the other, within KVCR's 2x rule.
        self.assertEqual(timeouts(64 << 20, abandon_timeout_ms=20000), (10000, 20000))
        self.assertEqual(timeouts(64 << 20, operation_timeout_ms=1000), (1000, 30000))
        self.assertEqual(
            timeouts(1, operation_timeout_ms=4000, abandon_timeout_ms=9000),
            (4000, 9000),
        )

    def test_remote_hints_require_one_node(self):
        """Peers address shard k from shard 0's host, so shards cannot span nodes."""
        hinted = {"enable_remote_hint": True, "control_advertise_host": "10.0.0.1"}
        with get_parallel().override(nnodes=2):
            for extra in (hinted, {**hinted, "publish_inventory": True}):
                with (
                    self.subTest(extra=extra),
                    self.assertRaisesRegex(ValueError, "--nnodes 1"),
                ):
                    KVCRStore(
                        dataclasses.replace(self.config, tp_rank=1, extra_config=extra),
                        self.pool,
                    )
            # Local-only KVCR has no cross-node addressing.
            local = KVCRStore(self.config, self.pool)
            self.addCleanup(local.close)

    def test_logical_anchor_queries_intersect_physical_all_page_pools(self):
        """A DSv4 logical anchor proves nothing without its physical sidecars."""
        backend = KVCRStore(self.config, SimpleNamespace(kv_buffer=None))
        for name in (
            PoolName.DEEPSEEK_V4_C4,
            PoolName.DEEPSEEK_V4_C4_INDEXER,
            PoolName.SWA,
            PoolName.DEEPSEEK_V4_C4_STATE,
        ):
            backend.register_mem_host_pool_v2(_HostPool(), name)
        backend._namespace = storage_namespace(self.config, backend._layouts)
        transport = backend._runner = _CopyTransport(backend._layouts)
        self.assertEqual(backend.batch_exists(self.keys), 0)

        for name, count in (
            (PoolName.DEEPSEEK_V4_C4, 4),
            (PoolName.DEEPSEEK_V4_C4_INDEXER, 2),
        ):
            for key in self.keys[:count]:
                transport.storage[block_key(key, backend._namespace, str(name))] = {}
        # Missing SWA/state pages do not constrain the bare all-pages probe.
        result = backend.batch_exists_v2(self.keys)
        self.assertEqual(result.kv_hit_pages, 2)
        self.assertEqual(result.restorable_prefix_pages, [1, 2])

    def test_bare_logical_anchor_without_all_page_evidence_is_a_miss(self):
        """Empty or trailing-only registrations cannot prove a full prefix."""
        for pools in ((), (PoolName.SWA, PoolName.MAMBA)):
            with self.subTest(pools=pools):
                backend = KVCRStore(self.config, SimpleNamespace(kv_buffer=None))
                for name in pools:
                    backend.register_mem_host_pool_v2(_HostPool(), name)
                backend._namespace = storage_namespace(self.config, backend._layouts)
                backend._runner = _CopyTransport(backend._layouts)
                self.assertEqual(backend.batch_exists(self.keys), 0)
                self.assertEqual(backend.batch_exists([]), 0)

    def test_constructor_failure_is_fatal_and_retains_unsafe_mappings(self):
        """A startup error cannot leave wait_complete behind a dead IO thread.

        A quiescent failure may unwind mappings, but a nonquiescent failure
        must retain them until process exit. An unset optional deadline keeps
        KVCR's default.
        """

        class StartupError(RuntimeError):
            pass

        original_mmap = mmap.mmap
        for error_type in (RuntimeError, StartupError):
            for budget in (None, 180):
                with self.subTest(error_type=error_type, budget=budget):
                    self.config.extra_config = {"local_dram_bytes": 128}
                    if budget is not None:
                        self.config.extra_config["startup_timeout_seconds"] = budget
                    backend = KVCRStore(self.config, self.pool)
                    mappings = []

                    def allocate(*args, mappings=mappings, **kwargs):
                        allocation = original_mmap(*args, **kwargs)
                        mappings.append(allocation)
                        return allocation

                    try:
                        with patch(f"{_STORE}.mmap.mmap", side_effect=allocate):
                            kwargs = _start_until_kvcr_raises(
                                self,
                                backend,
                                error_type("registration failed"),
                                startup_error=StartupError,
                            )
                        self.assertIsNone(backend._runner)
                        self.assertIsNone(backend._poll_thread)
                        self.assertTrue(mappings)
                        self.assertEqual(
                            [allocation.closed for allocation in mappings],
                            [error_type is RuntimeError] * len(mappings),
                        )
                        self.assertEqual(
                            vars(kwargs["config"])["startup_timeout_seconds"], budget
                        )
                    finally:
                        for allocation in mappings:
                            allocation.close()

    @unittest.skipUnless(sys.platform == "linux", "Linux smaps policy")
    def test_private_dram_pool_excludes_thp_without_disabling_worker_thp(self):
        """A plain anonymous mmap can be THP-eligible and stall source writes.

        The KVCR pool alone must request ordinary pages; process-wide THP
        remains unchanged for model allocations.
        """
        if not (
            hasattr(mmap, "MAP_PRIVATE")
            and hasattr(mmap, "MAP_ANONYMOUS")
            and hasattr(mmap, "MADV_NOHUGEPAGE")
        ):
            self.skipTest("Pool-local MADV_NOHUGEPAGE is unavailable")
        before = Path("/proc/self/status").read_text()
        allocation = _allocate_dram_pool(2 << 20)
        try:
            address = ctypes.addressof(ctypes.c_char.from_buffer(allocation))
            mapping = []
            inside = False
            for line in Path("/proc/self/smaps").read_text().splitlines():
                if "-" in line.split(" ", 1)[0]:
                    bounds = line.split(" ", 1)[0]
                    start, end = (int(value, 16) for value in bounds.split("-"))
                    if inside:
                        break
                    inside = start <= address < end
                if inside:
                    mapping.append(line)
            self.assertTrue(mapping, "KVCR pool VMA was not found")
            self.assertIn("rw-p", mapping[0])
            flags = next(line for line in mapping if line.startswith("VmFlags:"))
            self.assertIn("nh", flags.split())
            self.assertNotIn("hg", flags.split())
            eligible = next(line for line in mapping if line.startswith("THPeligible:"))
            self.assertEqual(eligible.split()[1], "0")
            current_thp = (
                Path("/proc/self/status")
                .read_text()
                .split("THP_enabled:")[1]
                .split()[0]
            )
            previous_thp = before.split("THP_enabled:")[1].split()[0]
            self.assertEqual(current_thp, previous_thp)
        finally:
            allocation.close()

    def test_unified_radix_cache_forwards_hints_only_when_enabled(self):
        """The real URC gate binds hints only for a backend that reads them."""
        hinted = KVCRStore(
            dataclasses.replace(self.config, extra_config={"enable_remote_hint": True}),
            self.pool,
        )
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        hint = decode_kv_hints_envelope(_envelope([1]))
        salted = RadixKey(array("q", range(4)), cache_salt="tenant-a")
        plain = RadixKey(array("q", range(4)))
        for backend, enabled in ((self.backend, False), (hinted, True)):
            for wrap in (False, True):
                if wrap:
                    backend = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
                gate = _hint_gate(backend, recorder)
                with self.subTest(enabled=enabled, wrapped=wrap):
                    self.assertIs(gate.forwards_kv_hints(), enabled)
                    metadata = gate._storage_read_metadata(hint, salted, [], None)
                    if not enabled:
                        self.assertIsNone(metadata)
                        continue
                    self.assertIs(metadata["kv_hints"], hint)
                    self.assertEqual(
                        metadata["storage_key_to_event_hash"],
                        storage_key_to_event_hashes(
                            salted,
                            2,
                            [],
                            None,
                            namespace_seed=recorder.namespace_seed(None, "tenant-a"),
                        ),
                    )
                    # Unsalted keys keep router hashes; no binding is built.
                    self.assertEqual(
                        gate._storage_read_metadata(hint, plain, [], None),
                        {"kv_hints": hint},
                    )
                    self.assertIsNone(
                        gate._storage_read_metadata(None, salted, [], None)
                    )

    def test_fetch_hinted_trailing(self):
        """Without a hint, nothing is fetched and only local Mamba pages count."""
        for extra, pages in (({}, 0), ({"fetch_hinted_trailing": False}, 0)):
            with self.subTest(extra=extra):
                config = dataclasses.replace(self.config, extra_config=extra)
                backend = KVCRStore(config, _HostPool())
                backend.register_mem_host_pool_v2(_HostPool(sizes=(5,)), PoolName.MAMBA)
                backend._namespace = storage_namespace(config, backend._layouts)
                backend._runner = SimpleNamespace(
                    query=lambda keys, request_id=None: (
                        [(_QueryStatus.FETCHABLE, None)] * len(keys)
                    )
                )
                mamba = PoolTransfer(
                    PoolName.MAMBA,
                    keys=self.keys[-1:],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
                result = backend.batch_exists_v2(self.keys, [mamba])
                self.assertEqual(result.extra_pool_hit_pages, {"kv": 4, "mamba": pages})
                self.assertEqual(result.kv_hit_pages, pages)
                self.assertEqual(
                    result.restorable_prefix_pages, list(range(1, pages + 1))
                )

    def _trailing_probe(self, extra, transfers, held, local=(), evicted=(), **kw):
        """A KVCRStore whose runner fakes a peer holding ``held`` trailing pages.

        ``held`` is a set of page indices, or a {pool: indices} mapping; local
        pages answer HIT and, unless ``evicted``, arrive when fetched.
        ``reason`` is a missing page's failure; ``raise_on`` fails that fetch.
        """
        config = dataclasses.replace(self.config, extra_config=extra)
        backend = KVCRStore(config, _HostPool())
        for transfer in transfers:
            backend.register_mem_host_pool_v2(_HostPool(sizes=(5,)), transfer.name)
        backend._namespace = storage_namespace(config, backend._layouts)
        backend._router_hint = lambda *args, **kwargs: object()

        def keys_at(pages):
            return {
                backend._key(self.keys[i], str(t.name))
                for t in transfers
                for i in (pages.get(t.name, ()) if isinstance(pages, dict) else pages)
            }

        on_peer, resident = keys_at(held), keys_at(local)
        lost = keys_at(evicted)
        probe = SimpleNamespace(calls=[], released=[], keys_at=keys_at)
        done = []

        def fetch(identities, request_id=None, expected_layout=None):
            probe.calls.append((request_id, list(identities)))
            if len(probe.calls) == kw.get("raise_on"):
                raise RuntimeError("submit failed")
            done.append(
                (
                    len(probe.calls),
                    {
                        k: SimpleNamespace(
                            success=k in (on_peer | resident) - lost,
                            release_handle=k,
                            reason=kw.get("reason", "not_resident"),
                        )
                        for k in identities
                    },
                )
            )
            return len(probe.calls)

        backend._runner = SimpleNamespace(
            submit_hint=lambda hint, request_id=None: None,
            discard_hint=lambda request_id: None,
            query=lambda keys, request_id=None: [
                (
                    _QueryStatus.HIT if k in resident else _QueryStatus.FETCHABLE,
                    None,
                )
                for k in keys
            ],
            fetch=fetch,
            release=probe.released.extend,
            poll_completed=lambda: [done.pop() for _ in list(done)],
        )
        probe.lookup = lambda keys, info: backend.batch_exists_v2(keys, transfers, info)
        return probe

    def _hinted_info(self):
        return HiCacheStorageExtraInfo(extra_info={"kv_hints": object()})

    def test_hinted_trailing_pages_count_only_if_they_arrive(self):
        """With a hint, a trailing window counts only once its pages arrive."""
        mamba = PoolTransfer(
            PoolName.MAMBA, keys=self.keys[-1:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        swa = PoolTransfer(
            PoolName.SWA, keys=self.keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        small = {"local_dram_pool_pages": {"mamba": 4, "swa": 2}}
        # (extra_config, transfers, pages the peer holds, local pages, evicted
        #  local pages, fetches, boundaries, pages fetched and claimed)
        cases = (
            # The window at the end arrives: one fetch.
            ({}, [mamba], {0, 1, 2, 3}, (), (), 1, [4], {3}),
            # It does not: the pages below it are fetched next.
            ({}, [mamba], {1, 2}, (), (), 2, [2, 3], {1, 2}),
            ({}, [mamba, swa], {1, 2}, (), (), 4, [3], {1, 2}),
            ({}, [mamba], set(), (), (), 2, [], set()),
            # One pool's window missing sends every pool below.
            (
                {},
                [mamba, swa],
                {PoolName.MAMBA: {1, 3}, PoolName.SWA: {0, 1}},
                (),
                (),
                4,
                [2],
                {PoolName.MAMBA: {1, 3}, PoolName.SWA: {0, 1}},
            ),
            # The local window at the end needs nothing below it.
            ({}, [mamba], {1}, {3}, (), 1, [4], {3}),
            # A local window evicted before its fetch claimed it does not count.
            ({}, [mamba], {1}, {3}, {3}, 2, [2], {1}),
            # Half the pool: only the last two hinted pages; local ones ride
            # along so the fetch cannot evict them.
            (small, [mamba], {1, 2}, (), (), 2, [3], {2}),
            (small, [mamba], set(), {0}, (), 2, [1], {0}),
            # A window larger than half the pool is trusted, as before.
            (small, [swa], set(), (), (), 0, [1, 2, 3, 4], set()),
            ({"fetch_hinted_trailing": False}, [mamba], {1, 2}, (), (), 0, [], set()),
        )
        for (
            extra,
            transfers,
            held,
            local,
            evicted,
            fetches,
            boundaries,
            claimed,
        ) in cases:
            with self.subTest(extra=extra, pools=len(transfers), held=held):
                probe = self._trailing_probe(extra, transfers, held, local, evicted)
                info = self._hinted_info()
                result = probe.lookup(self.keys, info)
                self.assertEqual(result.restorable_prefix_pages, boundaries)
                self.assertEqual(result.kv_hit_pages, max(boundaries, default=0))
                # Each fetch under its own hint scope.
                self.assertEqual(len(probe.calls), fetches)
                self.assertEqual(len({rid for rid, _ in probe.calls}), fetches)
                self.assertEqual(sorted(probe.released), sorted(probe.keys_at(claimed)))
                # The controller's re-query of a shorter agreed prefix is not
                # probed again; a new operation's lookup is.
                probe.calls.clear()
                probe.lookup(self.keys[:-1], info)
                self.assertFalse(probe.calls)
                probe.lookup(self.keys[:-1], self._hinted_info())
                self.assertEqual(bool(probe.calls), bool(fetches))

    def test_hinted_trailing_probe_limits(self):
        """No second pull after a timeout; at most one storage batch; no leaks."""
        mamba = PoolTransfer(
            PoolName.MAMBA, keys=self.keys[-1:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        swa = PoolTransfer(
            PoolName.SWA, keys=self.keys[-2:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        # A window that timed out is not followed by a pull below it.
        probe = self._trailing_probe({}, [mamba], {1, 2}, reason="deadline")
        result = probe.lookup(self.keys, self._hinted_info())
        self.assertEqual((result.restorable_prefix_pages, len(probe.calls)), ([], 1))
        # A pool fetches at most one storage batch in all.
        with patch(f"{KVCRStore.__module__}.STORAGE_BATCH_SIZE", 2):
            probe = self._trailing_probe({}, [mamba], {1})
            result = probe.lookup(self.keys, self._hinted_info())
        self.assertEqual(result.restorable_prefix_pages, [])
        self.assertEqual(
            [ids for _, ids in probe.calls],
            [list(probe.keys_at({3})), list(probe.keys_at({2}))],
        )
        # A fetch that fails to submit still releases what earlier ones claimed.
        probe = self._trailing_probe({}, [mamba, swa], {0, 1, 2, 3}, raise_on=2)
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            probe.lookup(self.keys, self._hinted_info())
        self.assertEqual(probe.released, list(probe.calls[0][1]))

    def test_sparse_checkpoints_intersect_prefix_sets(self):
        """KV max=4 and checkpoint max=3 do not imply that boundary 2 is valid."""
        state = _HostPool(sizes=(5,), page_size=1)
        # Sidecar-specific pools (notably DSA indexer) expose page accessors,
        # not the KV anchor's kv_buffer attribute.
        del state.kv_buffer
        self.backend._runner = None
        self.backend.register_mem_host_pool_v2(state, PoolName.MAMBA)
        self.backend._namespace = storage_namespace(self.config, self.backend._layouts)
        self.backend._runner = self.transport = _CopyTransport(self.backend._layouts)
        self.backend.batch_set_v1(self.keys, torch.arange(8))
        self.backend.batch_set_v2(
            [
                PoolTransfer(
                    PoolName.MAMBA,
                    keys=[self.keys[0], self.keys[2]],
                    host_indices=torch.tensor([1, 3]),
                )
            ]
        )
        result = self.backend.batch_exists_v2(
            self.keys,
            [
                PoolTransfer(
                    PoolName.MAMBA,
                    keys=[self.keys[-1]],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
        )
        self.assertEqual(result.restorable_prefix_pages, [1, 3])
        self.assertEqual(result.kv_hit_pages, 3)

    def test_invalid_physical_pages_are_rejected_before_io(self):
        layout = describe_pool("kv", self.pool)
        for indices in ([0, 3], [1, 2], [-2, -1], [16, 17], [0]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                page_slots(layout, self.keys[:1], torch.tensor(indices))
        self.assertFalse(self.transport.storage)

    def test_completion_drain_preserves_another_callers_result(self):
        """One poll drain must not drop a concurrent backup/prefetch completion."""
        self.transport.completed = {11: {"one": True}, 12: {"two": True}}
        self.assertEqual(self.backend._wait(12), {"two": True})
        self.assertEqual(self.backend._wait(11), {"one": True})

    def test_peer_hint_validates_hashes_and_retention(self):
        """A high-bit u64 is a hash and a bool is not; false/null carry no
        retention mark, and any other no_retain skips the fetch."""
        high = (1 << 63) + 1
        info = HiCacheStorageExtraInfo(extra_info={"kv_hints": _envelope([high])})
        self.assertEqual(
            _route(info, 3, [_page(high)])["actions"][0]["payload"][
                "source_control_endpoint"
            ],
            "tcp://peer:32103",
        )
        # The default backend ignores hints even when a caller passes one.
        self.assertIsNone(self.backend._router_hint(info, [_page(high)]))
        info.extra_info["kv_hints"] = _envelope([True])
        self.assertIsNone(_route(info, 0, [_page(1)]))
        for value, kept in (
            (False, True),
            (None, True),
            (True, False),
            ("false", False),
            (0, False),
        ):
            info.extra_info["kv_hints"] = _envelope([7], no_retain=value)
            with self.subTest(no_retain=value):
                hint = _route(info, 0, [_page(7), _page(8)])
                if not kept:
                    self.assertIsNone(hint)
                    continue
                payload = hint["actions"][0]["payload"]
                self.assertEqual(payload["block_hashes"], [7])
                self.assertNotIn("no_retain", payload)

    def test_namespace_separates_model_tag_and_shard_not_replica(self):
        """Same served name, different weights: the tag keeps their pages apart."""
        layouts = self.backend._layouts
        namespace = storage_namespace(self.config, layouts)
        replica = dataclasses.replace(self.config, dp_rank=1)
        self.assertEqual(storage_namespace(replica, layouts), namespace)
        others = [
            storage_namespace(dataclasses.replace(self.config, **fields), layouts)
            for fields in (
                {"model_name": "other-model"},
                {"tp_rank": 1},
                {"extra_config": {"extra_backend_tag": "ckpt-a"}},
                {"extra_config": {"extra_backend_tag": "ckpt-b"}},
            )
        ]
        self.assertEqual(len({namespace, *others}), 5)

    def test_trailing_window_holes_do_not_become_contiguous_prefixes(self):
        self.assertEqual(resume_boundaries([False, True, True, False], trailing=2), [3])
        self.assertEqual(resume_boundaries([True, False, True], trailing=None), [1])


# KVCR's cache owner: <ns[:32]>:<ns[32:]>/<fixed cluster>/<process uuid>.
_CACHE_OWNER = re.compile(r"^([0-9a-f]{32}:[0-9a-f]{32})/0{16}/[0-9a-f]{32}$")


def _owned_store(block=17, parent=None, ownership="kvcr"):
    return BlockStored(
        block_hashes=[block],
        parent_block_hash=parent,
        token_ids=[1, 2],
        block_size=2,
        lora_id=None,
        medium=StorageMedium.CPU,
        ownership=ownership,
    )


def _owned_removal(block=17):
    return BlockRemoved(
        block_hashes=[block], medium=StorageMedium.CPU, ownership="kvcr"
    )


def _residency(keys, removed=False):
    """A native KVCR InventoryEvent for the local DRAM tier."""
    return SimpleNamespace(keys=tuple(keys), removed=removed)


class TestKVCRInventory(CustomTestCase):
    """KVCR's per-shard join of native residency and framework identities."""

    def _inventory(self, *pools):
        inventory = KVCRInventory()
        inventory.configure("ns", pools)
        return inventory

    def test_native_residency_not_submission_drives_events(self):
        inventory = self._inventory("kv", "index")
        keys = [b"page#ns#kv", b"page#ns#index"]
        framework = _owned_store(ownership=None)
        held = inventory.register({"page": framework}, keys)
        self.assertEqual(inventory.take(), [])
        inventory.update(_residency(keys[:1]))
        self.assertEqual(inventory.take(), [])
        inventory.update(_residency(keys[1:]))
        self.assertEqual(inventory.take(), [_owned_store()])
        self.assertIsNone(framework.ownership)
        inventory.release(held)
        self.assertEqual(inventory.take(), [])
        inventory.update(_residency(keys[:1], removed=True))
        self.assertEqual(inventory.take(), [_owned_removal()])
        inventory.update(_residency(keys[1:], removed=True))
        self.assertEqual(inventory._metadata, {})

    def test_trailing_pools_and_other_namespaces_do_not_gate_a_page(self):
        inventory = self._inventory("kv")
        held = inventory.register(
            {"page": _owned_store()}, [b"page#ns#kv", b"page#ns#swa", b"page#other#kv"]
        )
        inventory.update(_residency([b"page#other#kv", b"page#ns#swa", b"junk"]))
        self.assertEqual(inventory.take(), [])
        inventory.update(_residency([b"page#ns#kv"]))
        self.assertEqual(inventory.take(), [_owned_store()])
        inventory.release(held)
        inventory.update(_residency([b"page#ns#swa"], removed=True))
        self.assertEqual(inventory.take(), [])

    def test_published_page_is_removed_under_its_stored_identity(self):
        inventory = self._inventory("kv")
        inventory.register({"page": _owned_store(17)}, [b"page#ns#kv"])
        inventory.update(_residency([b"page#ns#kv"]))
        inventory.register({"page": _owned_store(18)}, [b"page#ns#kv"])
        inventory.update(_residency([b"page#ns#kv"], removed=True))
        self.assertEqual(inventory.take(), [_owned_store(17), _owned_removal(17)])

    def test_rejects_multi_page_identities_and_trailing_only_layouts(self):
        inventory = self._inventory("kv")
        two_pages = _owned_store()
        two_pages.block_hashes = [1, 2]
        with self.assertRaisesRegex(ValueError, "one store payload per page"):
            inventory.register({"page": two_pages}, [b"page#ns#kv"])
        with self.assertRaisesRegex(ValueError, "ALL_PAGES pool"):
            KVCRInventory().configure("ns", [])

    def test_wire_coalescing_cannot_change_inventory_removal_identity(self):
        inventory = self._inventory("kv")
        keys = [b"first#ns#kv", b"second#ns#kv"]
        held = inventory.register(
            {"first": _owned_store(17), "second": _owned_store(18, parent=17)}, keys
        )
        inventory.update(_residency(keys))
        inventory.release(held)
        reducer = StorageEventReducer(1)
        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        for event in reducer.update({}, local_shard=0, local_events=inventory.take()):
            recorder.enqueue(event)
        self.assertEqual(recorder.take()[0].block_hashes, [17, 18])
        inventory.update(_residency(keys[:1], removed=True))
        removals = reducer.update({}, local_shard=0, local_events=inventory.take())
        self.assertEqual([event.block_hashes for event in removals], [[17]])


class _Residency(_CopyTransport):
    """Native KVCR stand-in that reports LOCAL_G2 residency to the sink."""

    def __init__(self, layouts, sink):
        super().__init__(layouts)
        self.sink, self.fail = sink, set()

    def _report(self, keys, removed, tier="DRAM"):
        self.sink(
            SimpleNamespace(
                keys=tuple(keys), tier=SimpleNamespace(value=tier), removed=removed
            )
        )

    def deposit(self, blocks):
        kept = {k: v for k, v in blocks.items() if k not in self.fail}
        handle = super().deposit(kept)
        self.completed[handle].update(
            {k: SimpleNamespace(success=False) for k in self.fail if k in blocks}
        )
        # KVCR publishes committed residency before it completes the deposit.
        self._report(kept, removed=False)
        self._report(kept, removed=False, tier="G3")
        return handle

    def evict(self, keys):
        for key in keys:
            self.storage.pop(key)
        self._report(keys, removed=True)

    def close(self):
        pass


class TestKVCRInventoryPublication(CustomTestCase):
    """KVCR DRAM residency reaches a KV-aware router the way Dynamo reads it."""

    HOST = "10.1.2.3"

    def setUp(self):
        self.config = _config()
        self.enterContext(get_parallel().override(dp_rank=None, nnodes=1))
        self.enterContext(patch.object(KVCRStore, "_reserve_ports"))
        self.enterContext(patch.dict("sys.modules", _fake_kvcr_modules()))
        self.pool = _HostPool()
        self.keys = [f"{i + 1:064x}" for i in range(4)]

    def _extra(self, **overrides):
        return {
            "enable_remote_hint": True,
            "publish_inventory": True,
            "control_advertise_host": self.HOST,
            "control_port": 29017,
            **overrides,
        }

    def _backend(self, config=None, **overrides):
        config = config or dataclasses.replace(
            self.config, extra_config=self._extra(**overrides)
        )
        backend = KVCRStore(config, self.pool)
        self.addCleanup(backend.close)
        return backend

    def _running(self, backend):
        """Emulate _start's namespace and inventory wiring with a fake runner."""
        backend._namespace = storage_namespace(backend.config, backend._layouts)
        backend._inventory.configure(backend._namespace, ["kv"])
        backend._runner = _Residency(backend._layouts, backend._record_inventory)
        return backend._runner

    def _metadata(self, pages, *, parent=None):
        events = {}
        for index, page in enumerate(pages):
            events[page] = BlockStored(
                block_hashes=[100 + index],
                parent_block_hash=parent if index == 0 else 99 + index,
                token_ids=[index, index],
                block_size=2,
                lora_id=None,
                medium=StorageMedium.GPU,
            )
        return events

    def _write(self, backend, keys, metadata):
        return backend.batch_set_v1(
            keys,
            torch.arange(len(keys) * 2, dtype=torch.int64),
            HiCacheStorageExtraInfo(extra_info={"kv_event_metadata": metadata}),
        )

    def test_hint_source_uses_backend_resolved_address_without_starting_io(self):
        """Independent DP replicas must not advertise the same source address."""
        config = _config(
            tp_size=2,
            extra_config={
                "enable_remote_hint": True,
                "control_advertise_host": "192.0.2.7",
                "control_port": 29017,
            },
        )
        # Replica 2 of a TP2 deployment: without attention DP, HiCache hands
        # every replica dp_rank=0, so the store reads its own.
        with get_parallel().override(dp_rank=2):
            backend = self._backend(config)
        source = backend.get_kv_hint_source()
        self.assertEqual(
            source,
            {
                "dp_rank": 2,
                "capabilities": ["router_hint"],
                "source_control_endpoint": "tcp://192.0.2.7:29021",
            },
        )
        host, port = control_address(backend.config, backend._extra)
        self.assertEqual(source["source_control_endpoint"], f"tcp://{host}:{port}")
        self.assertIsNone(backend._runner)
        # No router source without remote hints, an explicit advertised host
        # (the default is loopback), or on any but the replica's first shard.
        backend._remote_hint = False
        self.assertIsNone(backend.get_kv_hint_source())
        backend._remote_hint = True
        backend._extra.pop("control_advertise_host")
        self.assertIsNone(backend.get_kv_hint_source())
        backend._extra["control_advertise_host"] = "worker-a"
        backend._offset = 1
        self.assertIsNone(backend.get_kv_hint_source())

    def test_inventory_requires_a_routable_hint_source(self):
        for extra in (
            {"publish_inventory": True},
            {"publish_inventory": True, "control_advertise_host": self.HOST},
            {"publish_inventory": True, "enable_remote_hint": True},
        ):
            config = dataclasses.replace(self.config, extra_config=extra)
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, "publish_inventory requires"),
            ):
                KVCRStore(config, self.pool)
        # Dynamo's state agent subscribes from another host.
        for host in ("127.0.0.1", "127.1", "localhost"):
            with (
                self.subTest(host=host),
                self.assertRaisesRegex(ValueError, "must not be loopback"),
            ):
                self._backend(control_advertise_host=host)
            # Loopback stays valid for hints alone.
            self.assertTrue(
                self._backend(
                    control_advertise_host=host, publish_inventory=False
                ).get_kv_hint_source()
            )

    def test_rejects_replica_dp_combined_with_attention_dp(self):
        """Replicas would share attention-DP ranks and control ports."""
        config = dataclasses.replace(self.config, dp_rank=1, extra_config={})
        with (
            patch(f"{_STORE}.is_dp_attention_enabled", return_value=True),
            get_parallel().override(dp_size=2),
            self.assertRaisesRegex(ValueError, "replica DP"),
        ):
            KVCRStore(config, self.pool)
        with (
            patch(f"{_STORE}.is_dp_attention_enabled", return_value=True),
            get_parallel().override(dp_size=1),
        ):
            self.assertEqual(self._backend(config).config.dp_rank, 1)

    def test_routable_host_rejects_every_loopback_form(self):
        for host in ("10.0.0.1", "worker-a", "[2001:db8::1]"):
            with self.subTest(host=host):
                require_routable_host(host)
        for host in (
            "127.0.0.1",
            "127.1",
            "2130706433",
            "localhost.",
            "0.0.0.0",
            "[::1]",
            "[::]",
            "[::ffff:127.0.0.1]",
            "*",
        ):
            with self.subTest(host=host), self.assertRaises(ValueError):
                require_routable_host(host)

    def test_cache_owner_is_canonical_engine_lifetime_and_inventory_only(self):
        first, second = self._backend(), self._backend()
        sources = [first.get_kv_hint_source(), second.get_kv_hint_source()]
        for source in sources:
            self.assertEqual(source["capabilities"], ["router_hint", "kvcr_inventory"])
            self.assertRegex(source["cache_owner_id"], _CACHE_OWNER)
        owners = [source["cache_owner_id"] for source in sources]
        # Same model and shard: one indexer domain, the storage namespace.
        namespace = storage_namespace(first.config, first._layouts)
        self.assertEqual(
            {owner.split("/", 1)[0] for owner in owners},
            {f"{namespace[:32]}:{namespace[32:]}"},
        )
        # A new incarnation per engine process, fixed for its lifetime.
        self.assertNotEqual(owners[0], owners[1])
        self.assertEqual(first.get_kv_hint_source()["cache_owner_id"], owners[0])
        self.assertNotIn(
            "cache_owner_id",
            self._backend(publish_inventory=False).get_kv_hint_source(),
        )
        # The advertised domain names exactly the pools it serves.
        with self.assertRaisesRegex(ValueError, "before discovery"):
            first.register_mem_host_pool_v2(_HostPool(), PoolName.MAMBA)

    def test_native_dram_residency_drives_owned_events(self):
        backend = self._backend()
        transport = self._running(backend)
        first, second = self.keys[:2]
        metadata = self._metadata([first])
        self.assertEqual(self._write(backend, [first, second], metadata), [True] * 2)
        self.assertEqual(backend.pending_kv_events(), 1)
        (stored,) = backend.take_kv_events()
        self.assertEqual(backend.take_kv_events(), [])
        # Identity from the framework, owner and medium from KVCR.
        self.assertEqual(stored.block_hashes, [100])
        self.assertEqual(stored.token_ids, [0, 0])
        self.assertEqual((stored.ownership, stored.medium), ("kvcr", "CPU_PINNED"))
        self.assertIsNone(metadata[first].ownership)
        # A resident page keeps its identity after the IO; the page without
        # metadata is resident but never advertised.
        self.assertEqual(set(backend._inventory._metadata), {first})
        transport.evict([block_key(first, backend._namespace, "kv")])
        (removed,) = backend.take_kv_events()
        self.assertEqual(
            removed,
            BlockRemoved(block_hashes=[100], medium="CPU_PINNED", ownership="kvcr"),
        )
        self.assertEqual(backend._inventory._metadata, {})

    def test_failed_or_unannotated_io_advertises_nothing(self):
        backend = self._backend()
        transport = self._running(backend)
        transport.fail = {block_key(self.keys[0], backend._namespace, "kv")}
        self.assertEqual(
            self._write(backend, self.keys[:1], self._metadata(self.keys[:1])),
            [False],
        )
        self.assertEqual(backend.take_kv_events(), [])
        self.assertEqual(backend._inventory._metadata, {})
        # Writes without metadata (e.g. decode offload) are stored, not advertised.
        transport.fail = set()
        self.assertEqual(
            backend.batch_set_v1(
                self.keys[:1], torch.arange(2, dtype=torch.int64), None
            ),
            [True],
        )
        self.assertEqual(backend.take_kv_events(), [])
        # A non-publishing backend never receives or keeps residency.
        quiet = self._backend(publish_inventory=False)
        self.assertEqual(
            (quiet.publishes_kv_events, quiet.pending_kv_events()), (False, 0)
        )
        self.assertEqual(quiet.take_kv_events(), [])

    def test_start_binds_control_and_inventory_only_when_enabled(self):
        """Peers fetch through the unauthenticated control endpoint, so a
        local-only store neither binds nor serves one."""
        for hinted, publish in ((True, True), (True, False), (False, False)):
            with self.subTest(enable_remote_hint=hinted, publish_inventory=publish):
                backend = self._backend(
                    enable_remote_hint=hinted,
                    publish_inventory=publish,
                    local_dram_bytes=128,
                )
                channels = []

                def channel(created=channels, **kwargs):
                    created.append(kwargs)
                    return _FakeChannel(**kwargs)

                kwargs = _start_until_kvcr_raises(
                    self,
                    backend,
                    RuntimeError("stop after construction"),
                    channel=channel,
                )
                bindings = vars(kwargs["bindings"])
                self.assertEqual(len(channels), int(hinted))
                self.assertIs(bindings["framework_control"] is not None, hinted)
                if not publish:
                    self.assertIsNone(bindings["inventory_sink"])
                    continue
                self.assertEqual(bindings["inventory_sink"], backend._record_inventory)
                self.assertEqual(backend._inventory.namespace, backend._namespace)
                self.assertEqual(backend._inventory.required_pools, {"kv"})

    def test_unified_radix_cache_publishes_only_for_inventory(self):
        for publish in (True, False):
            with self.subTest(publish=publish):
                backend = self._backend(publish_inventory=publish)
                recorder = KVCacheEventRecorder(enabled=False, page_size=2)
                cache = _hint_gate(backend, recorder)
                self.assertIs(cache.storage_kv_events_enabled, publish)
                (source,) = cache.storage_kv_hint_sources()
                self.assertEqual(source, backend.get_kv_hint_source())
                self.assertIs("kvcr_inventory" in source["capabilities"], publish)
        local = self._backend(enable_remote_hint=False, publish_inventory=False)
        recorder = KVCacheEventRecorder(enabled=False, page_size=2)
        self.assertEqual(_hint_gate(local, recorder).storage_kv_hint_sources(), [])

    def test_failure_injector_delegates_inventory_hooks(self):
        backend = self._backend()
        wrapped = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
        self.assertIs(wrapped.publishes_kv_events, True)
        self.assertEqual(wrapped.get_kv_hint_source(), backend.get_kv_hint_source())
        self.assertIs(wrapped.requires_rank_local_backup, True)
        self.assertIs(wrapped.rank_keyed_mha_drafts, True)

    def test_init_info_and_wire_events_report_owned_residency(self):
        """The startup metadata and raw events an external state agent reads."""
        from sglang.srt.managers.scheduler_components import kv_events_publisher

        backend = self._backend()
        cache = SimpleNamespace(
            storage_kv_events_enabled=True,
            cache_controller=SimpleNamespace(storage_backend=backend),
        )
        cache.storage_kv_hint_sources = functools.partial(
            BasePrefixCache.storage_kv_hint_sources, cache
        )
        port = get_free_port()
        config = json.dumps(
            {
                "publisher": "zmq",
                "endpoint": f"tcp://*:{port}",
                "topic": "kv",
                "format": "dynamo",
            }
        )
        parallel = SimpleNamespace(
            pp_rank=0,
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            dp_rank=0,
        )
        with (
            patch.object(kv_events_publisher, "get_parallel", return_value=parallel),
            patch(
                "sglang.srt.disaggregation.kv_events.get_parallel",
                return_value=parallel,
            ),
        ):
            component = kv_events_publisher.SchedulerKvEventsPublisher(
                kv_events_config=config,
                tree_cache=cache,
                send_metrics_from_scheduler=None,
                get_max_running_requests=lambda: 1,
                max_total_num_tokens=1,
                get_stats=lambda: None,
            )
        publisher = component.kv_event_publisher
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher.shutdown)
        # As Scheduler.get_init_info reports it (page size 2, DCP 1).
        info = {
            "kv_hint_sources": cache.storage_kv_hint_sources(),
            "kv_event_sources": component.local_kv_event_sources(2),
        }
        (hint,) = info["kv_hint_sources"]
        owner = hint["cache_owner_id"]
        self.assertRegex(owner, _CACHE_OWNER)
        self.assertEqual(
            hint,
            {
                "dp_rank": 0,
                "capabilities": ["router_hint", "kvcr_inventory"],
                "source_control_endpoint": f"tcp://{self.HOST}:29017",
                "cache_owner_id": owner,
            },
        )
        topic = f"kv/owner/{hashlib.sha256(owner.encode()).hexdigest()}"
        self.assertEqual(
            info["kv_event_sources"],
            [
                {
                    "dp_rank": 0,
                    "endpoint": f"tcp://{self.HOST}:{port}",
                    "topic": topic,
                    "block_size": 2,
                    "format": "dynamo",
                }
            ],
        )

        # The events of one store and one eviction, through the real reducer
        # and the publisher's wire: [topic, u64 BE seq, [ts, events, dp_rank]].
        transport = self._running(backend)
        reducer = StorageEventReducer(backend.kv_event_shard_count)

        def drain():
            return reducer.update(
                {},
                local_shard=backend.kv_event_shard,
                local_events=backend.take_kv_events(),
            )

        self._write(backend, self.keys[:1], self._metadata(self.keys[:1]))
        events = drain()
        transport.evict([block_key(self.keys[0], backend._namespace, "kv")])
        events += drain()
        with zmq.Context() as context, context.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt_string(zmq.SUBSCRIBE, topic)
            subscriber.connect(f"tcp://127.0.0.1:{port}")
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                publisher.publish(KVEventBatch(ts=1.0, events=events))
                if subscriber.poll(100):
                    frames = subscriber.recv_multipart()
                    break
            else:
                self.fail("No event received from the advertised raw source")
        self.assertEqual(len(frames), 3)
        self.assertEqual(frames[0], topic.encode())
        self.assertEqual(len(frames[1]), 8)
        ts, wire_events, dp_rank = msgspec.msgpack.decode(frames[2])
        self.assertEqual(dp_rank, 0)
        self.assertEqual(
            [event["type"] for event in wire_events], ["BlockStored", "BlockRemoved"]
        )
        for event in wire_events:
            self.assertEqual(
                (event["ownership"], event["medium"]), ("kvcr", "CPU_PINNED")
            )
            self.assertTrue(all(type(h) is int for h in event["block_hashes"]))
        self.assertEqual(len(wire_events[0]["token_ids"]), wire_events[0]["block_size"])


class _FakeChannel:
    """ZmqPeerControlChannel stand-in: records its addresses and listener."""

    def __init__(self, bind_host, bind_port, advertise_host):
        self.bind = (bind_host, bind_port)
        self.endpoint = f"tcp://{advertise_host}:{bind_port}"
        self.adopted = None

    def adopt_listener(self, listener_fd):
        self.adopted = socket.socket(fileno=listener_fd)

    def close(self):
        if self.adopted is not None:
            self.adopted.close()


class _FakeKVCR(_CopyTransport):
    """KVCR stand-in whose completions only the store's poll thread drains."""

    def __init__(self, *, config, bindings, backend_configs):
        regions = backend_configs.framework_regions
        super().__init__(
            {
                "regions": SimpleNamespace(
                    components=[
                        SimpleNamespace(
                            name=r.label, address=r.addr, size=r.size, stride=r.stride
                        )
                        for r in regions
                    ]
                )
            }
        )
        self.config, self.bindings = config, bindings
        self.backend_configs = backend_configs
        self.held, self.polls, self.closed, self.fail = {}, 0, 0, False
        # KVCR keeps interval stats only with both set, and applies the metrics
        # its progress thread records at the next poll_completed.
        factory = bindings.stats_factory if config.enable_telemetry else None
        self.stats = factory() if factory else None
        self.unapplied = 0

    def _complete(self, result):
        self.next_handle += 1
        self.held[self.next_handle] = result
        self.unapplied += len(result)
        return self.next_handle

    def get_stats(self):
        stats, self.stats = self.stats, self.bindings.stats_factory()
        return stats

    def poll_completed(self):
        if self.stats is not None and self.unapplied:
            self.stats.increase_counter("blocks", self.unapplied)
            self.unapplied = 0
        if threading.current_thread().name != "kvcr-storage-completions":
            return []
        self.polls += 1
        if self.fail:
            raise RuntimeError("progress failed")
        done, self.held = list(self.held.items()), {}
        return done

    def close(self):
        self.closed += 1
        if self.bindings.framework_control is not None:
            self.bindings.framework_control.close()


def _fake_kvcr_modules():
    kvcr = types.ModuleType("kvcr")
    kvcr.KVCR, kvcr.KVCRBindings = _FakeKVCR, SimpleNamespace
    kvcr.ZmqPeerControlChannel = _FakeChannel
    config = types.ModuleType("kvcr.config")
    config.KVCRBackendConfigs = config.KVCRConfig = SimpleNamespace
    config.LocalDramOptions = SimpleNamespace
    kvcr_types = types.ModuleType("kvcr.types")
    kvcr_types.MemoryRef, kvcr_types.QueryStatus = _MemoryRef, _QueryStatus
    kvcr_types.RegionDescriptor = SimpleNamespace
    kvcr_types.KVCRStartupError = type("KVCRStartupError", (Exception,), {})
    kvcr_types.TransferError = type("TransferError", (Exception,), {})
    return {"kvcr": kvcr, "kvcr.config": config, "kvcr.types": kvcr_types}


def _hint_payload(transport, request_id):
    return transport.hints[request_id]["actions"][0]["payload"]


class TestSharedReplicatedKV(CustomTestCase):
    """share_replicated_kv: one copy of rank-replicated pools, on the writer."""

    def setUp(self):
        self.enterContext(get_parallel().override(dp_rank=None, nnodes=1))
        self.enterContext(patch.object(KVCRStore, "_reserve_ports"))
        self.enterContext(patch.dict("sys.modules", _fake_kvcr_modules()))
        # Distinct router hashes (the leading 16 hex digits) per page.
        self.keys = [f"{i + 1:016x}" * 4 for i in range(4)]

    def _config(self, tp_rank, tp_size=2, **extra):
        return _config(
            tp_rank=tp_rank,
            tp_size=tp_size,
            is_mla_model=True,
            model_name="mla-test",
            extra_config={
                "share_replicated_kv": True,
                "local_dram_bytes": 256,
                **extra,
            },
        )

    def _store(self, tp_rank, pool=None, **extra):
        store = KVCRStore(self._config(tp_rank, **extra), pool or _HostPool())
        self.addCleanup(store.close)
        return store

    def _ready(self, store, transport):
        store._namespace, store._shared_namespace = store._namespaces()
        store._runner = transport
        return transport

    def _pair(self, *, replica_pools=(), **extra):
        writer, replica = self._store(0, **extra), self._store(1, **extra)
        for name, pool in replica_pools:
            replica.register_mem_host_pool_v2(pool, name)
        source = self._ready(writer, _CopyTransport(writer._layouts))
        peers = {replica._writer_endpoint: source.storage}
        reader = self._ready(replica, _StrictPeerTransport(replica._layouts, peers))
        return writer, replica, source, reader

    def test_sharing_is_opt_in_and_needs_one_node_without_cp(self):
        with self.assertLogs(_STORE, "WARNING") as logs:
            store = KVCRStore(
                dataclasses.replace(self._config(1), extra_config={}), _HostPool()
            )
        self.assertIn("2 copies per page", logs.output[0])
        self.assertIn("share_replicated_kv is off", logs.output[0])
        self.assertFalse(store._shared)
        self.assertTrue(store.requires_rank_local_backup)
        self.assertEqual(store.kv_event_shard_count, 2)
        # The store reads attention TP/CP placement and node count from the
        # runtime topology; a stub keeps it free of the topology validator.
        cp = dataclasses.replace(self._config(1), tp_size=4, attn_cp_size=2)
        for reason, config, topology in (
            ("--nnodes > 1", self._config(1), {"nnodes": 2}),
            ("attention CP > 1", cp, {"attn_tp_rank": 1, "attn_tp_size": 2}),
        ):
            parallel = SimpleNamespace(
                **{"dp_rank": None, "dp_size": 1, "nnodes": 1, **topology}
            )
            with (
                self.subTest(reason=reason),
                patch(
                    f"{_STORE}.get_parallel",
                    return_value=parallel,
                ),
                self.assertLogs(_STORE, "WARNING") as logs,
            ):
                self.assertFalse(KVCRStore(config, _HostPool())._shared)
            self.assertIn(reason, logs.output[0])
        # Nothing to share: rank-sharded KV, or a single attention rank.
        for config in (
            dataclasses.replace(self._config(1), is_mla_model=False),
            self._config(0, tp_size=1),
        ):
            self.assertFalse(KVCRStore(config, _HostPool())._shared)

    def test_shared_store_elects_the_writer_shard(self):
        writer, replica = self._store(0), self._store(1)
        for store, is_writer in ((writer, True), (replica, False)):
            self.assertTrue(store._shared)
            self.assertFalse(store.requires_rank_local_backup)
            self.assertEqual(store._writer, is_writer)
            # The writer's own pages are the replica's only published shard.
            self.assertEqual(store.kv_event_shard_count, 1)
            self.assertEqual(store._source_offset, 0)
            # Its control endpoint lets siblings reach the writer.
            self.assertEqual(store._idle_poll_max, 0.02)
        self.assertIsNone(writer._writer_endpoint)
        self.assertEqual(replica._writer_endpoint, "tcp://127.0.0.1:32100")
        # Siblings dial the control endpoint, which KVCR 0.2.0 binds on IPv4.
        with self.assertRaisesRegex(ValueError, "control_advertise_host"):
            KVCRStore(self._config(1, control_advertise_host="fd00::1"), _HostPool())
        # The controller elects the same writer and skips the replica's backup.
        controller = object.__new__(HiCacheController)
        for store, skipped in ((writer, False), (replica, True)):
            controller.storage_config = store.config
            controller.storage_backend = store
            self.assertEqual(controller.backup_skip, skipped)

    def test_shared_pools_use_the_writers_namespace(self):
        writer, replica = self._store(0), self._store(1)
        mamba = PoolName.MAMBA
        for store in (writer, replica):
            store.register_mem_host_pool_v2(_HostPool(sizes=(5,)), mamba)
            store._namespace, store._shared_namespace = store._namespaces()
        self.assertEqual(writer._namespace, writer._shared_namespace)
        self.assertEqual(replica._shared_namespace, writer._namespace)
        self.assertNotEqual(replica._namespace, writer._namespace)
        key = self.keys[0]
        self.assertEqual(replica._key(key, "kv"), writer._key(key, "kv"))
        self.assertNotEqual(replica._key(key, "mamba"), writer._key(key, "mamba"))
        # A store that keeps every rank's copy never pairs with a shared one.
        unshared = KVCRStore(
            dataclasses.replace(self._config(0), extra_config={}), _HostPool()
        )
        unshared.register_mem_host_pool_v2(_HostPool(sizes=(5,)), mamba)
        self.assertNotEqual(unshared._namespaces()[0], writer._namespace)

    def test_replica_restores_shared_pools_from_the_writer(self):
        writer, replica, source, reader = self._pair()
        for part, buffer in enumerate(writer.mem_pool_host.buffers):
            buffer[:2].fill_(40 + part)
        self.assertEqual(
            writer.batch_set_v1(self.keys[:2], torch.arange(4)), [True] * 2
        )
        hints = []
        submit = reader.submit_hint
        reader.submit_hint = lambda hint, request_id=None: (
            hints.append(hint),
            submit(hint, request_id),
        )
        self.assertEqual(
            replica.batch_get_v1(self.keys[:2], torch.arange(8, 12)), [True] * 2
        )
        for part, buffer in enumerate(replica.mem_pool_host.buffers):
            self.assertTrue(torch.all(buffer[4:6] == 40 + part))
        payload = hints[0].actions[0].payload
        self.assertEqual(payload["source_control_endpoint"], "tcp://127.0.0.1:32100")
        # KVCR rejects any other container type for block_hashes.
        self.assertIs(type(payload["block_hashes"]), list)
        self.assertEqual(
            payload["block_hashes"], [int(key[:16], 16) for key in self.keys[:2]]
        )
        self.assertEqual(reader.hints, {})
        # The writer reads its own DRAM and never names itself as a source.
        self.assertEqual(
            writer.batch_get_v1(self.keys[:2], torch.arange(12, 16)), [True] * 2
        )
        self.assertEqual(source.hints, {})

    def test_replica_lookup_defers_shared_pools_to_the_writer(self):
        _, replica, _, reader = self._pair(
            replica_pools=[(PoolName.MAMBA, _HostPool(sizes=(5,)))]
        )
        queries = []
        query = reader.query
        reader.query = lambda keys, request_id=None: (
            queries.append((list(keys), request_id)) or query(keys, request_id)
        )
        # KV alone: the writer's answer decides, so nothing is asked here.
        self.assertEqual(replica.batch_exists(self.keys), 4)
        self.assertEqual(queries, [])
        # Its own (rank-sharded) Mamba checkpoints come from local DRAM.
        mamba = PoolTransfer(
            PoolName.MAMBA, keys=self.keys[-1:], hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        replica.batch_set_v2(
            [
                PoolTransfer(
                    PoolName.MAMBA, keys=self.keys[1:2], host_indices=torch.arange(2)
                )
            ]
        )
        result = replica.batch_exists_v2(self.keys, [mamba])
        self.assertEqual(result.extra_pool_hit_pages, {"kv": 4, "mamba": 2})
        self.assertEqual(result.restorable_prefix_pages, [2])
        self.assertEqual(
            queries,
            [([replica._key(key, "mamba") for key in self.keys], None)],
        )

    def test_replica_reads_hinted_pages_remotely_then_from_its_writer(self):
        extra = {"enable_remote_hint": True, "control_advertise_host": "10.0.0.9"}
        writer, replica, source, reader = self._pair(**extra)
        remote = self._store(0, **extra)
        remote_source = self._ready(remote, _CopyTransport(remote._layouts))
        reader.peers["tcp://peer:32100"] = remote_source.storage
        # The remote replica holds page 0, this replica's writer page 1.
        for store, key in ((remote, self.keys[0]), (writer, self.keys[1])):
            store.mem_pool_host.buffers[0][0].fill_(7)
            self.assertEqual(store.batch_set_v1([key], torch.arange(2)), [True])
        # Advertised at the source replica's first shard.
        envelope = _envelope(int(k[:16], 16) for k in self.keys[:2])
        info = HiCacheStorageExtraInfo(extra_info={"kv_hints": envelope})
        self.assertEqual(
            replica.batch_get_v1(self.keys[:3], torch.arange(6), info),
            [True, True, False],
        )
        ids = [replica._key(key, "kv") for key in self.keys[:3]]
        # This replica's writer first, as the writer reads its own DRAM first;
        # then its misses from the remote writer, which the hint names only
        # for page 0 (page 2 goes nowhere and misses).
        self.assertEqual(reader.reads, [tuple(ids), (ids[0], ids[2])])
        self.assertTrue(torch.all(replica.mem_pool_host.buffers[0][:2] == 7))

    def _draft_replica(self, **extra):
        mha = patch(
            f"{_STORE}.MHATokenToKVPoolHost",
            _HostPool,
        )
        with mha:
            replica = self._store(1, **extra)
            replica.register_mem_host_pool_v2(_HostPool(sizes=(6,)), PoolName.DRAFT)
        return replica

    def test_replica_hints_its_own_pools_at_its_own_shard(self):
        """An MHA draft is per rank: rank 1 reads it from the peer's rank 1."""
        extra = {"enable_remote_hint": True, "control_advertise_host": "10.0.0.9"}
        replica = self._draft_replica(**extra)
        reader = self._ready(replica, _StrictPeerTransport(replica._layouts, {}))
        draft = replica._key(self.keys[0], "draft")
        reader.peers["tcp://peer:32101"] = {draft: {"draft_0": bytes(6)}}
        envelope = _envelope([int(self.keys[0][:16], 16)])
        info = HiCacheStorageExtraInfo(extra_info={"kv_hints": envelope})
        result = replica.batch_exists_v2(
            self.keys[:1], [PoolTransfer(PoolName.DRAFT)], info
        )
        self.assertEqual(result.extra_pool_hit_pages, {"kv": 1, "draft": 1})
        transfers = [
            PoolTransfer(
                PoolName.DRAFT, keys=self.keys[:1], host_indices=torch.arange(2)
            )
        ]
        self.assertEqual(replica.batch_get_v2(transfers, info), {"draft": [True]})
        self.assertEqual(reader.reads, [(draft,)])

    def test_published_shared_store_rejects_an_mha_draft(self):
        # Only the writer's residency is published; it cannot vouch for the
        # other ranks' own draft pages.
        extra = {
            "enable_remote_hint": True,
            "publish_inventory": True,
            "control_advertise_host": "10.0.0.9",
        }
        with self.assertRaisesRegex(ValueError, "MHA draft pool"):
            self._draft_replica(**extra)

    def test_replica_never_backs_up_a_shared_pool(self):
        _, replica, _, reader = self._pair()
        with self.assertRaisesRegex(ValueError, "Only the writer shard"):
            replica.batch_set_v1(self.keys[:1], torch.arange(2))
        self.assertEqual(reader.storage, {})

    def test_mha_draft_pools_stay_rank_local(self):
        controller = object.__new__(HybridCacheController)
        controller.storage_backend_type = "dynamic"
        controller.storage_config = SimpleNamespace(is_storage_writer=False)
        draft = PoolTransfer(PoolName.DRAFT)
        replica = self._draft_replica()
        self.assertTrue(replica._shares("kv"))
        self.assertFalse(replica._shares("draft"))
        # HiCache backs it up on every rank, keyed by rank, here too.
        controller.storage_backend = replica
        with patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller."
            "MHATokenToKVPoolHost",
            _HostPool,
        ):
            controller.mem_pool_host = SimpleNamespace(
                entry_map={
                    PoolName.DRAFT: SimpleNamespace(host_pool=_HostPool()),
                }
            )
            self.assertTrue(controller.should_backup(draft))
            controller.storage_backend = SimpleNamespace(
                requires_rank_local_backup=False, rank_keyed_mha_drafts=False
            )
            self.assertFalse(controller.should_backup(draft))

    def _started(self, store):
        store._start()
        return store._runner

    def test_start_gives_a_replica_no_shared_dram(self):
        writer, replica = self._store(0), self._store(1)
        kv_parts = ["kv_0", "kv_1"]
        runner = self._started(writer)
        self.assertEqual(
            [name for name, _, _ in runner.backend_configs.local_dram.pools], kv_parts
        )
        runner = self._started(replica)
        # Restores still land in every registered pool.
        self.assertEqual(
            [r.label for r in runner.backend_configs.framework_regions], kv_parts
        )
        self.assertIsNone(runner.backend_configs.local_dram)
        self.assertEqual(replica._maps, [])
        channel = runner.bindings.framework_control
        # Only this replica dials it: bound and advertised on loopback.
        self.assertEqual(channel.bind, ("127.0.0.1", 32101))
        self.assertEqual(channel.endpoint, "tcp://127.0.0.1:32101")
        self.assertEqual(replica.batch_exists(self.keys), 4)

    def test_start_keeps_one_shared_page_beside_rank_local_pools(self):
        # KVCR's DRAM pools must match its pool layouts.
        replica = self._store(1)
        replica.register_mem_host_pool_v2(_HostPool(sizes=(5,)), PoolName.MAMBA)
        pages = replica._pool_pages()
        runner = self._started(replica)
        pools = {
            name: length for name, _, length in runner.backend_configs.local_dram.pools
        }
        self.assertEqual(list(pools), [name for name, _ in runner.config.pool_layouts])
        self.assertEqual(pools["kv_0"], 8)
        self.assertEqual(pools["kv_1"], 3)
        self.assertEqual(pools["mamba_0"], pages["mamba"] * 5)

    def test_shared_deadlines_stay_per_rank(self):
        # 128 pages of 1 MiB at 250 MB/s: 537 ms. A writer's fan-in would
        # stretch a dead peer's stall by TP, so it does not scale them.
        pool = _HostPool(sizes=(1 << 20,))
        writer = self._store(0, pool)
        unshared = KVCRStore(
            dataclasses.replace(self._config(0), extra_config={}), pool
        )
        with patch(f"{_STORE}._MIN_OPERATION_TIMEOUT_MS", 1):
            self.assertEqual(unshared._timeouts(), (537, 30000))
            self.assertEqual(writer._timeouts(), (537, 30000))


class TestPortReservation(CustomTestCase):
    """Taken listen ports fail the attach, before the worker reports ready."""

    def setUp(self):
        self.enterContext(get_parallel().override(dp_rank=None, nnodes=1))
        self.enterContext(patch.dict("sys.modules", _fake_kvcr_modules()))

    def _store(self, **extra):
        control = find_available_port(36100)
        nixl = find_available_port(control + 1500)
        config = _config(
            extra_config={
                "control_port": control,
                "nixl_listen_port": nixl,
                "control_host": "127.0.0.1",
                "local_dram_bytes": 256,
                **extra,
            },
        )
        store = KVCRStore(config, _HostPool())
        self.addCleanup(store.close)
        return store, control, nixl

    def _fails_fatally(self, attach):
        # Fatal: one rank failing a runtime attach would strand the others
        # in its collectives.
        with (
            patch(f"{_STORE}.os._exit", side_effect=SystemExit) as exit_,
            self.assertRaises(SystemExit),
            self.assertLogs(_STORE, "CRITICAL"),
        ):
            attach()
        exit_.assert_called_once_with(1)

    def _bindable(self, port, host=""):
        with socket.socket() as probe:
            try:
                probe.bind((host, port))
            except OSError:
                return False
            return True

    def test_taken_ports_fail_the_attach(self):
        for which in ("control", "nixl"):
            with self.subTest(which=which):
                store, control, nixl = self._store(enable_remote_hint=True)
                with socket.create_server(
                    (
                        "127.0.0.1" if which == "control" else "",
                        control if which == "control" else nixl,
                    )
                ):
                    self._fails_fatally(store.on_host_pools_registered)
                self.assertIsNone(store._listener)
                self.assertIsNone(store._nixl_hold)

    def test_reserved_ports_pass_to_kvcr_and_close_with_the_store(self):
        store, control, nixl = self._store(enable_remote_hint=True)
        store.on_host_pools_registered()
        # Held until KVCR binds them.
        self.assertFalse(self._bindable(control, "127.0.0.1"))
        self.assertFalse(self._bindable(nixl))
        store._start()
        channel = store._runner.bindings.framework_control
        self.assertIsNotNone(channel.adopted)
        self.assertIsNone(store._listener)
        self.assertIsNone(store._nixl_hold)
        self.assertTrue(self._bindable(nixl))
        store.close()
        # Unstarted stores release what they reserved.
        store, control, nixl = self._store()
        store.on_host_pools_registered()
        self.assertIsNone(store._listener)
        self.assertFalse(self._bindable(nixl))
        store.close()
        self.assertTrue(self._bindable(nixl))

    def test_adopt_failure_is_a_startup_failure(self):
        """Handled like the other startup failures, with no fd left behind."""

        class Refusing(_FakeChannel):
            def adopt_listener(self, listener_fd):
                socket.socket(fileno=listener_fd).close()
                raise OSError("cannot adopt")

        kvcr = sys.modules["kvcr"]
        self.enterContext(patch.object(kvcr, "ZmqPeerControlChannel", Refusing))
        store, _, _ = self._store(enable_remote_hint=True)
        store.on_host_pools_registered()
        self._fails_fatally(store._start)
        self.assertIsNone(store._listener)
        self.assertIsNone(store._runner)


class TestCompletionPollThread(CustomTestCase):
    """_start, _poll_loop, _wait and close() with KVCR faked at its module."""

    def setUp(self):
        self.enterContext(get_parallel().override(dp_rank=None, nnodes=1))
        self.enterContext(patch.object(KVCRStore, "_reserve_ports"))
        self.enterContext(patch.dict("sys.modules", _fake_kvcr_modules()))
        self.exits = []
        self.enterContext(
            patch(
                f"{_STORE}.os._exit",
                side_effect=self.exits.append,
            )
        )
        config = _config(extra_config={"local_dram_bytes": 256})
        self.pool = _HostPool()
        self.store = KVCRStore(config, self.pool)
        self.addCleanup(self.store.close)
        self.keys = [f"{i + 1:064x}" for i in range(4)]

    def test_poll_thread_completes_concurrent_backup_and_restore(self):
        # Every completion arrives through the poll thread's handoff.
        self.assertEqual(
            self.store.batch_set_v1(self.keys[:2], torch.arange(4)), [True] * 2
        )
        thread = self.store._poll_thread
        self.assertTrue(thread.is_alive())
        results = Queue()

        def run(call):
            results.put(call())

        workers = [
            threading.Thread(
                target=run,
                args=(
                    lambda: self.store.batch_set_v1(self.keys[2:], torch.arange(4, 8)),
                ),
            ),
            threading.Thread(
                target=run,
                args=(
                    lambda: self.store.batch_get_v1(self.keys[:2], torch.arange(8, 12)),
                ),
            ),
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(10)
        self.assertEqual(
            sorted([results.get_nowait(), results.get_nowait()]), [[True] * 2] * 2
        )
        self.assertEqual(self.store._completed, {})
        runner = self.store._runner
        # Telemetry is opt-in: KVCR collects no stats and nothing logs them.
        self.assertFalse(runner.config.enable_telemetry)
        self.assertIsNone(self.store._telemetry)
        self.store.close()
        self.assertFalse(thread.is_alive())
        self.assertEqual(runner.closed, 1)
        self.assertEqual(self.store._maps, [])
        self.store.close()
        self.assertEqual(runner.closed, 1)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.store._start()
        self.assertEqual(self.exits, [])

    def test_enable_telemetry_logs_each_interval_once(self):
        """The poll thread logs due intervals; close() logs the rest."""
        config = _config(
            tp_rank=1,
            tp_size=2,
            extra_config={"local_dram_bytes": 256, "enable_telemetry": True},
        )
        # A known extra-config key: no "ignores unknown keys" warning.
        with get_parallel().override(dp_rank=1), self.assertNoLogs(_STORE, "WARNING"):
            store = KVCRStore(config, _HostPool())
        self.addCleanup(store.close)
        with self.assertLogs(_TELEMETRY, "INFO") as logs:
            with patch(f"{_TELEMETRY}.LOG_INTERVAL_SECONDS", 0):
                # Logged by the poll thread in the drain that completes it.
                store.batch_set_v1(self.keys[:2], torch.arange(4))
            # Inside the 5 s interval, only close() logs the read...
            store.batch_get_v1(self.keys[:2], torch.arange(4, 8))
            # ...and a block KVCR records after the poll thread's last drain,
            # which reaches its stats only at close()'s own poll_completed.
            store._stop_poll.set()
            store._poll_thread.join()
            store._runner.unapplied += 1
            store.close()
        # DP replica 1 of TP 2, shard 1: rank 3, its port offset.
        self.assertEqual(
            [re.sub(r"interval_s=\S+ ", "", r.getMessage()) for r in logs.records],
            [
                'KVCR telemetry rank=3 stats={"blocks[].counter": 2}',
                'KVCR telemetry rank=3 stats={"blocks[].counter": 3}',
            ],
        )

    def test_idle_poll_backs_off_without_peers(self):
        self.assertEqual(self.store._idle_poll_max, 0.1)
        with patch(f"{_STORE}._POLL_INTERVAL_SECONDS", 0.05):
            self.store.batch_set_v1(self.keys[:1], torch.arange(2))
            polls = self.store._runner.polls
            time.sleep(0.5)
        # Doubling from 50 ms to the 100 ms cap: a handful of wakeups.
        self.assertLessEqual(self.store._runner.polls - polls, 8)

    def test_progress_failure_terminates_the_worker(self):
        self.store.batch_set_v1(self.keys[:1], torch.arange(2))
        with self.assertLogs(_STORE, "CRITICAL") as logs:
            self.store._runner.fail = True
            deadline = time.monotonic() + 5
            while not self.exits and time.monotonic() < deadline:
                time.sleep(0.01)
            # The patched os._exit returns: stop the poll thread inside the capture.
            self.store.close()
        self.assertEqual(self.exits[:1], [1])
        self.assertIn("progress failed", logs.output[0])

    def test_stalled_source_is_an_error_not_an_exit(self):
        with self.assertLogs(_STORE, "ERROR") as logs:
            KVCRStore._resilience_event(
                RuntimeError(
                    "KVCR source progress stalled for 6000 ms; "
                    "new source writes disabled until restart"
                )
            )
        self.assertIn("stopped serving peers", logs.output[0])
        self.assertEqual(self.exits, [])


class TestTelemetryLog(CustomTestCase):
    def test_due_intervals_log_one_line_until_a_failure(self):
        stats = IntervalStats()
        stats.increase_counter("blocks", 2, ("deliver",))
        stats.increase_counter("blocks", 3, ("deliver",))
        stats.set_gauge("pins", 7)
        for seconds in (0.5, 0.25):
            stats.observe_histogram("seconds", seconds, ("transfer", "ok"))
        runner = Mock()
        runner.get_stats.side_effect = [stats, IntervalStats(), RuntimeError("boom")]
        with patch(f"{_TELEMETRY}.time") as clock, self.assertLogs(_TELEMETRY) as logs:
            clock.monotonic.side_effect = [100.0, 104.9, 105.0, 106.0, 200.0]
            log = TelemetryLog(rank=3)
            # Throttled, due, forced but empty, failing, then disabled.
            for force in (False, False, True, False, True):
                log.maybe_log(runner, force=force)
        self.assertEqual(runner.get_stats.call_count, 3)
        line, disabled = (record.getMessage() for record in logs.records)
        self.assertEqual(disabled, "KVCR telemetry logging disabled after failure")
        prefix, values = line.split(" stats=")
        self.assertEqual(prefix, "KVCR telemetry rank=3 interval_s=5.000000")
        self.assertEqual(
            json.loads(values),
            {
                "blocks[deliver].counter": 5,
                "pins[].gauge": 7,
                "seconds[transfer,ok].count": 2,
                "seconds[transfer,ok].sum": 0.75,
                "seconds[transfer,ok].max": 0.5,
            },
        )


if __name__ == "__main__":
    unittest.main()

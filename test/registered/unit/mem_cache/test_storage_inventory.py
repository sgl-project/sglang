"""Backend-owned residency events are kept apart from framework residency."""

import queue
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller as hybrid_cc_module
from sglang.srt.disaggregation.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    StorageMedium,
)
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.events import KVCacheEventRecorder, _StorageEventSpan
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageFailureInjector,
    PoolName,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
    StorageOperation,
    _storage_read_extra,
)
from sglang.srt.mem_cache.storage_events import StorageEventReducer, page_rows
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def stored(block=17, parent=None, ownership="kvcr"):
    return BlockStored(
        block_hashes=[block],
        parent_block_hash=parent,
        token_ids=[1, 2],
        block_size=2,
        lora_id=None,
        medium=StorageMedium.CPU,
        ownership=ownership,
    )


def removed(block=17):
    return BlockRemoved(
        block_hashes=[block], medium=StorageMedium.CPU, ownership="kvcr"
    )


class _Tokens(list):
    """The RadixKey surface record_store and the span rebuild read."""

    def __init__(self, tokens, extra_key=None, cache_salt=None, is_bigram=False):
        super().__init__(tokens)
        self.token_ids = self
        self.extra_key, self.cache_salt = extra_key, cache_salt
        self.request_cache_salt = cache_salt
        self.is_bigram = is_bigram

    def raw_token_ids(self):
        return self


def reduce(reducer, batches, local_shard=0):
    """One drain: the other shards send rows; the publisher keeps its events."""
    digests = reducer.shard_count > 1
    rows = {
        shard: page_rows(events, digests=digests)
        for shard, events in batches.items()
        if shard != local_shard
    }
    return reducer.update(
        rows, local_shard=local_shard, local_events=batches[local_shard]
    )


class TestStorageEventReducer(CustomTestCase):
    def test_all_shards_store_any_shard_removes(self):
        reducer = StorageEventReducer(2)
        self.assertEqual(reduce(reducer, {0: [stored()], 1: []}), [])
        self.assertEqual(reduce(reducer, {0: [], 1: [stored()]}), [stored()])
        self.assertEqual(reduce(reducer, {0: [removed()], 1: []}), [removed()])
        self.assertEqual(reduce(reducer, {0: [], 1: [stored()]}), [])
        self.assertEqual(reduce(reducer, {0: [stored()], 1: []}), [stored()])
        # A page no shard holds was never published.
        self.assertEqual(reduce(reducer, {0: [removed(9)], 1: []}), [])
        with self.assertRaisesRegex(ValueError, "every attention shard"):
            reduce(reducer, {0: []})

    def test_shards_send_rows_without_identities(self):
        """Only the publisher's own events carry token ids to the reducer."""
        other = stored()
        other.token_ids = [3, 4]
        ((block, is_stored, digest),) = page_rows([stored()])
        self.assertEqual((block, is_stored), (17, True))
        self.assertNotEqual(digest, page_rows([other])[0][2])
        self.assertEqual(page_rows([stored()]), [(17, True, digest)])
        self.assertEqual(page_rows([stored()], digests=False), [(17, True, 0)])
        self.assertEqual(
            page_rows([BlockRemoved(block_hashes=[17, 18])]),
            [(17, False, 0), (18, False, 0)],
        )
        self.assertEqual(page_rows([AllBlocksCleared()]), [None])

    def test_publishes_the_publisher_identity(self):
        reducer = StorageEventReducer(2)
        # The follower reports first; only the publisher's own event carries it.
        self.assertEqual(reduce(reducer, {0: [stored()], 1: []}, local_shard=1), [])
        self.assertEqual(
            reduce(reducer, {0: [], 1: [stored()]}, local_shard=1), [stored()]
        )

    def test_stores_are_ordered_parent_before_child(self):
        reducer = StorageEventReducer(1)
        a1, a2, b1, b2 = stored(99), stored(1, 99), stored(98), stored(2, 98)
        # Each chain stays contiguous, so the recorder coalesces it.
        # One shard has no digest to compare, so it never computes one.
        with patch("hashlib.blake2b", side_effect=AssertionError("digested")):
            got = reduce(reducer, {0: [a2, b2, a1, b1]})
        self.assertEqual(got, [a1, a2, b1, b2])

    def test_child_is_stored_without_its_parent(self):
        """Dynamo indexes a kvcr page by its parent edge, parent or not."""
        reducer = StorageEventReducer(1)
        child = stored(1, parent=99)
        self.assertEqual(reduce(reducer, {0: [child]}), [child])
        self.assertEqual(reduce(reducer, {0: [stored(99)]}), [stored(99)])

    def test_disagreeing_shards_withhold_the_page_until_dropped(self):
        """Fails closed on the scheduler thread instead of raising."""
        reducer = StorageEventReducer(2)
        other = stored()
        other.token_ids = [3, 4]
        with self.assertLogs("sglang.srt.mem_cache.storage_events", "WARNING"):
            reduce(reducer, {0: [AllBlocksCleared()], 1: []})
        # Logged once per cause: an earlier cause does not hide this one.
        with self.assertLogs("sglang.srt.mem_cache.storage_events", "WARNING"):
            self.assertEqual(reduce(reducer, {0: [stored()], 1: [other]}), [])
        # Withheld while any shard still holds it, even once both agree.
        self.assertEqual(reduce(reducer, {0: [], 1: [removed(), stored()]}), [])
        self.assertEqual(reduce(reducer, {0: [removed()], 1: [removed()]}), [])
        # Dropped everywhere: a fresh identity publishes normally.
        self.assertEqual(reduce(reducer, {0: [stored()], 1: [stored()]}), [stored()])
        # A disagreement on a published page withdraws it.
        self.assertEqual(reduce(reducer, {0: [other], 1: []}), [removed()])

    def test_drops_multi_page_stores_and_other_events(self):
        wide = stored()
        wide.block_hashes = [17, 18]
        for event in (wide, AllBlocksCleared()):
            with (
                self.subTest(event=type(event).__name__),
                self.assertLogs("sglang.srt.mem_cache.storage_events", "WARNING"),
            ):
                reducer = StorageEventReducer(1)
                self.assertEqual(reduce(reducer, {0: [event, stored(5)]}), [stored(5)])


class TestOwnershipOnTheWire(CustomTestCase):
    def test_events_from_different_owners_never_coalesce(self):
        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        recorder.enqueue(stored(17, ownership=None))
        recorder.enqueue(stored(18, parent=17))
        recorder.enqueue(removed(18))
        recorder.enqueue(BlockRemoved(block_hashes=[17], medium=StorageMedium.CPU))
        self.assertEqual(
            [event.ownership for event in recorder.take()],
            [None, "kvcr", "kvcr", None],
        )


class TestStorageEventMetadata(CustomTestCase):
    def test_snapshot_skips_multimodal_routing_state(self):
        """Identities drop the spans, so a snapshot never computes them, and only
        a publishing dynamo-format recorder may fill the label registry."""
        from sglang.srt.mem_cache import events

        enabled = events.MM_ROUTING_LABELS.enabled
        self.addCleanup(setattr, events.MM_ROUTING_LABELS, "enabled", enabled)
        events.MM_ROUTING_LABELS.enabled = False
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        node = _StorageEventSpan(_Tokens([1, 2]), hash_value=["0a" * 32])
        with patch.object(events, "mm_routing_spans", side_effect=AssertionError):
            self.assertEqual(len(recorder.storage_metadata(node)), 1)
        self.assertFalse(events.MM_ROUTING_LABELS.enabled)

    def test_unverified_prefetch_prefix_describes_nothing(self):
        """A partial page, a last hash without its prefix, or a namespaced
        prefix that does not reproduce last_hash cannot be verified."""
        from array import array

        from sglang.srt.mem_cache import storage_key_binding
        from sglang.srt.mem_cache.radix_cache import RadixKey

        def fake_hash(key, prior_hash=None, page_size=None):
            return ["%02x" % token * 32 for token in key.token_ids[::page_size]]

        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        plain = RadixKey(array("q", [3, 4]))
        salted = RadixKey(array("q", [3, 4]), cache_salt="tenant-a")
        with patch.object(storage_key_binding, "get_storage_hash_str", fake_hash):
            # The prefix [1, 2] hashes to "01" * 32.
            for tail, prefix, last_hash in (
                (plain, [1], None),
                (plain, [], "h"),
                (salted, [1, 2], "02" * 32),
            ):
                self.assertEqual(
                    recorder.prefetch_storage_metadata(
                        tail, prefix, last_hash, storage_keys=["0c" * 32]
                    ),
                    {},
                )
        self.assertEqual(recorder.take(), [])


class _RecordingBackend(HiCacheStorage):
    """Records the extra_info of KV writes; publishes per ``publishes``."""

    def __init__(self, publishes):
        self.publishes_kv_events = publishes
        self.writes = []

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        self.writes.append(extra_info)
        return [True] * len(keys)

    # The abstract single-key API is unused here.
    def get(self, *args, **kwargs):
        raise NotImplementedError

    def batch_get(self, *args, **kwargs):
        raise NotImplementedError

    def set(self, *args, **kwargs):
        raise NotImplementedError

    def batch_set(self, *args, **kwargs):
        raise NotImplementedError

    def exists(self, *args, **kwargs):
        raise NotImplementedError


class TestKvEventMetadataPlumbing(CustomTestCase):
    def test_backup_write_hands_metadata_to_the_backend(self):
        for publishes in (False, True):
            with self.subTest(publishes=publishes):
                backend = _RecordingBackend(publishes)
                controller = object.__new__(HybridCacheController)
                controller.storage_backend = backend
                controller.storage_stop_event = threading.Event()
                controller.page_size = 2
                # page_set_func reports the number of pages written (the int
                # contract), not a bool; a full write returns len(keys).
                controller.page_set_func = lambda keys, indices, extra: sum(
                    map(bool, backend.batch_set_v1(keys, indices, extra))
                )
                metadata = {"p0": stored(17), "p1": stored(18, parent=17)}
                operation = StorageOperation(
                    torch.arange(4),
                    [1, 2, 3, 4],
                    hash_value=["p0", "p1"],
                    kv_event_metadata=metadata if publishes else None,
                )
                controller._page_backup_kv_with_trace(operation)
                self.assertEqual(operation.completed_tokens, 4)
                (extra,) = backend.writes
                carried = (extra.extra_info or {}).get("kv_event_metadata")
                self.assertIs(carried, metadata if publishes else None)

    def test_failure_injector_delegates_every_event_hook(self):
        backend = MagicMock(spec=HiCacheStorage)
        backend.publishes_kv_events = True
        backend.kv_event_shard = 3
        backend.kv_event_shard_count = 4
        backend.pending_kv_events.return_value = 2
        backend.take_kv_events.return_value = [stored()]
        backend.get_kv_hint_source.return_value = {"dp_rank": 0}
        wrapped = HiCacheStorageFailureInjector(backend, 0.0, 0.0)
        self.assertIs(wrapped.publishes_kv_events, True)
        self.assertEqual((wrapped.kv_event_shard, wrapped.kv_event_shard_count), (3, 4))
        self.assertEqual(wrapped.pending_kv_events(), 2)
        self.assertEqual(wrapped.take_kv_events(), [stored()])
        self.assertEqual(wrapped.get_kv_hint_source(), {"dp_rank": 0})

    def test_default_backend_publishes_nothing(self):
        from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

        backend = _RecordingBackend(False)
        del backend.publishes_kv_events
        self.assertFalse(backend.publishes_kv_events)
        self.assertEqual(
            (backend.pending_kv_events(), backend.take_kv_events()), (0, [])
        )
        # No router source from it, or without a cache controller.
        for controller in (SimpleNamespace(storage_backend=backend), None):
            cache = SimpleNamespace(cache_controller=controller)
            self.assertEqual(BasePrefixCache.storage_kv_hint_sources(cache), [])

    def _run_prefetch_thread(self, builder, local_pages, peer_pages):
        """Run one hit query through the prefetch thread, reducing (MIN) with a
        peer that holds ``peer_pages``; return the operation it hands on."""
        ctrl = HybridCacheController.__new__(HybridCacheController)
        ctrl.page_size = 2
        ctrl.storage_backend = MagicMock()
        ctrl.storage_backend.batch_exists.return_value = local_pages
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_queue = queue.Queue()
        ctrl.prefetch_hits_sync_groups = []
        ctrl.mem_pool_host = SimpleNamespace(entry_map={PoolName.KV: None})
        ctrl._host_pool_schemas = []
        peer = torch.tensor([peer_pages * 2, peer_pages])
        ctrl._all_reduce = lambda values, *_: values.copy_(torch.minimum(values, peer))
        handed_on = []

        def hand_on(operation):
            handed_on.append(operation)
            ctrl.storage_stop_event.set()

        ctrl.prefetch_hit_queue = SimpleNamespace(put=hand_on)
        ctrl.prefetch_queue.put(
            PrefetchOperation(
                CacheRequestHandle("r-1", 0),
                [1, 2, 3, 4, 5, 6],
                "prior",
                kv_event_metadata_builder=builder,
            )
        )
        with (
            patch.object(hybrid_cc_module, "get_thread_caller_info", return_value=None),
            patch.object(
                hybrid_cc_module,
                "get_storage_hash_str",
                return_value=["h0", "h1", "h2"],
            ),
        ):
            ctrl.prefetch_thread_func()
        (operation,) = handed_on
        return operation, ctrl.storage_backend.batch_exists.call_args.args[1]

    def test_identities_are_built_for_the_rank_agreed_hit_pages(self):
        """A miss builds nothing; a hit builds from the agreed hit page keys,
        for the reads only, not the lookup."""
        for local_pages, peer_pages, built_keys in (
            (0, 3, None),
            (3, 0, None),
            (3, 1, ["h0"]),
            (2, 3, ["h0", "h1"]),
        ):
            with self.subTest(local_pages=local_pages, peer_pages=peer_pages):
                metadata = {"h0": stored()}
                builder = MagicMock(return_value=metadata)
                operation, lookup = self._run_prefetch_thread(
                    builder, local_pages, peer_pages
                )
                self.assertNotIn("kv_event_metadata", lookup.extra_info or {})
                if built_keys is None:
                    builder.assert_not_called()
                    self.assertIsNone(operation.kv_event_metadata)
                else:
                    builder.assert_called_once_with(built_keys)
                    self.assertEqual(operation.hash_value, built_keys)
                    self.assertIs(
                        _storage_read_extra(operation)["kv_event_metadata"], metadata
                    )

    def test_failed_identity_build_keeps_the_hit(self):
        """Advertising is optional: the hit restores unadvertised, and the
        failure is logged as an identity failure, not a storage failure."""
        builder = MagicMock(side_effect=ValueError("bad span"))
        with self.assertLogs("sglang.srt", "ERROR") as logs:
            operation, _ = self._run_prefetch_thread(builder, 2, 3)
        builder.assert_called_once_with(["h0", "h1"])
        self.assertEqual(operation.storage_hit_count, 4)
        self.assertEqual(operation.hash_value, ["h0", "h1"])
        self.assertIsNone(operation.kv_event_metadata)
        self.assertNotIn("kv_event_metadata", _storage_read_extra(operation) or {})
        (message,) = logs.output
        self.assertIn("KV event identity build failed for request r-1", message)

    @unittest.skipUnless(
        sys.platform == "linux", "HiCache native hasher requires Linux"
    )
    def test_namespaced_prefetch_continues_a_media_prefix(self):
        from array import array

        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.multimodal.cache.prefix_identity import (
            MediaCacheSpan,
            MediaPrefixIdentity,
        )

        identity = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(1, 2, bytes(range(32)))]
        )
        tokens = array("q", range(8))
        key = RadixKey(tokens, cache_salt="tenant", media_identity=identity)
        hashes = get_storage_hash_str(key, page_size=2)
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        kwargs = dict(storage_keys=hashes[2:])
        pages = recorder.prefetch_storage_metadata(
            key[4:], tokens[:4], hashes[1], media_identity=identity, **kwargs
        )
        self.assertEqual(list(pages), hashes[2:])
        self.assertEqual(
            recorder.prefetch_storage_metadata(
                key[4:], tokens[:4], hashes[1], **kwargs
            ),
            {},
        )

    @unittest.skipUnless(
        sys.platform == "linux", "HiCache native hasher requires Linux"
    )
    def test_hit_prefix_identities_are_the_span_identities_cut_short(self):
        """Building only the hit pages gives the same identities."""
        from array import array

        from sglang.srt.mem_cache.radix_cache import RadixKey

        for dynamo_format in (False, True):
            recorder = KVCacheEventRecorder(
                enabled=False, page_size=2, dynamo_format=dynamo_format
            )
            for extra, salt in ((None, None), ("adapter", None), (None, "tenant-a")):
                with self.subTest(dynamo=dynamo_format, extra_key=extra, salt=salt):
                    prefix = [11, 12, 13, 14]
                    prefix_key = RadixKey(
                        array("q", prefix), extra_key=extra, cache_salt=salt
                    )
                    last = get_storage_hash_str(prefix_key, page_size=2)[-1]
                    key = RadixKey(
                        array("q", range(1, 7)), extra_key=extra, cache_salt=salt
                    )
                    # As the controller builds it: from the hit query's keys.
                    hit_keys = get_storage_hash_str(key, last, page_size=2)
                    full = recorder.prefetch_storage_metadata(
                        key, prefix, last, storage_keys=hit_keys
                    )
                    self.assertEqual(len(full), 3)
                    for pages in (1, 2):
                        self.assertEqual(
                            recorder.prefetch_storage_metadata(
                                key[: pages * 2],
                                prefix,
                                last,
                                storage_keys=hit_keys[:pages],
                            ),
                            dict(list(full.items())[:pages]),
                        )

    def test_storage_publishing_records_lora_names_on_every_shard(self):
        """Every shard describes pages for a publishing backend, so each must
        namespace LoRA pages like the publisher; otherwise the shards' identities
        differ and the reducer withholds every LoRA page."""
        from sglang.srt.managers.scheduler import Scheduler

        for storage_publishes, expected in ((True, True), (False, False)):
            with self.subTest(storage_publishes=storage_publishes):
                scheduler = SimpleNamespace(
                    kv_events_publisher=SimpleNamespace(
                        enable_kv_cache_events=False,
                        storage_publishes_kv_events=storage_publishes,
                    ),
                    tree_cache=SimpleNamespace(supports_prefix_sharing=lambda: True),
                    kv_event_lora_names=MagicMock(),
                )
                request = SimpleNamespace(kv_hints=None)
                Scheduler._record_kv_event_lora_name(scheduler, request, "adapter")
                self.assertEqual(
                    scheduler.kv_event_lora_names.register.called, expected
                )


class TestUnifiedRadixCacheEventPlumbing(CustomTestCase):
    def _cache(self, backend):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        cache = object.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(
            enable_storage=True,
            build_storage_backup_spec=lambda node_id, pass_prefix: SimpleNamespace(
                host_value=torch.arange(2),
                hash_value=["p0"],
                token_ids=[1, 2],
                prefix_keys=None,
                comp_xfers={},
            ),
            storage_event_metadata=lambda node_id: {"p0": node_id},
            kv_events=MagicMock(enabled=False),
            keep_request_cache_salt=MagicMock(),
        )
        cache.cache_controller = MagicMock(
            storage_backend=backend, storage_config=SimpleNamespace(dcp_size=1)
        )
        cache.cache_controller.write_storage.return_value = 11
        cache.pp_size = 1
        cache._init_storage_kv_events()
        cache.hicache_storage_pass_prefix_keys = False
        cache._build_sidecar_transfers = lambda *args: []
        cache.inc_host_lock_ref = MagicMock()
        cache.ongoing_backup = {}
        cache._backup_requested_tokens = {}
        cache.page_size = 2
        cache.enable_storage_metrics = False
        cache.storage_metrics_collector = None
        return cache

    def test_backup_carries_metadata_only_for_a_publishing_shard(self):
        # A replica (out-of-range shard) keeps the sync column but builds nothing.
        for publishes, shard, carries in (
            (False, 0, False),
            (True, 0, True),
            (True, 1, False),
        ):
            with self.subTest(publishes=publishes, shard=shard):
                backend = _RecordingBackend(publishes)
                backend.kv_event_shard = shard
                cache = self._cache(backend)
                cache.tree_core.storage_event_metadata = MagicMock(
                    side_effect=lambda node_id: {"p0": node_id}
                )
                self.assertIs(cache.storage_kv_events_enabled, publishes)
                cache.write_backup_storage(5)
                kwargs = cache.cache_controller.write_storage.call_args.kwargs
                if carries:
                    self.assertEqual(kwargs["kv_event_metadata"], {"p0": 5})
                else:
                    self.assertNotIn("kv_event_metadata", kwargs)
                    cache.tree_core.storage_event_metadata.assert_not_called()

    def test_prefetch_defers_identities_to_the_hit_on_a_publishing_shard(self):
        from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
            PrefetchSubmission,
        )

        for publishes, shard, carries in (
            (False, 0, False),
            (True, 0, True),
            (True, 1, False),
        ):
            with self.subTest(publishes=publishes, shard=shard):
                backend = _RecordingBackend(publishes)
                backend.kv_event_shard = shard
                cache = self._prefetch_cache(backend)
                controller = cache.cache_controller
                controller.submit_prefetch.return_value = PrefetchSubmission(
                    decision=False
                )
                cache.prefetch_from_storage(
                    CacheRequestHandle("r", 0),
                    0,
                    [5, 6, 7, 8],
                    last_hash="0b" * 32,
                    matched_prefix_tokens=[1, 2],
                )
                kwargs = controller.submit_prefetch.call_args.kwargs
                self.assertNotIn("kv_event_metadata", kwargs)
                recorder = cache.tree_core.kv_events
                recorder.prefetch_storage_metadata.assert_not_called()
                if not carries:
                    self.assertNotIn("kv_event_metadata_builder", kwargs)
                    continue
                kwargs["kv_event_metadata_builder"](["k0"])
                call = recorder.prefetch_storage_metadata.call_args
                key, prefix, last_hash = call.args
                self.assertEqual(list(key.token_ids), [5, 6])
                self.assertEqual((prefix, last_hash), ([1, 2], "0b" * 32))
                self.assertEqual(call.kwargs["storage_keys"], ["k0"])
                self.assertEqual(call.kwargs["media_identity"], key.media_identity)

    def _prefetch_cache(self, backend):
        from collections import defaultdict

        from sglang.srt.mem_cache.storage_prefetch import StoragePrefetchRetries

        cache = self._cache(backend)
        cache.tree_core.is_eagle = False
        cache.tree_core.prefetch_anchor_info = lambda node: (None, None)
        cache.enable_storage = True
        cache.host_memory_mode = "cache"
        cache.buffer_pipeline = None
        cache.storage_prefetch_retries = StoragePrefetchRetries()
        cache._storage_prefetch_wait = {}
        cache.ongoing_prefetch = {}
        cache._prefetch_outcome_stats = defaultdict(int)
        cache.prefetch_threshold = 2
        cache.tree_components = []
        cache._storage_read_metadata = lambda *args: None
        cache.cache_controller.get_prefetch_submission.return_value = None
        cache.cache_controller.prefetch_rate_limited.return_value = False
        return cache

    def test_publishing_is_fixed_at_launch_and_needs_pp1_without_dcp(self):
        for publishes in (False, True):
            with self.subTest(publishes=publishes):
                cache = self._cache(_RecordingBackend(publishes))
                self.assertIs(cache.storage_kv_events_enabled, publishes)
                # Every shard keeps the caller salt the publisher describes.
                self.assertIs(cache.tree_core.keep_request_cache_salt.called, publishes)
                # Gone with the backend, e.g. after the shutdown detach.
                cache.cache_controller.storage_backend = None
                self.assertFalse(cache.storage_kv_events_enabled)
        for pp_size, dcp_size in ((2, 1), (1, 2)):
            with (
                self.subTest(pp_size=pp_size, dcp_size=dcp_size),
                self.assertRaisesRegex(ValueError, "requires --pp-size 1"),
            ):
                cache = self._cache(_RecordingBackend(True))
                cache.pp_size = pp_size
                cache.cache_controller.storage_config.dcp_size = dcp_size
                cache._init_storage_kv_events()

    def test_the_publisher_must_own_an_in_range_shard(self):
        backend = _RecordingBackend(True)
        backend.kv_event_shard = 1
        cache = self._cache(backend)
        self.assertFalse(cache.builds_storage_kv_event_metadata)
        cache.tree_core.kv_events.enabled = True
        with self.assertRaisesRegex(ValueError, "in-range kv_event_shard"):
            cache._init_storage_kv_events()

    def test_publishing_backend_rejects_runtime_attach_and_detach(self):
        from sglang.srt.mem_cache.unified_cache import storage_attachment as module

        publishing = _RecordingBackend(True)
        controller = MagicMock(storage_backend=None, write_policy="write_through")

        def attach(**kwargs):
            controller.storage_backend = publishing

        controller.attach_storage_backend.side_effect = attach
        cache = SimpleNamespace(
            cache_controller=controller,
            host_memory_mode="cache",
            token_to_kv_pool_allocator=None,
            is_write_back=False,
            enable_storage=False,
            prefetch_stop_policy="best_effort",
            write_through_threshold=1,
            storage_kv_events_enabled=False,
            clear_hicache_gauges=lambda: None,
        )
        attachment = module.StorageAttachment(cache)
        attachment.apply_runtime_config = MagicMock()
        ok, message = attachment.attach("dynamic", "{}")
        self.assertFalse(ok)
        self.assertIn("publishes KV events", message)
        controller.detach_storage_backend.assert_called_once_with()
        attachment.apply_runtime_config.assert_not_called()
        # A failed rollback is reported, not swallowed.
        controller.detach_storage_backend.side_effect = RuntimeError("busy")
        with self.assertLogs(module.logger, "ERROR"):
            ok, message = attachment.attach("dynamic", "{}")
        self.assertFalse(ok)
        self.assertIn("still attached", message)
        controller.detach_storage_backend.side_effect = None

        # A launch-time publisher is detached only at shutdown.
        controller.detach_storage_backend.reset_mock()
        controller.storage_backend = publishing
        cache.storage_kv_events_enabled = True
        cache.drain_storage_control_queues_local = MagicMock()
        ok, message = attachment.detach()
        self.assertFalse(ok)
        controller.detach_storage_backend.assert_not_called()
        attachment._release_pending_storage_ops = MagicMock()
        ok, _ = attachment.detach(shutdown=True)
        self.assertTrue(ok)
        controller.detach_storage_backend.assert_called_once_with()


@unittest.skipUnless(sys.platform == "linux", "Rust TreeCore extension requires Linux")
class TestRustRecorderQueue(CustomTestCase):
    def test_take_appends_enqueued_storage_events_after_tree_events(self):
        from sglang.srt.mem_cache.events import KvEventLoraNames
        from sglang.srt.mem_cache.rust_tree_core.adapter import (
            _RustKVCacheEventRecorder,
        )

        binding = SimpleNamespace(take_events=lambda: [("all_blocks_cleared",)])
        recorder = _RustKVCacheEventRecorder(
            binding, enabled=True, page_size=2, lora_names=KvEventLoraNames()
        )
        self.assertIsInstance(recorder, KVCacheEventRecorder)
        recorder.enqueue(stored())
        self.assertEqual(recorder.take(), [AllBlocksCleared(), stored()])


if __name__ == "__main__":
    unittest.main()

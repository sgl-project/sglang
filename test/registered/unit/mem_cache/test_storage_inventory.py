"""Backend-owned residency events are kept apart from framework residency."""

import queue
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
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
    _storage_write_extra,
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
        self.is_bigram = is_bigram

    def raw_token_ids(self):
        return self


def reduce(reducer, batches, local_shard=0):
    """One drain: every shard sends rows; the publisher also keeps its events."""
    digests = reducer.shard_count > 1
    rows = {
        shard: page_rows(events, digests=digests) for shard, events in batches.items()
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
        with self.assertRaisesRegex(ValueError, "publisher has no shard"):
            reducer.update({0: [], 1: []}, local_shard=2, local_events=[])

    def test_publisher_rows_are_its_residency(self):
        """Its events only name identities; its rows are not rebuilt from them."""
        reducer = StorageEventReducer(2)
        rows = {0: [], 1: page_rows([stored()])}
        self.assertEqual(
            reducer.update(rows, local_shard=0, local_events=[stored()]), []
        )

    def test_a_stored_row_without_its_event_is_withheld(self):
        """Fails closed instead of raising KeyError on the scheduler thread."""
        reducer = StorageEventReducer(1)
        self.assertEqual(reduce(reducer, {0: [stored()]}), [stored()])
        unmatched = {0: page_rows([stored()], digests=False)}
        with self.assertLogs("sglang.srt.mem_cache.storage_events", "WARNING") as logs:
            self.assertEqual(
                reducer.update(unmatched, local_shard=0, local_events=[]),
                [removed()],
            )
        self.assertIn("no event", logs.output[0])
        # Withheld while held, even with its event; dropped, it publishes again.
        self.assertEqual(reduce(reducer, {0: [stored()]}), [])
        self.assertEqual(reduce(reducer, {0: [removed()]}), [])
        self.assertEqual(reduce(reducer, {0: [stored()]}), [stored()])

    def test_stores_are_ordered_parent_before_child(self):
        reducer = StorageEventReducer(1)
        parent, child = stored(99), stored(1, parent=99)
        self.assertEqual(reduce(reducer, {0: [child, parent]}), [parent, child])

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
            self.assertEqual(reduce(reducer, {0: [stored()], 1: [other]}), [])
        # Withheld while any shard still holds it, even once both agree.
        self.assertEqual(reduce(reducer, {0: [], 1: [removed(), stored()]}), [])
        self.assertEqual(reduce(reducer, {0: [removed()], 1: [removed()]}), [])
        # Dropped everywhere: a fresh identity publishes normally.
        self.assertEqual(reduce(reducer, {0: [stored()], 1: [stored()]}), [stored()])
        # A disagreement on a published page withdraws it.
        self.assertEqual(reduce(reducer, {0: [other], 1: []}), [removed()])

    def test_each_cause_is_logged_once(self):
        logger_name = "sglang.srt.mem_cache.storage_events"
        reducer = StorageEventReducer(2)
        other = stored()
        other.token_ids = [3, 4]
        with self.assertLogs(logger_name, "WARNING") as unsupported:
            reduce(reducer, {0: [AllBlocksCleared()], 1: []})
        with self.assertNoLogs(logger_name, "WARNING"):
            reduce(reducer, {0: [AllBlocksCleared()], 1: []})
        # An earlier cause does not silence a different one.
        with self.assertLogs(logger_name, "WARNING") as conflict:
            self.assertEqual(reduce(reducer, {0: [stored()], 1: [other]}), [])
        self.assertNotEqual(unsupported.output, conflict.output)
        with self.assertNoLogs(logger_name, "WARNING"):
            self.assertEqual(reduce(reducer, {0: [stored(5)], 1: [stored(5, 6)]}), [])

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

    def test_wire_coalescing_cannot_change_removal_identity(self):
        reducer = StorageEventReducer(1)
        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        for event in reduce(reducer, {0: [stored(17), stored(18, parent=17)]}):
            recorder.enqueue(event)
        self.assertEqual(recorder.take()[0].block_hashes, [17, 18])
        removals = reduce(reducer, {0: [removed(17)]})
        self.assertEqual([event.block_hashes for event in removals], [[17]])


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

    def test_framework_events_omit_ownership(self):
        """omit_defaults keeps the framework's encoding unchanged."""
        for event in (
            stored(ownership=None),
            BlockRemoved(block_hashes=[1]),
            AllBlocksCleared(),
        ):
            with self.subTest(event=type(event).__name__):
                self.assertNotIn(b"ownership", msgspec.msgpack.encode(event))
        owned = msgspec.msgpack.decode(msgspec.msgpack.encode(stored()))
        self.assertEqual(owned["ownership"], "kvcr")


class TestStorageEventMetadata(CustomTestCase):
    def test_disabled_recorder_describes_pages_without_publishing(self):
        """A non-publishing attention shard still describes its own pages."""
        recorder = KVCacheEventRecorder(enabled=False, page_size=2)
        pages = ["0a" * 32, "0b" * 32]
        node = _StorageEventSpan(_Tokens([1, 2, 3, 4]), hash_value=pages)
        metadata = recorder.storage_metadata(node)
        self.assertEqual(list(metadata), pages)
        first, second = (metadata[page] for page in pages)
        self.assertEqual(first.block_hashes, [int("0a" * 8, 16)])
        self.assertEqual(second.parent_block_hash, first.block_hashes[0])
        self.assertEqual((first.token_ids, second.token_ids), ([1, 2], [3, 4]))
        self.assertEqual(first.medium, StorageMedium.CPU)
        self.assertEqual(recorder.take(), [])
        self.assertFalse(recorder.enabled)

    def test_record_store_enqueues_each_page_as_it_is_built(self):
        """A long node never holds all its page events before enqueueing."""
        from sglang.srt.mem_cache import events

        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        node = _StorageEventSpan(
            _Tokens([1, 2, 3, 4, 5, 6]), hash_value=["0a" * 32, "0b" * 32, "0c" * 32]
        )
        built, built_at_enqueue = [], []
        build = events.hash_str_to_int64
        enqueue = recorder.enqueue

        def record_build(hash_str):
            built.append(hash_str)
            return build(hash_str)

        def record_enqueue(event):
            built_at_enqueue.append(len(built))
            enqueue(event)

        with (
            patch.object(events, "hash_str_to_int64", record_build),
            patch.object(recorder, "enqueue", record_enqueue),
        ):
            recorder.record_store(node)
        self.assertEqual(built_at_enqueue, [1, 2, 3])
        (event,) = recorder.take()
        self.assertEqual(event.token_ids, [1, 2, 3, 4, 5, 6])

    def test_snapshot_pairs_pages_with_lazily_filled_hashes(self):
        """storage_metadata keys pages by hash values its own build fills in."""
        from sglang.srt.mem_cache import utils

        def fake_hash(key, prior_hash=None, page_size=None):
            return ["%02x" % token * 32 for token in key.token_ids[::page_size]]

        recorder = KVCacheEventRecorder(enabled=False, page_size=2)
        node = _StorageEventSpan(_Tokens([1, 2, 3, 4]))
        with patch.object(utils, "get_storage_hash_str", fake_hash):
            metadata = recorder.storage_metadata(node)
        self.assertEqual(node.hash_value, ["01" * 32, "03" * 32])
        self.assertEqual(list(metadata), node.hash_value)
        first, second = metadata["01" * 32], metadata["03" * 32]
        self.assertEqual(first.block_hashes, [int("01" * 8, 16)])
        self.assertEqual(second.parent_block_hash, first.block_hashes[0])
        self.assertEqual((first.token_ids, second.token_ids), ([1, 2], [3, 4]))

    def test_snapshot_never_enables_multimodal_label_registry(self):
        """Only a publishing dynamo-format recorder may fill the registry."""
        from sglang.srt.mem_cache import events

        enabled = events.MM_ROUTING_LABELS.enabled
        self.addCleanup(setattr, events.MM_ROUTING_LABELS, "enabled", enabled)
        events.MM_ROUTING_LABELS.enabled = False
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        node = _StorageEventSpan(_Tokens([1, 2]), hash_value=["0a" * 32])
        self.assertEqual(len(recorder.storage_metadata(node)), 1)
        self.assertFalse(events.MM_ROUTING_LABELS.enabled)

    def test_snapshot_skips_multimodal_routing_spans(self):
        """Identities drop the spans, so a snapshot never computes them."""
        from sglang.srt.mem_cache import events

        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        node = _StorageEventSpan(_Tokens([1, 2]), hash_value=["0a" * 32])
        with patch.object(events, "mm_routing_spans", side_effect=AssertionError):
            self.assertEqual(len(recorder.storage_metadata(node)), 1)

    def test_unverified_prefetch_prefix_describes_nothing(self):
        recorder = KVCacheEventRecorder(enabled=True, page_size=2)
        tail = _Tokens([3, 4])
        # A partial page, or a last hash without its prefix, cannot be verified.
        self.assertEqual(recorder.prefetch_storage_metadata(tail, [1], None), {})
        self.assertEqual(recorder.prefetch_storage_metadata(tail, [], "h"), {})
        self.assertEqual(recorder.take(), [])

    def test_unnamespaced_prefetch_hashes_only_its_span(self):
        """The span extends last_hash; the matched prefix is never replayed."""
        from sglang.srt.mem_cache import events

        pages = ["0c" * 32, "0d" * 32]
        calls = []

        def fake_hash(key, prior_hash=None, page_size=None):
            calls.append((list(key.token_ids), prior_hash))
            return pages

        recorder = KVCacheEventRecorder(enabled=False, page_size=2)
        tail = _Tokens([5, 6, 7, 8])
        with patch.object(events, "get_storage_hash_str", fake_hash):
            metadata = recorder.prefetch_storage_metadata(tail, [1, 2, 3, 4], "0b" * 32)
        self.assertEqual(calls, [([5, 6, 7, 8], "0b" * 32)])
        self.assertEqual(list(metadata), pages)
        first, second = (metadata[page] for page in pages)
        self.assertEqual(first.parent_block_hash, int("0b" * 8, 16))
        self.assertEqual(second.parent_block_hash, first.block_hashes[0])
        self.assertEqual((first.token_ids, second.token_ids), ([5, 6], [7, 8]))
        self.assertEqual(recorder.take(), [])

        # The hit query's keys are reused as they are; nothing is re-hashed.
        calls.clear()
        with patch.object(events, "get_storage_hash_str", fake_hash):
            reused = recorder.prefetch_storage_metadata(
                tail, [1, 2, 3, 4], "0b" * 32, storage_keys=pages
            )
        self.assertEqual(calls, [])
        self.assertEqual(reused, metadata)

    def test_namespaced_prefetch_builds_only_its_span(self):
        """The prefix is replayed for its hashes, but never built into events."""
        from sglang.srt.mem_cache import events, storage_key_binding

        def fake_hash(key, prior_hash=None, page_size=None):
            return ["%02x" % token * 32 for token in key.token_ids[::page_size]]

        recorder = KVCacheEventRecorder(enabled=False, page_size=2)
        built = []
        page_stores = recorder._page_stores

        def record_built(node, **kwargs):
            built.append(list(node.key))
            return page_stores(node, **kwargs)

        tail = _Tokens([5, 6, 7, 8], cache_salt="tenant-a")
        with (
            patch.object(storage_key_binding, "get_storage_hash_str", fake_hash),
            patch.object(events, "get_event_hash_str", fake_hash),
            patch.object(recorder, "_page_stores", record_built),
        ):
            metadata = recorder.prefetch_storage_metadata(tail, [1, 2, 3, 4], "03" * 32)
        self.assertEqual(built, [[5, 6, 7, 8]])
        self.assertEqual(list(metadata), ["05" * 32, "07" * 32])
        first, second = metadata["05" * 32], metadata["07" * 32]
        self.assertEqual(first.parent_block_hash, int("03" * 8, 16))
        self.assertEqual(second.parent_block_hash, first.block_hashes[0])
        self.assertEqual((first.token_ids, second.token_ids), ([5, 6], [7, 8]))

    @unittest.skipUnless(
        sys.platform == "linux", "HiCache native hasher requires Linux"
    )
    def test_prefetch_metadata_matches_backup_metadata(self):
        recorder = KVCacheEventRecorder(enabled=False, page_size=2, dynamo_format=True)
        for extra, salt in ((None, None), ("adapter", None), ("adapter", "tenant-a")):
            with self.subTest(extra_key=extra, salt=salt):
                key = _Tokens([1, 2, 3, 4], extra_key=extra, cache_salt=salt)
                complete = recorder.storage_metadata(_StorageEventSpan(key))
                hashes = get_storage_hash_str(key, page_size=2)
                self.assertEqual(list(complete), hashes)
                tail = _Tokens([3, 4], extra_key=extra, cache_salt=salt)
                suffix = recorder.prefetch_storage_metadata(tail, [1, 2], hashes[0])
                self.assertEqual(suffix, {hashes[1]: complete[hashes[1]]})
                # The prefetch hit query reuses these keys as its storage chain.
                hit_keys = get_storage_hash_str(tail, hashes[0], page_size=2)
                self.assertEqual(list(suffix), hit_keys)
                self.assertEqual(
                    recorder.prefetch_storage_metadata(
                        tail, [1, 2], hashes[0], storage_keys=hit_keys
                    ),
                    suffix,
                )
                if extra is not None:
                    # Namespaced event IDs need the prefix replayed and verified.
                    self.assertEqual(
                        recorder.prefetch_storage_metadata(tail, [1, 2], "wrong"), {}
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
    def test_write_and_read_extra_carry_metadata_only_when_given(self):
        metadata = {"p0": stored()}
        write = StorageOperation(torch.arange(2), [1, 2], hash_value=["p0"])
        self.assertNotIn("kv_event_metadata", _storage_write_extra(write) or {})
        write = StorageOperation(
            torch.arange(2), [1, 2], hash_value=["p0"], kv_event_metadata=metadata
        )
        self.assertIs(_storage_write_extra(write)["kv_event_metadata"], metadata)

        handle = CacheRequestHandle("r", 0)
        read = PrefetchOperation(handle, [1, 2])
        self.assertNotIn("kv_event_metadata", _storage_read_extra(read) or {})
        read = PrefetchOperation(
            handle, [1, 2], storage_read_metadata={"kv_hints": "hints"}
        )
        read.kv_event_metadata = metadata
        extra = _storage_read_extra(read)
        # A separate field: hint gating never touches it.
        self.assertIs(extra["kv_event_metadata"], metadata)
        self.assertEqual(extra["kv_hints"], "hints")

    def test_backup_write_hands_metadata_to_the_backend(self):
        for publishes in (False, True):
            with self.subTest(publishes=publishes):
                backend = _RecordingBackend(publishes)
                controller = object.__new__(HybridCacheController)
                controller.storage_backend = backend
                controller.storage_stop_event = threading.Event()
                controller.page_size = 2
                controller.page_set_func = lambda keys, indices, extra: all(
                    backend.batch_set_v1(keys, indices, extra)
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
        backend = _RecordingBackend(False)
        del backend.publishes_kv_events
        self.assertFalse(backend.publishes_kv_events)
        self.assertEqual((backend.kv_event_shard, backend.kv_event_shard_count), (0, 1))
        self.assertEqual(backend.pending_kv_events(), 0)
        self.assertEqual(backend.take_kv_events(), [])
        self.assertIsNone(backend.get_kv_hint_source())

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
                    full = recorder.prefetch_storage_metadata(key, prefix, last)
                    self.assertEqual(len(full), 3)
                    hit_keys = get_storage_hash_str(key, last, page_size=2)
                    for pages in (1, 2):
                        cut = dict(list(full.items())[:pages])
                        self.assertEqual(
                            recorder.prefetch_storage_metadata(
                                key[: pages * 2], prefix, last
                            ),
                            cut,
                        )
                        # As the controller builds it: from the hit query's keys.
                        self.assertEqual(
                            recorder.prefetch_storage_metadata(
                                key[: pages * 2],
                                prefix,
                                last,
                                storage_keys=hit_keys[:pages],
                            ),
                            cut,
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


class TestPrefixCacheHintSources(CustomTestCase):
    def test_reports_the_backend_source_or_nothing(self):
        from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

        cache = SimpleNamespace(cache_controller=None)
        sources = BasePrefixCache.storage_kv_hint_sources
        self.assertEqual(sources(cache), [])
        source = {"dp_rank": 1, "capabilities": ["router_hint"]}
        for reported, expected in ((None, []), (source, [source])):
            cache.cache_controller = SimpleNamespace(
                storage_backend=SimpleNamespace(get_kv_hint_source=lambda r=reported: r)
            )
            self.assertEqual(sources(cache), expected)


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
                self.assertEqual(call.kwargs, {"storage_keys": ["k0"]})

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
        )
        attachment = module.StorageAttachment(cache)
        attachment.apply_runtime_config = MagicMock()
        with patch.object(module, "page_interleave_shard_size", return_value=1):
            ok, message = attachment.attach("dynamic", "{}")
        self.assertFalse(ok)
        self.assertIn("publishes KV events", message)
        controller.detach_storage_backend.assert_called_once_with()
        attachment.apply_runtime_config.assert_not_called()
        # A failed rollback is reported, not swallowed.
        controller.detach_storage_backend.side_effect = RuntimeError("busy")
        with (
            patch.object(module, "page_interleave_shard_size", return_value=1),
            self.assertLogs(module.logger, "ERROR"),
        ):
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

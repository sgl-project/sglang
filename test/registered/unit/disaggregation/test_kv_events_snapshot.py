"""Unit tests for KV-event snapshots in ZmqEventPublisher.

A subscriber that joins late asks the publisher's snapshot socket for the
current cache state and follows the live stream from the sequence the
snapshot covers. These tests check that the snapshot plus the live batches
after it give the state a subscriber that missed nothing would hold.
"""

import atexit
import json
import random
import shutil
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import msgspec
import zmq

from sglang.srt.disaggregation.kv_events import (
    CURSOR_REQUEST,
    SNAPSHOT_FORMAT,
    SNAPSHOT_REQUEST,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    EventPublisherFactory,
    KVCacheShadow,
    KVEventBatch,
    KVEventsConfig,
    KVSnapshotHeader,
    NullEventPublisher,
    SnapshotStatus,
    StorageMedium,
    ZmqEventPublisher,
    _encode_batch,
)
from sglang.srt.runtime_context import describe_kv_events_publisher
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GPU = StorageMedium.GPU.value
CPU = StorageMedium.CPU.value

# Two live batches, sequences 0 and 1, as a publisher without a snapshot
# endpoint encodes them: [ts, [BlockStored], attn_dp_rank].
FIXTURE_BATCHES = [
    bytes.fromhex(
        "93cb3ff80000000000009186a474797065ab426c6f636b53746f726564ac626c6f636b"
        "5f68617368657392" + pair + "b1706172656e745f626c6f636b5f68617368c0a974"
        "6f6b656e5f696473980001020304050607aa626c6f636b5f73697a6504a76c6f7261"
        "5f6964c000"
    )
    for pair in ("6566", "6667")
]
# The snapshot header after them, without its last two elements (the id
# and the topic): [format 1, status 0, cursor 1, index 0, total 1, ...].
FIXTURE_HEADER_PREFIX = bytes.fromhex("970100010001")


class Index:
    """A subscriber's index that counts stores, as llm-d's does: a block
    stored twice in one medium stays until its second removal."""

    def __init__(self):
        self.tiers = {}  # block hash -> medium -> copies
        self.parents = {}
        self.tokens = {}

    def apply(self, events):
        for event in events:
            if isinstance(event, BlockStored):
                size = event.block_size
                parent = event.parent_block_hash
                for i, block_hash in enumerate(event.block_hashes):
                    tiers = self.tiers.setdefault(block_hash, {})
                    medium = event.medium or GPU
                    tiers[medium] = tiers.get(medium, 0) + 1
                    self.parents[block_hash] = parent
                    self.tokens[block_hash] = event.token_ids[i * size : (i + 1) * size]
                    parent = block_hash
            elif isinstance(event, BlockRemoved):
                for block_hash in event.block_hashes:
                    tiers = self.tiers.get(block_hash)
                    if tiers is None:
                        continue
                    media = list(tiers) if event.medium is None else [event.medium]
                    for medium in media:
                        if medium in tiers:
                            tiers[medium] -= 1
                            if not tiers[medium]:
                                del tiers[medium]
                    if not tiers:
                        del self.tiers[block_hash]
                        del self.parents[block_hash]
                        del self.tokens[block_hash]
            else:
                self.tiers.clear()
                self.parents.clear()
                self.tokens.clear()

    def state(self):
        return (self.tiers, self.parents, self.tokens)


class TestEncodeBatch(CustomTestCase):
    def test_same_bytes_as_encoding_the_batch(self):
        encoder = msgspec.msgpack.Encoder()
        store = BlockStored(
            block_hashes=[7],
            parent_block_hash=None,
            token_ids=[1, 2],
            block_size=2,
            lora_id=None,
            medium=GPU,
        )
        for count in (0, 1, 15, 16, 300, 70000):
            for rank in (None, 3):
                batch = KVEventBatch(ts=1.5, events=[store] * count, attn_dp_rank=rank)
                pieces = [encoder.encode(event) for event in batch.events]
                frame = _encode_batch(
                    pack=encoder,
                    ts=batch.ts,
                    pieces=pieces,
                    attn_dp_rank=batch.attn_dp_rank,
                )
                self.assertEqual(frame, encoder.encode(batch), (count, rank))
                publisher_id = bytes(range(16))
                frame = _encode_batch(
                    pack=encoder,
                    ts=batch.ts,
                    pieces=pieces,
                    attn_dp_rank=batch.attn_dp_rank,
                    publisher_id=publisher_id,
                )
                self.assertEqual(
                    frame,
                    encoder.encode(
                        (batch.ts, batch.events, batch.attn_dp_rank, publisher_id)
                    ),
                    (count, rank),
                )


class TestKVCacheShadow(CustomTestCase):
    def _fold(self, batches):
        """A new shadow that folded every event of ``batches``."""
        shadow = KVCacheShadow()
        encoder = msgspec.msgpack.Encoder()
        for batch in batches:
            for event in batch.events:
                shadow.apply(event=event, encoded=encoder.encode(event))
        return shadow

    def _export(self, shadow):
        decoder = msgspec.msgpack.Decoder(BlockStored)
        return [decoder.decode(piece) for piece in shadow.export()]

    @staticmethod
    def _one_block(block_hash, parent):
        return BlockStored(
            block_hashes=[block_hash],
            parent_block_hash=parent,
            token_ids=[block_hash],
            block_size=1,
            lora_id=None,
            medium=GPU,
        )

    def test_snapshot_rebuilds_what_the_stream_built(self):
        for seed in range(200):
            rng = random.Random(seed)
            batches = random_batches(rng=rng, steps=rng.randint(1, 60))
            followed = Index()
            for batch in batches:
                followed.apply(batch.events)
            shadow = self._fold(batches)

            rebuilt = Index()
            stores = self._export(shadow)
            rebuilt.apply(stores)
            self.assertEqual(rebuilt.state(), followed.state(), seed)

            # A block comes after its parent when the snapshot has the parent.
            seen = set()
            for store in stores:
                parent = store.parent_block_hash
                if parent in rebuilt.tiers:
                    self.assertIn(parent, seen, seed)
                seen.update(store.block_hashes)
                self.assertIsNone(store.session_id)

    def test_a_block_stored_twice_needs_two_removals(self):
        # Two radix nodes that differ only in a non-LoRA extra_key publish
        # the same hashes; each eviction publishes one removal.
        def store():
            return BlockStored(
                block_hashes=[7000, 7001],
                parent_block_hash=None,
                token_ids=[1, 2, 3, 4],
                block_size=2,
                lora_id=None,
                medium=GPU,
            )

        events = [store(), store(), BlockRemoved(block_hashes=[7001], medium=GPU)]
        shadow = self._fold([KVEventBatch(ts=0.0, events=events)])
        counts = {}
        for s in self._export(shadow):
            for block_hash in s.block_hashes:
                counts[block_hash] = counts.get(block_hash, 0) + 1
        self.assertEqual(counts, {7000: 2, 7001: 1})
        for block_hash in (7001, 7000):
            removal = BlockRemoved(block_hashes=[block_hash], medium=GPU)
            shadow.apply(event=removal, encoded=b"")
        self.assertEqual([s.block_hashes for s in self._export(shadow)], [[7000]])

    def test_component_updates_replace_only_the_affected_medium_and_pages(self):
        store = BlockStored(
            block_hashes=[1, 2, 3],
            parent_block_hash=None,
            token_ids=[10, 20, 30],
            block_size=1,
            lora_id=None,
            medium=GPU,
            component_types=["full", "swa"],
            session_id="request",
        )
        host = msgspec.structs.replace(store, medium=CPU)
        update = msgspec.structs.replace(
            store,
            block_hashes=[2],
            parent_block_hash=1,
            token_ids=[20],
            component_types=["full"],
        )
        events = [store, host, update, update]
        shadow = self._fold([KVEventBatch(ts=0.0, events=events)])
        self.assertEqual(len(shadow), 6)
        stores = self._export(shadow)
        self.assertTrue(all(s.session_id is None for s in stores))
        self.assertEqual(
            [(s.block_hashes, s.component_types) for s in stores if s.medium == GPU],
            [([1], ["full", "swa"]), ([2], ["full"]), ([3], ["full", "swa"])],
        )
        shadow.apply(event=BlockRemoved(block_hashes=[2], medium=GPU), encoded=b"")
        stores = self._export(shadow)
        self.assertEqual(len(shadow), 5)
        self.assertFalse(any(2 in s.block_hashes for s in stores if s.medium == GPU))
        self.assertEqual(
            [s for s in stores if s.medium == CPU],
            [msgspec.structs.replace(host, session_id=None)],
        )

    def test_events_of_another_owner_are_left_out(self):
        # A storage backend's residency (ownership "kvcr") rides the same
        # stream; its removal must not take the engine's own copy.
        page = dict(token_ids=list(range(16)), block_size=16, lora_id=None)
        shadow = self._fold(
            [
                KVEventBatch(
                    ts=0.0,
                    events=[
                        BlockStored(
                            block_hashes=[1], parent_block_hash=None, medium=CPU, **page
                        ),
                        BlockStored(
                            block_hashes=[1],
                            parent_block_hash=None,
                            medium=CPU,
                            ownership="kvcr",
                            **page,
                        ),
                        BlockStored(
                            block_hashes=[2],
                            parent_block_hash=None,
                            medium=CPU,
                            ownership="kvcr",
                            **page,
                        ),
                        BlockRemoved(block_hashes=[1], medium=CPU, ownership="kvcr"),
                    ],
                )
            ],
        )
        self.assertEqual(
            [(e.block_hashes, e.ownership) for e in self._export(shadow)],
            [([1], None)],
        )

    def test_a_split_keeps_track_of_a_later_copy(self):
        # The middle of a run goes while its tail also lives in a newer run.
        def store(hashes, parent):
            return BlockStored(
                block_hashes=hashes,
                parent_block_hash=parent,
                token_ids=list(range(len(hashes))),
                block_size=1,
                lora_id=None,
                medium=GPU,
            )

        events = [
            store(hashes=[1, 2, 3], parent=None),
            store(hashes=[3], parent=2),
            BlockRemoved(block_hashes=[2], medium=GPU),
            BlockRemoved(block_hashes=[3], medium=GPU),
            BlockRemoved(block_hashes=[3], medium=GPU),
        ]
        shadow = self._fold([KVEventBatch(ts=0.0, events=events)])
        self.assertEqual([s.block_hashes for s in self._export(shadow)], [[1]])

    def test_parent_stored_again_under_a_living_child(self):
        batch = KVEventBatch(
            ts=0.0,
            events=[
                self._one_block(block_hash=1, parent=None),
                self._one_block(block_hash=2, parent=1),
                self._one_block(block_hash=3, parent=2),
                BlockRemoved(block_hashes=[1], medium=GPU),
                self._one_block(block_hash=1, parent=None),
            ],
        )
        shadow = self._fold([batch])
        order = [s.block_hashes[0] for s in self._export(shadow)]
        self.assertEqual(order, [1, 2, 3])

    def test_runs_left_out_of_an_export_are_logged(self):
        # Each run's parent is in the other: neither can go first.
        shadow = self._fold(
            [
                KVEventBatch(
                    ts=0.0,
                    events=[
                        self._one_block(block_hash=1, parent=2),
                        self._one_block(block_hash=2, parent=1),
                    ],
                )
            ],
        )
        with self.assertLogs("sglang.srt.disaggregation.kv_events", "WARNING") as logs:
            self.assertEqual(shadow.export(), [])
        self.assertIn("exported 0 of 2", logs.output[0])

    def test_enum_medium_and_missing_medium_share_the_device_entry(self):
        events = [
            BlockStored(
                block_hashes=[1],
                parent_block_hash=None,
                token_ids=[1],
                block_size=1,
                lora_id=None,
                medium=StorageMedium.CPU,
            ),
            BlockStored(
                block_hashes=[2],
                parent_block_hash=None,
                token_ids=[2],
                block_size=1,
                lora_id=None,
                medium=None,
            ),
            BlockRemoved(block_hashes=[1], medium="CPU_PINNED"),
            BlockRemoved(block_hashes=[2], medium=StorageMedium.GPU),
        ]
        shadow = self._fold([KVEventBatch(ts=0.0, events=events)])
        self.assertEqual(len(shadow), 0)

    def test_a_store_stays_one_run_until_a_removal_cuts_it(self):
        encoder = msgspec.msgpack.Encoder()
        store = BlockStored(
            block_hashes=[1, 2, 3, 4, 5],
            parent_block_hash=None,
            token_ids=list(range(10)),
            block_size=2,
            lora_id=None,
            medium=GPU,
        )
        shadow = KVCacheShadow()
        shadow.apply(event=store, encoded=encoder.encode(store))
        # Untouched, the run is exported as the bytes that were published.
        self.assertEqual(shadow.export(), [encoder.encode(store)])
        # The engine evicts from the tail: the run is trimmed, not split.
        shadow.apply(event=BlockRemoved(block_hashes=[5, 4], medium=GPU), encoded=b"")
        self.assertEqual(
            [
                (s.block_hashes, s.parent_block_hash, s.token_ids)
                for s in self._export(shadow)
            ],
            [([1, 2, 3], None, [0, 1, 2, 3, 4, 5])],
        )
        # A removal inside a run splits it; the rest keeps its parent link.
        shadow.apply(event=BlockRemoved(block_hashes=[2], medium=GPU), encoded=b"")
        self.assertEqual(
            [
                (s.block_hashes, s.parent_block_hash, s.token_ids)
                for s in self._export(shadow)
            ],
            [([1], None, [0, 1]), ([3], 2, [4, 5])],
        )
        self.assertEqual(len(shadow), 2)

    def test_routing_spans_follow_their_blocks_through_a_cut(self):
        encoder = msgspec.msgpack.Encoder()

        def store(hashes, parent, tokens, spans):
            return BlockStored(
                block_hashes=hashes,
                parent_block_hash=parent,
                token_ids=tokens,
                block_size=2,
                lora_id=None,
                medium=GPU,
                mm_routing_spans=spans,
            )

        spans = [[(0, 2, "a")], [], [(1, 1, "b")]]
        published = store(
            hashes=[1, 2, 3], parent=None, tokens=[1, 2, 3, 4, 5, 6], spans=spans
        )
        shadow = KVCacheShadow()
        shadow.apply(event=published, encoded=encoder.encode(published))
        # A removal inside the run splits it; each part keeps its own spans.
        shadow.apply(event=BlockRemoved(block_hashes=[2], medium=GPU), encoded=b"")
        self.assertEqual(
            shadow.export(),
            [
                encoder.encode(
                    store(hashes=[1], parent=None, tokens=[1, 2], spans=spans[:1])
                ),
                encoder.encode(
                    store(hashes=[3], parent=2, tokens=[5, 6], spans=spans[2:])
                ),
            ],
        )

    def test_request_cache_salt_is_kept_by_presence(self):
        # Explicit null and omission mean different things to a consumer, so
        # a re-encoded or trimmed store keeps the field exactly as published.
        encoder = msgspec.msgpack.Encoder()
        for request_salt in (msgspec.UNSET, None, "caller"):
            store = BlockStored(
                block_hashes=[1, 2],
                parent_block_hash=None,
                token_ids=[1, 2, 3, 4],
                block_size=2,
                lora_id=None,
                medium=GPU,
                cache_salt="engine",
                session_id="s1",
                request_cache_salt=request_salt,
            )
            shadow = KVCacheShadow()
            shadow.apply(event=store, encoded=encoder.encode(store))
            expected = msgspec.structs.replace(store, session_id=None)
            self.assertEqual(shadow.export(), [encoder.encode(expected)])
            shadow.apply(event=BlockRemoved(block_hashes=[2], medium=GPU), encoded=b"")
            expected = msgspec.structs.replace(
                expected, block_hashes=[1], token_ids=[1, 2]
            )
            self.assertEqual(shadow.export(), [encoder.encode(expected)])

    def test_bigram_store_survives_a_cut(self):
        # A bigram (EAGLE) cache publishes token pairs; cutting such a run
        # must not disable the shadow, and the pairs come back unchanged.
        encoder = msgspec.msgpack.Encoder()

        def store(hashes, pairs):
            return BlockStored(
                block_hashes=hashes,
                parent_block_hash=None,
                token_ids=pairs,
                block_size=2,
                lora_id=None,
                medium=GPU,
            )

        pairs = [(1, 2), (2, 3), (3, 4), (4, 5)]
        shadow = KVCacheShadow()
        shadow.apply(
            event=store(hashes=[1, 2], pairs=pairs),
            encoded=encoder.encode(store(hashes=[1, 2], pairs=pairs)),
        )
        shadow.apply(event=BlockRemoved(block_hashes=[2], medium=GPU), encoded=b"")
        self.assertEqual(
            shadow.export(), [encoder.encode(store(hashes=[1], pairs=pairs[:2]))]
        )
        shadow.apply(event=BlockRemoved(block_hashes=[1], medium=GPU), encoded=b"")
        self.assertEqual(len(shadow), 0)

    def test_len_counts_every_copy_it_holds(self):
        encoder = msgspec.msgpack.Encoder()
        for seed in range(100):
            rng = random.Random(seed)
            shadow = KVCacheShadow()
            for batch in random_batches(rng=rng, steps=rng.randint(1, 60)):
                for event in batch.events:
                    shadow.apply(event=event, encoded=encoder.encode(event))
                held = sum(len(where) for where in shadow._where.values()) + sum(
                    len(earlier)
                    for copies in shadow._copies.values()
                    for earlier in copies.values()
                )
                self.assertEqual(len(shadow), held, seed)

    def test_misaligned_tokens_are_rejected(self):
        shadow = KVCacheShadow()
        with self.assertRaises(ValueError):
            shadow.apply(event=misaligned_store(), encoded=b"")


class TestSnapshotSocket(CustomTestCase):
    def setUp(self):
        self.ctx = zmq.Context.instance()
        name = f"{self.id()}-{random.getrandbits(32)}"
        self.live = f"inproc://kv-live-{name}"
        self.snapshot = f"inproc://kv-snapshot-{name}"
        self.replay = f"inproc://kv-replay-{name}"

    def _publisher(self, **config):
        publisher = EventPublisherFactory.create(
            json.dumps({"publisher": "zmq", "endpoint": self.live, **config})
        )
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher.shutdown)
        return publisher

    def _subscribe(self):
        sub = self.ctx.socket(zmq.SUB)
        self.addCleanup(sub.close, 0)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.setsockopt(zmq.RCVTIMEO, 5000)
        sub.connect(self.live)
        return sub

    def _dealer(self, endpoint):
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(endpoint)
        return dealer

    def _request(self, request=SNAPSHOT_REQUEST):
        """The cursor of a snapshot and its batches, None when unavailable.

        Each message is [delimiter, KVSnapshotHeader, KVEventBatch]; the
        headers number the chunks and agree on everything else.
        """
        dealer = self._dealer(self.snapshot)
        dealer.send_multipart([b"", request])
        first, chunks = None, []
        while True:
            delimiter, header, payload = dealer.recv_multipart()
            self.assertEqual(delimiter, b"")
            header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
            first = first or header
            self.assertEqual(header.format, SNAPSHOT_FORMAT)
            self.assertEqual(
                (header.status, header.cursor, header.total, header.index),
                (first.status, first.cursor, first.total, len(chunks)),
            )
            chunks.append(decode(payload))
            if len(chunks) == header.total:
                break
        if first.status != SnapshotStatus.OK:
            # Busy takes a full waiting queue, which these tests never fill.
            self.assertEqual(first.status, SnapshotStatus.FAILED)
            self.assertEqual([chunk.events for chunk in chunks], [[]])
            return first.cursor, None
        return first.cursor, chunks

    def _recv(self, sub):
        _topic, seq, payload = sub.recv_multipart()
        return int.from_bytes(seq, "big"), decode(payload)

    def _first_seq(self, publisher, sub):
        """Publish empty batches until one arrives; its sequence number."""
        seq, _ = self._first_batch(publisher=publisher, sub=sub, events=[])
        return seq

    def _first_batch(self, publisher, sub, events):
        """Publish batches of ``events`` until one arrives; its sequence
        number and batch."""
        for _ in range(100):
            publisher.publish(KVEventBatch(ts=0.0, events=events))
            if sub.poll(100, zmq.POLLIN):
                return self._recv(sub)
        self.fail("no live batch arrived")

    def _replay(self, start):
        """Payloads the replay socket returns from sequence ``start`` on."""
        dealer = self._dealer(self.replay)
        dealer.send_multipart([b"", start.to_bytes(8, "big")])
        payloads = []
        while True:
            _delimiter, _topic, seq, payload = dealer.recv_multipart()
            if seq == (-1).to_bytes(8, "big", signed=True):
                return payloads
            payloads.append(payload)

    def _live_fixture(self, publisher):
        """Publish the fixture batches; the live payloads a subscriber gets."""
        sub = self._subscribe()
        first_seq = self._first_seq(publisher=publisher, sub=sub)
        for frame in FIXTURE_BATCHES:
            publisher.publish(decode(frame))
        return first_seq, [sub.recv_multipart()[2] for _ in FIXTURE_BATCHES]

    def test_without_snapshot_endpoint_the_bytes_are_unchanged(self):
        # Live and replayed batches keep three elements, encoded in one call.
        publisher = self._publisher(replay_endpoint=self.replay)
        self.assertIsNone(publisher._publisher_id)
        first_seq, live = self._live_fixture(publisher)
        self.assertEqual(live, FIXTURE_BATCHES)
        encoder = msgspec.msgpack.Encoder()
        self.assertEqual(live, [encoder.encode(decode(f)) for f in FIXTURE_BATCHES])
        self.assertEqual(self._replay(first_seq + 1), FIXTURE_BATCHES)

    def test_with_snapshot_endpoint_batches_and_header_carry_the_id(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, replay_endpoint=self.replay
        )
        publisher_id = publisher._publisher_id
        self.assertEqual(len(publisher_id), 16)
        # The id is a fourth element, a msgpack bin8 of 16 bytes.
        with_id = [
            b"\x94" + frame[1:] + b"\xc4\x10" + publisher_id
            for frame in FIXTURE_BATCHES
        ]
        # Nobody subscribes yet: the fixture batches are sequences 0 and 1.
        for frame in FIXTURE_BATCHES:
            publisher.publish(decode(frame))
        publisher._event_queue.join()

        dealer = self._dealer(self.snapshot)
        dealer.send_multipart([b"", SNAPSHOT_REQUEST])
        _delimiter, header, _batch = dealer.recv_multipart()
        # The default topic is empty, a msgpack fixstr of length 0.
        self.assertEqual(
            header, FIXTURE_HEADER_PREFIX + b"\xc4\x10" + publisher_id + b"\xa0"
        )

        # Replayed batches are the bytes that went out live.
        self.assertEqual(self._replay(0), with_id)
        _first_seq, live = self._live_fixture(publisher)
        self.assertEqual(live, with_id)
        self.assertEqual(msgspec.msgpack.decode(live[0])[3], publisher_id)

    def _cursor(self):
        """The lone header a cursor request is answered with."""
        dealer = self._dealer(self.snapshot)
        dealer.send_multipart([b"", CURSOR_REQUEST])
        delimiter, header = dealer.recv_multipart()
        self.assertEqual(delimiter, b"")
        return msgspec.msgpack.decode(header, type=KVSnapshotHeader)

    def test_header_carries_the_live_topic(self):
        # A subscriber can apply a snapshot before any live batch reached it.
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, topic="kv@TestModel"
        )
        publisher.publish(decode(FIXTURE_BATCHES[0]))
        publisher._event_queue.join()
        dealer = self._dealer(self.snapshot)
        dealer.send_multipart([b"", SNAPSHOT_REQUEST])
        _delimiter, header, _batch = dealer.recv_multipart()
        header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
        self.assertEqual(header.topic, "kv@TestModel")
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        publisher.publish(decode(FIXTURE_BATCHES[1]))
        topic, _seq, _payload = sub.recv_multipart()
        self.assertEqual(topic.decode(), header.topic)

    def test_cursor_request_reports_the_stream_without_an_export(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, topic="kv@TestModel"
        )
        before = self._cursor()
        self.assertEqual(
            (before.status, before.cursor, before.index, before.total),
            (SnapshotStatus.OK, -1, 0, 0),
        )
        self.assertEqual(before.publisher_id, publisher._publisher_id)
        self.assertEqual(before.topic, "kv@TestModel")
        for frame in FIXTURE_BATCHES:
            publisher.publish(decode(frame))
        publisher._event_queue.join()
        exports = []
        export = publisher._shadow.export
        publisher._shadow.export = lambda: exports.append(1) or export()
        after = self._cursor()
        self.assertEqual((after.cursor, after.total), (len(FIXTURE_BATCHES) - 1, 0))
        self.assertEqual(exports, [])
        # A snapshot at the same moment agrees with the cursor reply.
        cursor, _chunks = self._request()
        self.assertEqual(cursor, after.cursor)
        self.assertEqual(exports, [1])

    def test_cursor_reveals_a_batch_lost_while_idle(self):
        # The last batch before a quiet spell never reaches the subscriber:
        # nothing on the live stream shows it, the cursor does.
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        seen = self._first_seq(publisher=publisher, sub=sub)
        sub.close(0)
        publisher.publish(decode(FIXTURE_BATCHES[0]))
        publisher._event_queue.join()
        self.assertEqual(self._cursor().cursor, seen + 1)

    def test_cursor_reports_unavailable_after_the_shadow_failed(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        publisher._shadow = None
        header = self._cursor()
        self.assertEqual(
            (header.status, header.cursor, header.total),
            (SnapshotStatus.FAILED, -1, 0),
        )

    def test_idle_publisher_sends_nothing(self):
        # Snapshots add no traffic of their own to the live stream.
        self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        sub.setsockopt(zmq.RCVTIMEO, 500)
        with self.assertRaises(zmq.Again):
            sub.recv_multipart()

    def test_snapshot_then_live_matches_a_subscriber_from_the_start(self):
        rng = random.Random(7)
        batches = random_batches(rng=rng, steps=300)
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        first_seq = self._first_seq(publisher=publisher, sub=sub)

        followed = Index()
        for batch in batches[:200]:
            publisher.publish(batch)
        publisher._event_queue.join()

        cursor, chunks = self._request()
        self.assertGreaterEqual(cursor, first_seq + 200)
        self.assertLessEqual(cursor, first_seq + 210)

        for batch in batches[200:]:
            publisher.publish(batch)
        publisher._event_queue.join()

        late = Index()
        for chunk in chunks:
            self.assertEqual(chunk.attn_dp_rank, 0)
            late.apply(chunk.events)
        for batch in batches:
            followed.apply(batch.events)

        applied = 0
        last = first_seq
        while applied < 300:
            seq, batch = self._recv(sub)
            self.assertEqual(seq, last + 1)
            last = seq
            if not batch.events:
                continue
            applied += 1
            if seq > cursor:
                late.apply(batch.events)
        self.assertEqual(late.state(), followed.state())

    def test_snapshot_before_the_first_batch(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        cursor, chunks = self._request()
        self.assertEqual(cursor, -1)
        self.assertEqual([chunk.events for chunk in chunks], [[]])

    def test_empty_cache_still_reports_its_sequence(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        publisher.publish(KVEventBatch(ts=0.0, events=[AllBlocksCleared()]))
        publisher._event_queue.join()
        cursor, chunks = self._request()
        self.assertEqual(cursor, 0)
        self.assertEqual([chunk.events for chunk in chunks], [[]])

    def test_large_snapshot_is_chunked(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        # Two messages per publishing step: the reply takes several steps.
        publisher.REPLAY_SEND_BUDGET = 2
        count = KVCacheShadow.EVENTS_PER_CHUNK * 2 + 5
        events = [
            BlockStored(
                block_hashes=[i + 1],
                parent_block_hash=i or None,
                token_ids=[i],
                block_size=1,
                lora_id=None,
                medium=GPU,
            )
            for i in range(count)
        ]
        publisher.publish(KVEventBatch(ts=0.0, events=events))
        publisher._event_queue.join()
        cursor, chunks = self._request()
        self.assertEqual(cursor, 0)
        step = KVCacheShadow.EVENTS_PER_CHUNK
        self.assertEqual([len(chunk.events) for chunk in chunks], [step, step, 5])
        hashes = [e.block_hashes[0] for chunk in chunks for e in chunk.events]
        self.assertEqual(hashes, list(range(1, count + 1)))

    def test_other_requests_are_ignored(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 500)
        dealer.connect(self.snapshot)
        # A replay request does not belong on this socket.
        dealer.send_multipart([b"", (0).to_bytes(8, "big")])
        with self.assertRaises(zmq.Again):
            dealer.recv_multipart()
        cursor, _ = self._request()
        self.assertEqual(cursor, -1)

    def test_failed_shadow_answers_unavailable_and_live_goes_on(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        _, batch = self._first_batch(
            publisher=publisher, sub=sub, events=[misaligned_store()]
        )
        self.assertEqual(batch.events[0].block_hashes, [1, 2])
        _cursor, chunks = self._request()
        self.assertIsNone(chunks)

    def _count_exports(self, publisher):
        """The time of each export from now on, as the publisher records it."""
        times = []
        export = publisher._shadow.export

        def counting():
            times.append(publisher._last_export)
            return export()

        publisher._shadow.export = counting
        return times

    def test_requests_at_one_cursor_share_one_export(self):
        # No interval, so the request at the next cursor exports at once.
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=0
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        calls = self._count_exports(publisher)
        cursor, chunks = self._request()
        again, more = self._request()
        self.assertEqual(
            (cursor, [c.events for c in chunks]), (again, [c.events for c in more])
        )
        self.assertEqual(len(calls), 1)
        # A new batch moves the cursor: the next request exports again.
        publisher.publish(KVEventBatch(ts=0.0, events=[]))
        self._recv(sub)
        self._request()
        self.assertEqual(len(calls), 2)

    def _export_then_move_on(self, interval):
        """A publisher with ``interval`` that exported once and published a
        batch since; the subscriber, the export times and that batch's seq."""
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=interval
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        exports = self._count_exports(publisher)
        self._request()
        publisher.publish(KVEventBatch(ts=0.0, events=[]))
        seq, _ = self._recv(sub)
        return publisher, sub, exports, seq

    def test_request_at_the_last_exports_cursor_shares_it_at_once(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=20
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        exports = self._count_exports(publisher)
        cursor, _chunks = self._request()
        # Within the subscriber's 5 s receive timeout, not after 20 s.
        again, _chunks = self._request()
        self.assertEqual(again, cursor)
        self.assertEqual(len(exports), 1)

    def test_request_at_a_newer_cursor_waits_for_the_interval(self):
        _publisher, _sub, exports, seq = self._export_then_move_on(interval=0.5)
        cursor, _chunks = self._request()
        self.assertGreaterEqual(cursor, seq)
        self.assertEqual(len(exports), 2)
        self.assertGreaterEqual(exports[1] - exports[0], 0.5)

    def test_requests_that_wait_together_share_one_export(self):
        _publisher, _sub, exports, seq = self._export_then_move_on(interval=0.5)
        dealers = [self._dealer(self.snapshot) for _ in range(3)]
        for dealer in dealers:
            dealer.send_multipart([b"", SNAPSHOT_REQUEST])
        cursors = set()
        for dealer in dealers:
            _delimiter, header, _batch = dealer.recv_multipart()
            cursors.add(msgspec.msgpack.decode(header, type=KVSnapshotHeader).cursor)
        self.assertEqual(cursors, {seq})
        self.assertEqual(len(exports), 2)

    def test_cursor_request_is_answered_while_a_snapshot_waits(self):
        _publisher, _sub, _exports, seq = self._export_then_move_on(interval=20)
        waiting = self._dealer(self.snapshot)
        waiting.send_multipart([b"", SNAPSHOT_REQUEST])
        header = self._cursor()
        self.assertEqual((header.status, header.cursor), (SnapshotStatus.OK, seq))
        self.assertFalse(waiting.poll(100, zmq.POLLIN))

    def test_failed_shadow_answers_without_waiting(self):
        publisher, sub, _exports, _seq = self._export_then_move_on(interval=20)
        publisher.publish(KVEventBatch(ts=0.0, events=[misaligned_store()]))
        self._recv(sub)
        # Within the subscriber's 5 s receive timeout, not after 20 s.
        _cursor, chunks = self._request()
        self.assertIsNone(chunks)

    def test_a_client_asking_in_a_loop_costs_one_export_per_interval(self):
        # A router in a crash loop connects and asks again, each time at a
        # newer cursor.
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=0.2
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        exports = self._count_exports(publisher)
        requests = 0
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            publisher.publish(KVEventBatch(ts=0.0, events=[]))
            seq, _ = self._recv(sub)
            cursor, _chunks = self._request()
            self.assertGreaterEqual(cursor, seq)
            requests += 1
        self.assertEqual(len(exports), requests)
        gaps = [later - earlier for earlier, later in zip(exports, exports[1:])]
        self.assertGreaterEqual(min(gaps), 0.2)

    def test_a_waiting_request_keeps_its_export_across_a_live_batch(self):
        # A reply nobody reads holds the only slot. A request that waits for it
        # keeps the export taken before it arrived, though a live batch
        # follows, and gets it once the slot frees, well before the interval.
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=20
        )
        publisher.MAX_PENDING_SNAPSHOTS = 1
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        stores = [
            device_store(i + 1)
            for i in range(2 * ZmqEventPublisher.SNAPSHOT_SEND_HWM + 8)
        ]
        with patch.object(KVCacheShadow, "EVENTS_PER_CHUNK", 1):
            publisher.publish(KVEventBatch(ts=0.0, events=stores))
            cursor, _ = self._recv(sub)
            # Set before connecting, so a reply of this size stays pending.
            stalled = self.ctx.socket(zmq.DEALER)
            self.addCleanup(stalled.close, 0)
            stalled.setsockopt(zmq.RCVHWM, 1)
            stalled.connect(self.snapshot)
            stalled.send_multipart([b"", SNAPSHOT_REQUEST])
            self._wait_for(lambda: publisher._pending_snapshots)
            waiting = self._dealer(self.snapshot)
            waiting.send_multipart([b"", SNAPSHOT_REQUEST])
            self._wait_for(lambda: publisher._waiting_snapshots)
            publisher.publish(KVEventBatch(ts=0.0, events=[]))
            self._recv(sub)
            stalled.close(linger=0)
            _delimiter, header, _batch = waiting.recv_multipart()
        header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
        self.assertEqual((header.status, header.cursor), (SnapshotStatus.OK, cursor))

    def _wait_for(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.001)

    def test_snapshot_limits_reach_the_publisher(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot,
            snapshot_min_interval=1.5,
            snapshot_max_blocks=7,
        )
        self.assertEqual(
            (publisher._snapshot_min_interval, publisher._snapshot_max_blocks),
            (1.5, 7),
        )

    def test_state_past_snapshot_max_blocks_answers_failed(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_max_blocks=2
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        publisher.publish(KVEventBatch(ts=0.0, events=[device_store(1, 2)]))
        self._recv(sub)
        # At the cap the state is still served.
        _cursor, chunks = self._request()
        stores = [event.block_hashes for chunk in chunks for event in chunk.events]
        self.assertEqual(stores, [[1, 2]])
        module = "sglang.srt.disaggregation.kv_events"
        with self.assertLogs(module, "WARNING") as logs:
            for block_hash in (3, 4):
                batch = KVEventBatch(ts=0.0, events=[device_store(block_hash)])
                publisher.publish(batch)
                self._recv(sub)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("snapshot_max_blocks", logs.output[0])
        _cursor, chunks = self._request()
        self.assertIsNone(chunks)
        self.assertEqual(self._cursor().status, SnapshotStatus.FAILED)

    def test_status_numbers_are_fixed(self):
        # Subscribers read the status as a number.
        self.assertEqual(
            [(status.name, status.value) for status in SnapshotStatus],
            [("OK", 0), ("FAILED", 1), ("BUSY", 2)],
        )

    def test_failed_export_answers_unavailable_and_live_goes_on(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        first_seq = self._first_seq(publisher=publisher, sub=sub)
        calls = []

        def export():
            calls.append(None)
            raise RuntimeError("export failed")

        publisher._shadow.export = export
        with self.assertLogs("sglang.srt.disaggregation.kv_events", "ERROR"):
            cursor, chunks = self._request()
        self.assertEqual(cursor, first_seq)
        self.assertIsNone(chunks)
        # Later requests are answered at once, without exporting again.
        _cursor, chunks = self._request()
        self.assertIsNone(chunks)
        self.assertEqual(len(calls), 1)
        publisher.publish(KVEventBatch(ts=0.0, events=[]))
        seq, _ = self._recv(sub)
        self.assertEqual(seq, first_seq + 1)

    def test_snapshot_stats_count_each_answered_request_once(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_min_interval=0
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        publisher.publish(KVEventBatch(ts=0.0, events=[device_store(1, 2)]))
        self._recv(sub)
        self._request()
        self._request()
        self._cursor()
        stats = publisher.snapshot_stats()
        self.assertEqual(
            (stats.shadow_blocks, stats.waiting_requests, stats.requests),
            (2, 0, {"ok": 2, "failed": 0, "busy": 0, "too_large": 0, "expired": 0}),
        )
        # The two requests shared one export.
        self.assertEqual(len(stats.export_durations), 1)
        # A read reports what happened since the previous one.
        again = publisher.snapshot_stats()
        self.assertEqual(sum(again.requests.values()), 0)
        self.assertEqual(again.export_durations, [])

    def test_requests_after_the_cap_count_as_too_large(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, snapshot_max_blocks=1
        )
        sub = self._subscribe()
        self._first_seq(publisher=publisher, sub=sub)
        with self.assertLogs("sglang.srt.disaggregation.kv_events", "WARNING"):
            publisher.publish(KVEventBatch(ts=0.0, events=[device_store(1, 2)]))
            self._recv(sub)
        self._request()
        self._request()
        stats = publisher.snapshot_stats()
        requests = stats.requests
        self.assertEqual(
            (stats.shadow_blocks, requests["too_large"], requests["failed"]), (0, 2, 0)
        )

    def test_requests_after_a_fold_error_count_as_failed(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        self._first_batch(publisher=publisher, sub=sub, events=[misaligned_store()])
        self._request()
        stats = publisher.snapshot_stats()
        requests = stats.requests
        self.assertEqual(
            (stats.shadow_blocks, requests["failed"], requests["too_large"]), (0, 1, 0)
        )

    def test_without_a_snapshot_endpoint_there_are_no_snapshot_stats(self):
        self.assertIsNone(self._publisher().snapshot_stats())
        self.assertIsNone(NullEventPublisher().snapshot_stats())


class TestSnapshotBackpressure(CustomTestCase):
    # Twice the send HWM and more, so an unread reply cannot fit in zmq.
    CHUNKS = 2 * ZmqEventPublisher.SNAPSHOT_SEND_HWM + 8

    def setUp(self):
        super().setUp()
        # One run per chunk, so a small cache makes a long reply.
        patcher = patch.object(KVCacheShadow, "EVENTS_PER_CHUNK", 1)
        patcher.start()
        self.addCleanup(patcher.stop)
        name = f"{self.id()}-{random.getrandbits(32)}"
        self.snapshot = f"inproc://kv-snapshot-{name}"
        # The real socket setup without the publisher thread;
        # the test thread serves the snapshot socket.
        with patch.object(threading.Thread, "start"):
            publisher = ZmqEventPublisher(
                attn_dp_rank=0,
                endpoint=f"inproc://kv-live-{name}",
                snapshot_endpoint=self.snapshot,
                topic="kv@prefill@model",
            )
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher._pub.close, linger=0)
        self.addCleanup(publisher._snapshot.close, linger=0)
        self.ctx = publisher._ctx
        # Set by the publisher thread when it starts.
        publisher._pack = msgspec.msgpack.Encoder()
        # As after one live batch.
        publisher._last_seq = 0
        for i in range(self.CHUNKS):
            event = device_store(i + 1)
            publisher._shadow.apply(event=event, encoded=publisher._pack.encode(event))
        self.publisher = publisher

    def _client(self, identity):
        client = self.ctx.socket(zmq.DEALER)
        self.addCleanup(client.close, linger=0)
        client.setsockopt(zmq.IDENTITY, identity)
        client.setsockopt(zmq.RCVHWM, 1)
        client.connect(self.snapshot)
        return client

    def _request(self, client):
        client.send_multipart((b"", SNAPSHOT_REQUEST))
        self.assertTrue(self.publisher._snapshot.poll(1000, zmq.POLLIN))
        self.publisher._service_snapshot()

    def _collect(self, client):
        """Chunk indexes the client reads, serving the socket until the last."""
        indexes = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            while client.poll(0, zmq.POLLIN):
                _delimiter, header, _batch = client.recv_multipart()
                header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
                indexes.append(header.index)
                if header.index == header.total - 1:
                    return indexes
            self.publisher._service_snapshot()
            client.poll(1, zmq.POLLIN)
        self.fail("Snapshot did not deliver its last chunk")

    def _stall_and_wait(self):
        """One slot and one waiting place, both taken: a reply nobody
        reads holds the slot and a request waits. Both clients stay open."""
        self.publisher.MAX_PENDING_SNAPSHOTS = 1
        self.publisher.MAX_WAITING_SNAPSHOTS = 1
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(waiting)
        return stalled, waiting

    def _serve_past_the_idle_timeout(self, since, rounds):
        """Serve the socket ``rounds`` times with the clock past the idle
        timeout counted from ``since``; the warnings logged meanwhile."""
        module = "sglang.srt.disaggregation.kv_events"
        # Past the deadline, not at it: rounding at the boundary can fall short.
        later = since + self.publisher.REPLAY_IDLE_TIMEOUT + 1
        with patch(f"{module}.time.monotonic", return_value=later):
            with self.assertLogs(module, "WARNING") as logs:
                for _ in range(rounds):
                    self.publisher._service_snapshot()
        return logs.output

    def test_unread_chunks_wait_in_the_publisher_past_the_send_hwm(self):
        # Inproc capacity is the sender HWM + receiver HWM (one); the rest of
        # an unread reply stays pending instead of being queued in zmq.
        client = self._client(b"reader")
        self._request(client)
        state = self.publisher._pending_snapshots[b"reader"]
        self.assertEqual(
            self.CHUNKS - len(state.batches), self.publisher.SNAPSHOT_SEND_HWM + 1
        )
        self.assertEqual(self._collect(client), list(range(self.CHUNKS)))
        self.assertFalse(self.publisher._pending_snapshots)

    def test_request_past_the_pending_limit_waits_for_a_free_slot(self):
        limit = self.publisher.MAX_PENDING_SNAPSHOTS
        stalled = [self._client(b"stalled-%d" % i) for i in range(limit)]
        for client in stalled:
            self._request(client)
        waiting = self._client(b"waiting")
        self._request(waiting)
        self.assertEqual(
            list(self.publisher._pending_snapshots),
            [b"stalled-%d" % i for i in range(limit)],
        )
        # The socket is read at the limit: the request waits in the publisher.
        self.assertEqual(list(self.publisher._waiting_snapshots), [b"waiting"])
        # The request is not dropped: once one reply is done, it is served.
        self.assertEqual(self._collect(stalled[0]), list(range(self.CHUNKS)))
        self.assertEqual(self._collect(waiting), list(range(self.CHUNKS)))
        self.assertEqual(
            list(self.publisher._pending_snapshots),
            [b"stalled-%d" % i for i in range(1, limit)],
        )

    def test_closed_client_releases_its_slot_at_the_pending_limit(self):
        # libzmq frees a closed peer's pipe only when the socket is read; the
        # next send then fails and the slot frees before the idle timeout.
        self.publisher.MAX_PENDING_SNAPSHOTS = 1
        stalled = self._client(b"stalled")
        self._request(stalled)
        self.assertIn(b"stalled", self.publisher._pending_snapshots)
        stalled.close(linger=0)
        deadline = time.monotonic() + 1
        while self.publisher._pending_snapshots and time.monotonic() < deadline:
            self.publisher._service_snapshot()
            time.sleep(0.001)
        self.assertFalse(self.publisher._pending_snapshots)

    def test_repeated_request_from_one_client_is_ignored(self):
        client = self._client(b"reader")
        self._request(client)
        self._request(client)
        self.assertEqual(self._collect(client), list(range(self.CHUNKS)))
        for _ in range(3):
            self.publisher._service_snapshot()
        self.assertFalse(client.poll(100, zmq.POLLIN))
        self.assertFalse(self.publisher._pending_snapshots)

    def test_repeated_request_while_waiting_is_ignored(self):
        _stalled, waiting = self._stall_and_wait()
        arrival = self.publisher._waiting_snapshots[b"waiting"]
        self._request(waiting)
        # Not answered busy, and the request keeps its arrival.
        self.assertFalse(waiting.poll(100, zmq.POLLIN))
        self.assertEqual(dict(self.publisher._waiting_snapshots), {b"waiting": arrival})

    def test_request_that_waited_too_long_is_dropped(self):
        _stalled, waiting = self._stall_and_wait()
        since, _arrived_at = self.publisher._waiting_snapshots[b"waiting"]
        # One round expires the stalled reply, the next drops the request
        # that waited as long.
        logs = self._serve_past_the_idle_timeout(since=since, rounds=2)
        self.assertFalse(self.publisher._pending_snapshots)
        self.assertFalse(self.publisher._waiting_snapshots)
        self.assertIn("expired waiting", logs[-1])
        self.assertFalse(waiting.poll(100, zmq.POLLIN))
        requests = self.publisher.snapshot_stats().requests
        self.assertEqual((requests["ok"], requests["expired"]), (1, 1))

    def test_full_waiting_queue_answers_busy(self):
        _stalled, _waiting = self._stall_and_wait()
        turned_away = self._client(b"turned-away")
        self._request(turned_away)
        self.assertEqual(list(self.publisher._waiting_snapshots), [b"waiting"])
        self.assertTrue(turned_away.poll(1000, zmq.POLLIN))
        _delimiter, header, batch = turned_away.recv_multipart()
        header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
        self.assertEqual(
            (header.status, header.index, header.total),
            (SnapshotStatus.BUSY, 0, 1),
        )
        self.assertEqual(decode(batch).events, [])
        stats = self.publisher.snapshot_stats()
        self.assertEqual((stats.requests["busy"], stats.waiting_requests), (1, 1))

    def test_cursor_is_answered_at_the_pending_limit(self):
        self.publisher.MAX_PENDING_SNAPSHOTS = 1
        stalled = self._client(b"stalled")
        self._request(stalled)
        client = self._client(b"cursor")
        client.send_multipart((b"", CURSOR_REQUEST))
        self.assertTrue(self.publisher._snapshot.poll(1000, zmq.POLLIN))
        self.publisher._service_snapshot()
        self.assertTrue(client.poll(1000, zmq.POLLIN))
        _delimiter, header = client.recv_multipart()
        header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
        self.assertEqual(
            (header.status, header.total, header.cursor), (SnapshotStatus.OK, 0, 0)
        )
        self.assertEqual(list(self.publisher._pending_snapshots), [b"stalled"])

    def test_idle_snapshot_expires_and_releases_its_slot(self):
        self.publisher.MAX_PENDING_SNAPSHOTS = 1
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(waiting)
        self.assertEqual(list(self.publisher._pending_snapshots), [b"stalled"])
        state = self.publisher._pending_snapshots[b"stalled"]
        logs = self._serve_past_the_idle_timeout(since=state.last_progress, rounds=1)
        self.assertNotIn(b"stalled", self.publisher._pending_snapshots)
        self.assertIn("Snapshot expired", logs[0])
        self.assertEqual(self._collect(waiting), list(range(self.CHUNKS)))

    def test_request_that_waited_for_a_slot_shares_the_export_after_a_batch(self):
        # The second request arrived when the stream was at the export's
        # cursor, so that export covers it: once the slot frees it gets the
        # export, instead of waiting out an interval for a new one. A request
        # that arrives after the batch is not covered, and waits.
        self.publisher.MAX_PENDING_SNAPSHOTS = 1
        self.publisher._snapshot_min_interval = 20
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(waiting)
        # A live batch after the export.
        self.publisher._last_seq = 1
        self.publisher._release_export()
        later = self._client(b"later")
        self._request(later)
        self.assertEqual(self._collect(stalled), list(range(self.CHUNKS)))
        self.assertEqual(self._collect(waiting), list(range(self.CHUNKS)))
        self.assertEqual(self.publisher._exported[0], 0)
        # The slot is free again: the later request would start now if it
        # shared the older export, but it waits for the interval.
        for _ in range(3):
            self.publisher._service_snapshot()
        self.assertEqual(list(self.publisher._waiting_snapshots), [b"later"])

    def test_export_is_released_after_a_batch_unless_a_request_shares_it(self):
        client = self._client(b"reader")
        self._request(client)
        self.assertEqual(self.publisher._exported[0], 0)
        self.publisher._last_seq = 1
        self.publisher._release_export()
        self.assertIsNone(self.publisher._exported)


class TestKVEventsConfig(CustomTestCase):
    def test_dynamo_format_refuses_a_snapshot_endpoint(self):
        config = {"publisher": "zmq", "snapshot_endpoint": "tcp://*:5559"}
        KVEventsConfig.from_cli(json.dumps(config))
        KVEventsConfig.from_cli(json.dumps({"publisher": "zmq", "format": "dynamo"}))
        with self.assertRaisesRegex(ValueError, "publisher id"):
            KVEventsConfig.from_cli(json.dumps({**config, "format": "dynamo"}))

    def test_snapshot_min_interval_is_shorter_than_a_request_may_wait(self):
        self.assertEqual(KVEventsConfig().snapshot_min_interval, 1.0)
        for interval in (0, 0.5, 29.9):
            config = KVEventsConfig.from_cli(
                json.dumps({"snapshot_min_interval": interval})
            )
            self.assertEqual(config.snapshot_min_interval, interval)
        for interval in (-1, 30):
            with self.assertRaisesRegex(ValueError, "snapshot_min_interval"):
                KVEventsConfig.from_cli(json.dumps({"snapshot_min_interval": interval}))

    def test_snapshot_max_blocks_is_at_least_one(self):
        self.assertEqual(KVEventsConfig().snapshot_max_blocks, 1_000_000)
        config = KVEventsConfig.from_cli(json.dumps({"snapshot_max_blocks": 1}))
        self.assertEqual(config.snapshot_max_blocks, 1)
        for blocks in (0, -5):
            with self.assertRaisesRegex(ValueError, "snapshot_max_blocks"):
                KVEventsConfig.from_cli(json.dumps({"snapshot_max_blocks": blocks}))


class TestSnapshotDescriptor(CustomTestCase):
    def _describe(self, **config):
        cfg = json.dumps({"publisher": "zmq", "endpoint": "tcp://*:5557", **config})
        args = ServerArgs(model_path="dummy", page_size=16, kv_events_config=cfg)
        return describe_kv_events_publisher(args)

    def test_server_info_advertises_the_snapshot_port(self):
        described = self._describe(snapshot_endpoint="tcp://*:5559")
        self.assertEqual(described["snapshot_endpoint_port_base"], 5559)
        self.assertNotIn("snapshot_endpoint_port_base", self._describe())

    def test_rank_ports_count_up_from_the_advertised_base(self):
        # Rank r's publisher offsets the snapshot endpoint the way it offsets
        # the live and replay ones; /server_info advertises rank 0's port.
        cfg = json.dumps(
            {
                "publisher": "zmq",
                "endpoint": "tcp://*:5557",
                "snapshot_endpoint": "tcp://*:5559",
            }
        )
        args = ServerArgs(
            model_path="dummy", page_size=16, kv_events_config=cfg, dp_size=2
        )
        base = describe_kv_events_publisher(args)["snapshot_endpoint_port_base"]
        for rank in range(2):
            self.assertEqual(
                ZmqEventPublisher.offset_endpoint_port(
                    endpoint="tcp://*:5559", data_parallel_rank=rank
                ),
                f"tcp://*:{base + rank}",
            )

    def test_local_source_reports_each_ranks_snapshot_socket(self):
        # The Rust server reads the snapshot endpoint from this description.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)

        def publisher(rank, **config):
            pub = ZmqEventPublisher(
                attn_dp_rank=rank, endpoint=f"ipc://{tmp}/live", **config
            )
            atexit.unregister(pub.shutdown)
            self.addCleanup(pub.shutdown)
            return pub.describe_local_source(16)

        snap = f"ipc://{tmp}/snap"
        self.assertEqual(
            publisher(rank=0, snapshot_endpoint=snap)["snapshot_endpoint"], snap
        )
        self.assertEqual(
            publisher(rank=1, snapshot_endpoint=snap)["snapshot_endpoint"],
            snap + "_dp1",
        )
        self.assertNotIn("snapshot_endpoint", publisher(2))


def random_batches(rng, steps):
    """Event batches like a radix cache emits: chains that grow and shrink."""
    live = {}  # block hash -> medium set, as the engine holds it
    inputs = {}  # block hash -> (parent, tokens)
    next_hash = iter(range(1, 1 << 30))
    batches = []
    for _ in range(steps):
        events = []
        for _ in range(rng.randint(1, 4)):
            roll = rng.random()
            if roll < 0.55 or not live:
                parent = rng.choice([None, *live]) if live else None
                count = rng.randint(1, 3)
                hashes = [next(next_hash) for _ in range(count)]
                medium = rng.choice([GPU, GPU, CPU])
                tokens = [rng.randint(0, 50000) for _ in range(count * 4)]
                events.append(
                    BlockStored(
                        block_hashes=hashes,
                        parent_block_hash=parent,
                        token_ids=tokens,
                        block_size=4,
                        lora_id=None,
                        medium=medium,
                        session_id=rng.choice([None, "s1"]),
                    )
                )
                for i, block_hash in enumerate(hashes):
                    live[block_hash] = {medium}
                    inputs[block_hash] = (parent, tokens[i * 4 : (i + 1) * 4])
                    parent = block_hash
            elif roll < 0.70:
                # The same block reaches a second tier, or is stored again.
                block_hash = rng.choice(list(live))
                medium = rng.choice([GPU, CPU])
                parent, tokens = inputs[block_hash]
                events.append(
                    BlockStored(
                        block_hashes=[block_hash],
                        parent_block_hash=parent,
                        token_ids=tokens,
                        block_size=4,
                        lora_id=None,
                        medium=medium,
                    )
                )
                live[block_hash].add(medium)
            elif roll < 0.97:
                picked = rng.sample(list(live), min(len(live), rng.randint(1, 3)))
                medium = rng.choice([GPU, CPU, None])
                events.append(BlockRemoved(block_hashes=picked, medium=medium))
                for block_hash in picked:
                    if medium is None:
                        live[block_hash].clear()
                    else:
                        live[block_hash].discard(medium)
                    if not live[block_hash]:
                        del live[block_hash]
            else:
                events.append(AllBlocksCleared())
                live.clear()
        batches.append(KVEventBatch(ts=0.0, events=events, attn_dp_rank=0))
    return batches


def decode(frame):
    return msgspec.msgpack.decode(frame, type=KVEventBatch)


def device_store(*block_hashes):
    """A device store of one-token blocks, each token its block's hash."""
    return BlockStored(
        block_hashes=list(block_hashes),
        parent_block_hash=None,
        token_ids=list(block_hashes),
        block_size=1,
        lora_id=None,
        medium=GPU,
    )


def misaligned_store():
    """A store whose tokens do not fill its blocks; the shadow refuses it."""
    return BlockStored(
        block_hashes=[1, 2],
        parent_block_hash=None,
        token_ids=[1, 2, 3],
        block_size=2,
        lora_id=None,
    )


if __name__ == "__main__":
    unittest.main()

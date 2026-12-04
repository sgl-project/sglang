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
import unittest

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
    KVSnapshotHeader,
    StorageMedium,
    ZmqEventPublisher,
    _pack_batch_frame,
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
# and the topic): [format 1, available, cursor 1, index 0, total 1, ...].
FIXTURE_HEADER_PREFIX = bytes.fromhex("9701c3010001")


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


class TestPackBatchFrame(CustomTestCase):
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
                frame = _pack_batch_frame(
                    encoder.encode(batch.ts),
                    [encoder.encode(event) for event in batch.events],
                    encoder.encode(batch.attn_dp_rank),
                )
                self.assertEqual(frame, encoder.encode(batch), (count, rank))
                publisher_id = bytes(range(16))
                frame = _pack_batch_frame(
                    encoder.encode(batch.ts),
                    [encoder.encode(event) for event in batch.events],
                    encoder.encode(batch.attn_dp_rank),
                    encoder.encode(publisher_id),
                )
                self.assertEqual(
                    frame,
                    encoder.encode(
                        (batch.ts, batch.events, batch.attn_dp_rank, publisher_id)
                    ),
                    (count, rank),
                )


class TestKVCacheShadow(CustomTestCase):
    def _fold(self, shadow, batches):
        encoder = msgspec.msgpack.Encoder()
        for batch in batches:
            for event in batch.events:
                shadow.apply(event, encoder.encode(event))

    def _export(self, shadow):
        decoder = msgspec.msgpack.Decoder(BlockStored)
        return [decoder.decode(piece) for piece in shadow.export()]

    def test_snapshot_rebuilds_what_the_stream_built(self):
        for seed in range(200):
            rng = random.Random(seed)
            batches = random_batches(rng, rng.randint(1, 60))
            followed = Index()
            shadow = KVCacheShadow()
            for batch in batches:
                followed.apply(batch.events)
            self._fold(shadow, batches)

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

        shadow = KVCacheShadow()
        events = [store(), store(), BlockRemoved(block_hashes=[7001], medium=GPU)]
        self._fold(shadow, [KVEventBatch(ts=0.0, events=events)])
        counts = {}
        for s in self._export(shadow):
            for block_hash in s.block_hashes:
                counts[block_hash] = counts.get(block_hash, 0) + 1
        self.assertEqual(counts, {7000: 2, 7001: 1})
        self._fold(
            shadow,
            [
                KVEventBatch(
                    ts=0.0,
                    events=[
                        BlockRemoved(block_hashes=[7001], medium=GPU),
                        BlockRemoved(block_hashes=[7000], medium=GPU),
                    ],
                )
            ],
        )
        self.assertEqual([s.block_hashes for s in self._export(shadow)], [[7000]])

    def test_events_of_another_owner_are_left_out(self):
        # A storage backend's residency (ownership "kvcr") rides the same
        # stream; its removal must not take the engine's own copy.
        shadow = KVCacheShadow()
        page = dict(token_ids=list(range(16)), block_size=16, lora_id=None)
        self._fold(
            shadow,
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

        shadow = KVCacheShadow()
        events = [
            store([1, 2, 3], None),
            store([3], 2),
            BlockRemoved(block_hashes=[2], medium=GPU),
            BlockRemoved(block_hashes=[3], medium=GPU),
            BlockRemoved(block_hashes=[3], medium=GPU),
        ]
        self._fold(shadow, [KVEventBatch(ts=0.0, events=events)])
        self.assertEqual([s.block_hashes for s in self._export(shadow)], [[1]])

    def test_parent_stored_again_under_a_living_child(self):
        def store(block_hash, parent):
            return BlockStored(
                block_hashes=[block_hash],
                parent_block_hash=parent,
                token_ids=[block_hash],
                block_size=1,
                lora_id=None,
                medium=GPU,
            )

        shadow = KVCacheShadow()
        batch = KVEventBatch(
            ts=0.0,
            events=[
                store(1, None),
                store(2, 1),
                store(3, 2),
                BlockRemoved(block_hashes=[1], medium=GPU),
                store(1, None),
            ],
        )
        self._fold(shadow, [batch])
        order = [s.block_hashes[0] for s in self._export(shadow)]
        self.assertEqual(order, [1, 2, 3])

    def test_runs_left_out_of_an_export_are_logged(self):
        def store(block_hash, parent):
            return BlockStored(
                block_hashes=[block_hash],
                parent_block_hash=parent,
                token_ids=[block_hash],
                block_size=1,
                lora_id=None,
                medium=GPU,
            )

        # Each run's parent is in the other: neither can go first.
        shadow = KVCacheShadow()
        self._fold(shadow, [KVEventBatch(ts=0.0, events=[store(1, 2), store(2, 1)])])
        with self.assertLogs("sglang.srt.disaggregation.kv_events", "WARNING") as logs:
            self.assertEqual(shadow.export(), [])
        self.assertIn("exported 0 of 2", logs.output[0])

    def test_enum_medium_and_missing_medium_share_the_device_entry(self):
        shadow = KVCacheShadow()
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
        self._fold(shadow, [KVEventBatch(ts=0.0, events=events)])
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
        shadow.apply(store, encoder.encode(store))
        # Untouched, the run is exported as the bytes that were published.
        self.assertEqual(shadow.export(), [encoder.encode(store)])
        # The engine evicts from the tail: the run is trimmed, not split.
        shadow.apply(BlockRemoved(block_hashes=[5, 4], medium=GPU), b"")
        self.assertEqual(
            [
                (s.block_hashes, s.parent_block_hash, s.token_ids)
                for s in self._export(shadow)
            ],
            [([1, 2, 3], None, [0, 1, 2, 3, 4, 5])],
        )
        # A removal inside a run splits it; the rest keeps its parent link.
        shadow.apply(BlockRemoved(block_hashes=[2], medium=GPU), b"")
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
        published = store([1, 2, 3], None, [1, 2, 3, 4, 5, 6], spans)
        shadow = KVCacheShadow()
        shadow.apply(published, encoder.encode(published))
        # A removal inside the run splits it; each part keeps its own spans.
        shadow.apply(BlockRemoved(block_hashes=[2], medium=GPU), b"")
        self.assertEqual(
            shadow.export(),
            [
                encoder.encode(store([1], None, [1, 2], spans[:1])),
                encoder.encode(store([3], 2, [5, 6], spans[2:])),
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
            shadow.apply(store, encoder.encode(store))
            expected = msgspec.structs.replace(store, session_id=None)
            self.assertEqual(shadow.export(), [encoder.encode(expected)])
            shadow.apply(BlockRemoved(block_hashes=[2], medium=GPU), b"")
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
        shadow.apply(store([1, 2], pairs), encoder.encode(store([1, 2], pairs)))
        shadow.apply(BlockRemoved(block_hashes=[2], medium=GPU), b"")
        self.assertEqual(shadow.export(), [encoder.encode(store([1], pairs[:2]))])
        shadow.apply(BlockRemoved(block_hashes=[1], medium=GPU), b"")
        self.assertEqual(len(shadow), 0)

    def test_misaligned_tokens_are_rejected(self):
        shadow = KVCacheShadow()
        event = BlockStored(
            block_hashes=[1, 2],
            parent_block_hash=None,
            token_ids=[1, 2, 3],
            block_size=2,
            lora_id=None,
        )
        with self.assertRaises(ValueError):
            shadow.apply(event, b"")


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

    def _request(self, request=SNAPSHOT_REQUEST):
        """The cursor of a snapshot and its batches, None when unavailable.

        Each message is [delimiter, KVSnapshotHeader, KVEventBatch]; the
        headers number the chunks and agree on everything else.
        """
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(self.snapshot)
        dealer.send_multipart([b"", request])
        first, chunks = None, []
        while True:
            delimiter, header, payload = dealer.recv_multipart()
            self.assertEqual(delimiter, b"")
            header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
            first = first or header
            self.assertEqual(header.format, SNAPSHOT_FORMAT)
            self.assertEqual(
                (header.available, header.cursor, header.total, header.index),
                (first.available, first.cursor, first.total, len(chunks)),
            )
            chunks.append(decode(payload))
            if len(chunks) == header.total:
                break
        if not first.available:
            self.assertEqual([chunk.events for chunk in chunks], [[]])
            return first.cursor, None
        return first.cursor, chunks

    def _recv(self, sub):
        _topic, seq, payload = sub.recv_multipart()
        return int.from_bytes(seq, "big"), decode(payload)

    def _first_seq(self, publisher, sub):
        """Publish empty batches until one arrives; its sequence number."""
        sub.setsockopt(zmq.RCVTIMEO, 100)
        for _ in range(100):
            publisher.publish(KVEventBatch(ts=0.0, events=[]))
            try:
                seq, _ = self._recv(sub)
                break
            except zmq.Again:
                continue
        else:
            self.fail("no live batch arrived")
        sub.setsockopt(zmq.RCVTIMEO, 5000)
        return seq

    def _replay(self, start):
        """Payloads the replay socket returns from sequence ``start`` on."""
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(self.replay)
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
        first_seq = self._first_seq(publisher, sub)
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

        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(self.snapshot)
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
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(self.snapshot)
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
        dealer = self.ctx.socket(zmq.DEALER)
        self.addCleanup(dealer.close, 0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(self.snapshot)
        dealer.send_multipart([b"", SNAPSHOT_REQUEST])
        _delimiter, header, _batch = dealer.recv_multipart()
        header = msgspec.msgpack.decode(header, type=KVSnapshotHeader)
        self.assertEqual(header.topic, "kv@TestModel")
        sub = self._subscribe()
        self._first_seq(publisher, sub)
        publisher.publish(decode(FIXTURE_BATCHES[1]))
        topic, _seq, _payload = sub.recv_multipart()
        self.assertEqual(topic.decode(), header.topic)

    def test_cursor_request_reports_the_stream_without_an_export(self):
        publisher = self._publisher(
            snapshot_endpoint=self.snapshot, topic="kv@TestModel"
        )
        before = self._cursor()
        self.assertEqual(
            (before.available, before.cursor, before.index, before.total),
            (True, -1, 0, 0),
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
        seen = self._first_seq(publisher, sub)
        sub.close(0)
        publisher.publish(decode(FIXTURE_BATCHES[0]))
        publisher._event_queue.join()
        self.assertEqual(self._cursor().cursor, seen + 1)

    def test_cursor_reports_unavailable_after_the_shadow_failed(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        publisher._shadow = None
        header = self._cursor()
        self.assertEqual(
            (header.available, header.cursor, header.total), (False, -1, 0)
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
        batches = random_batches(rng, 300)
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        first_seq = self._first_seq(publisher, sub)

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
        bad = BlockStored(
            block_hashes=[1, 2],
            parent_block_hash=None,
            token_ids=[1, 2, 3],
            block_size=2,
            lora_id=None,
        )
        # Publish until the subscription is in place.
        sub.setsockopt(zmq.RCVTIMEO, 100)
        for _ in range(100):
            publisher.publish(KVEventBatch(ts=0.0, events=[bad]))
            try:
                _, batch = self._recv(sub)
                break
            except zmq.Again:
                continue
        else:
            self.fail("no live batch arrived")
        self.assertEqual(batch.events[0].block_hashes, [1, 2])
        _cursor, chunks = self._request()
        self.assertIsNone(chunks)

    def test_requests_at_one_cursor_share_one_export(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        self._first_seq(publisher, sub)
        export = publisher._shadow.export
        calls = []

        def counting():
            calls.append(None)
            return export()

        publisher._shadow.export = counting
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

    def test_failed_export_answers_unavailable_and_live_goes_on(self):
        publisher = self._publisher(snapshot_endpoint=self.snapshot)
        sub = self._subscribe()
        first_seq = self._first_seq(publisher, sub)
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
                ZmqEventPublisher.offset_endpoint_port("tcp://*:5559", rank),
                f"tcp://*:{base + rank}",
            )

    def test_local_source_reports_each_ranks_snapshot_socket(self):
        # The Rust server reads the snapshot endpoint from this description.
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)

        def publisher(rank, **config):
            pub = ZmqEventPublisher(rank, endpoint=f"ipc://{tmp}/live", **config)
            atexit.unregister(pub.shutdown)
            self.addCleanup(pub.shutdown)
            return pub.describe_local_source(16)

        snap = f"ipc://{tmp}/snap"
        self.assertEqual(
            publisher(0, snapshot_endpoint=snap)["snapshot_endpoint"], snap
        )
        self.assertEqual(
            publisher(1, snapshot_endpoint=snap)["snapshot_endpoint"], snap + "_dp1"
        )
        self.assertNotIn("snapshot_endpoint", publisher(2))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for srt/disaggregation/kv_events KV-event publisher rank selection.

Covers the data-parallel rank used to offset each scheduler's KV-event
publisher port, across pure DP, DP-attention, and single-replica modes. The
port offset must make every independent KV cache publish on a distinct port so
the router can subscribe per replica (the `dp_size` it reads from
`/server_info`).
"""

import atexit
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from collections import OrderedDict, deque
from queue import Queue
from typing import get_args, get_type_hints
from unittest.mock import patch

import msgspec
import zmq

from sglang.srt.disaggregation.kv_events import (
    SNAPSHOT_REQUEST,
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    EventBatch,
    EventPublisherFactory,
    KVCacheShadow,
    KVEventBatch,
    KVEventsConfig,
    KVSnapshotHeader,
    StorageMedium,
    ZmqEventPublisher,
    kv_event_namespace_seed,
    namespaced_block_hash,
)
from sglang.srt.utils.network import get_free_port
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

RUST_KV_EVENT_BATCH_FIXTURE = os.path.join(
    os.path.dirname(__file__),
    *[os.pardir] * 4,
    "rust/sglang-server/testdata/kv_event_batch.hex",
)


class TestLocalKvEventSource(CustomTestCase):
    def _publisher(self, attn_dp_rank=0, local_relay=False, **config):
        publisher = EventPublisherFactory.create(
            json.dumps({"publisher": "zmq", **config}),
            attn_dp_rank=attn_dp_rank,
            local_relay=local_relay,
        )
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher.shutdown)
        return publisher

    def test_advertised_source_delivers_events(self):
        for host, bind, topic in (("*", None, "kv"), ("127.0.0.1", True, "")):
            with self.subTest(host=host):
                # A ZMQ probe socket releases its port asynchronously, so the
                # publisher could race it; a plain socket closes synchronously.
                port = get_free_port()
                publisher = self._publisher(
                    attn_dp_rank=4,
                    endpoint=f"tcp://{host}:{port - 4}",
                    bind=bind,
                    topic=topic,
                )
                source = publisher.describe_local_source(64)
                self.assertEqual(
                    source,
                    dict(
                        dp_rank=4,
                        endpoint=f"tcp://127.0.0.1:{port}",
                        topic=topic,
                        block_size=64,
                    ),
                )
                self._assert_event_received(publisher, source)

    def test_wildcard_bind_reports_the_advertised_host(self):
        port = get_free_port()
        publisher = self._publisher(endpoint=f"tcp://*:{port}")
        self.assertEqual(
            publisher.describe_local_source(64, advertise_host="10.1.2.3")["endpoint"],
            f"tcp://10.1.2.3:{port}",
        )
        self.assertEqual(
            publisher.describe_local_source(64)["endpoint"], f"tcp://127.0.0.1:{port}"
        )

    def _assert_event_received(self, publisher, source):
        with zmq.Context() as context, context.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt_string(zmq.SUBSCRIBE, source["topic"])
            subscriber.connect(source["endpoint"])
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                publisher.publish(KVEventBatch(ts=1.0, events=[AllBlocksCleared()]))
                if subscriber.poll(100):
                    topic, _, payload = subscriber.recv_multipart()
                    self.assertEqual(topic, source["topic"].encode())
                    batch = msgspec.msgpack.decode(payload, type=KVEventBatch)
                    self.assertEqual(batch.attn_dp_rank, source["dp_rank"])
                    self.assertEqual(batch.events, [AllBlocksCleared()])
                    break
            else:
                self.fail("No event received from the advertised local source")

    def test_private_socket_carries_the_stream_for_the_rust_server(self):
        """The private socket the Rust server relays carries the published batches;
        only a publishing zmq publisher binds it."""
        for config in (None, json.dumps({"publisher": "null"})):
            off = EventPublisherFactory.create(config, local_relay=True)
            self.assertIsNone(off.local_relay_endpoint())

        publisher = self._publisher(local_relay=True, endpoint="inproc://kv-relay-test")
        relay = {
            "endpoint": publisher.local_relay_endpoint(),
            "topic": "",
            "dp_rank": 0,
        }
        self._assert_event_received(publisher, relay)

    def test_relay_socket_that_cannot_bind_leaves_the_launch_running(self):
        """A TMPDIR too long for a socket path turns off only the gRPC stream."""
        long_tmpdir = os.path.join(tempfile.mkdtemp(), "d" * 120)
        os.mkdir(long_tmpdir)
        self.addCleanup(shutil.rmtree, os.path.dirname(long_tmpdir))
        with patch.object(tempfile, "tempdir", long_tmpdir):
            publisher = self._publisher(
                local_relay=True, endpoint="inproc://kv-relay-too-long"
            )
        self.assertIsNone(publisher.local_relay_endpoint())
        self.assertEqual(os.listdir(long_tmpdir), [])


class TestShutdown(CustomTestCase):
    def test_full_queue_does_not_skip_socket_cleanup(self):
        with patch.object(threading.Thread, "start"):
            publisher = ZmqEventPublisher(
                attn_dp_rank=0,
                endpoint="inproc://kv-shutdown-test",
                max_queue_size=1,
                local_relay=True,
            )
        atexit.unregister(publisher.shutdown)
        publisher.publish(KVEventBatch(ts=1.0, events=[]))
        publisher.shutdown()
        self.assertTrue(publisher._pub.closed)
        self.assertFalse(os.path.exists(publisher._relay_endpoint[len("ipc://") :]))


class TestBlockStoredWireFormat(CustomTestCase):
    def test_request_cache_salt_distinguishes_omitted_from_unsalted(self):
        for salt in (msgspec.UNSET, None, "tenant-a"):
            with self.subTest(salt=salt):
                event = self._event()
                event.request_cache_salt = salt
                payload = msgspec.msgpack.encode(event)
                decoded = msgspec.msgpack.decode(payload)
                self.assertEqual(
                    "request_cache_salt" in decoded, salt is not msgspec.UNSET
                )
                if salt is not msgspec.UNSET:
                    self.assertEqual(decoded["request_cache_salt"], salt)
                self.assertEqual(
                    msgspec.msgpack.decode(
                        payload, type=BlockStored
                    ).request_cache_salt,
                    salt,
                )

    def _event(self, **extra):
        return BlockStored(
            block_hashes=[123],
            parent_block_hash=None,
            token_ids=[1, 2],
            block_size=2,
            lora_id=None,
            medium=StorageMedium.GPU,
            **extra,
        )

    def test_one_decoder_reads_a_mixed_batch(self):
        batch = KVEventBatch(
            ts=1.0,
            events=[
                self._event(),
                self._event(cache_salt="tenant-a"),
                self._event(session_id="session-a"),
                BlockRemoved(block_hashes=[123], medium=StorageMedium.GPU),
                AllBlocksCleared(),
            ],
        )
        round_tripped = msgspec.msgpack.decode(
            msgspec.msgpack.encode(batch), type=KVEventBatch
        )
        stored = round_tripped.events[:3]
        self.assertEqual([e.cache_salt for e in stored], [None, "tenant-a", None])
        self.assertEqual([e.session_id for e in stored], [None, None, "session-a"])
        self.assertIsInstance(round_tripped.events[3], BlockRemoved)
        self.assertIsInstance(round_tripped.events[4], AllBlocksCleared)

    def test_ownership_is_an_optional_map_key(self):
        """Framework events omit it; backend-owned events name their owner."""
        framework = [
            self._event(),
            BlockRemoved(block_hashes=[123], medium=StorageMedium.GPU),
            AllBlocksCleared(),
        ]
        owned = [
            msgspec.structs.replace(
                self._event(), medium=StorageMedium.CPU, ownership="kvcr"
            ),
            BlockRemoved(
                block_hashes=[123], medium=StorageMedium.CPU, ownership="kvcr"
            ),
        ]
        for event in framework:
            encoded = msgspec.msgpack.decode(msgspec.msgpack.encode(event))
            self.assertNotIn("ownership", encoded)
        batch = msgspec.msgpack.decode(
            msgspec.msgpack.encode(KVEventBatch(ts=1.0, events=framework + owned)),
            type=KVEventBatch,
        )
        self.assertEqual(
            [getattr(event, "ownership", None) for event in batch.events],
            [None, None, None, "kvcr", "kvcr"],
        )


class TestRustServerDecodedFields(CustomTestCase):
    def test_event_fields_match_the_rust_server_decoder(self):
        """A new event type fails the Rust server's decoder (kv_events/wire.rs), a new
        field is dropped: add both there, in kv_events.proto and in the fixture. The
        router decodes the same bytes in sgl-router/src/state/kv_events/wire.rs and
        sgl-router/sgl-kv-indexer/src/bridge.rs."""
        self.assertEqual(EventBatch.__struct_fields__, ("ts", "events", "attn_dp_rank"))
        (events,) = get_args(get_type_hints(KVEventBatch)["events"])
        self.assertEqual(
            {
                event.__struct_config__.tag: event.__struct_fields__
                for event in get_args(events)
            },
            {
                "BlockStored": (
                    "block_hashes",
                    "parent_block_hash",
                    "token_ids",
                    "block_size",
                    "lora_id",
                    "medium",
                    "cache_salt",
                    "session_id",
                    "lora_name",
                    "mm_routing_spans",
                    "request_cache_salt",
                    "ownership",
                ),
                "BlockRemoved": ("block_hashes", "medium", "ownership"),
                "AllBlocksCleared": (),
            },
        )
        batch = KVEventBatch(
            ts=1.5,
            attn_dp_rank=3,
            events=[
                BlockStored(
                    block_hashes=[-7, 2**62],
                    parent_block_hash=-1,
                    token_ids=[1, 2, 2**40, 3],
                    block_size=2,
                    lora_id=5,
                    medium=StorageMedium.CPU,
                    cache_salt="salt",
                    session_id="session",
                    lora_name="adapter",
                    mm_routing_spans=[[(0, 1, "image")], []],
                    request_cache_salt="request",
                    ownership="kvcr",
                ),
                # An EAGLE page: (token, next token) pairs.
                BlockStored(
                    block_hashes=[11],
                    parent_block_hash=None,
                    token_ids=[(1, 2), (2, 3)],
                    block_size=2,
                    lora_id=None,
                    request_cache_salt=None,
                ),
                BlockRemoved(
                    block_hashes=[-7], medium=StorageMedium.GPU, ownership="kvcr"
                ),
                AllBlocksCleared(),
            ],
        )
        with open(RUST_KV_EVENT_BATCH_FIXTURE) as fixture:
            self.assertEqual(
                msgspec.msgpack.encode(batch).hex(), fixture.read().strip()
            )


class TestNamespacedBlockHash(CustomTestCase):
    def test_values_are_pinned(self):
        # Rust has its own copy of this function, and its test uses the same
        # values. Thus the two copies must give the same hashes, and the hashes
        # must not change.
        seed = kv_event_namespace_seed(extra_key="lora-a", cache_salt=None)
        self.assertEqual(
            namespaced_block_hash(123, namespace_seed=seed), 9220659119954863560
        )
        self.assertEqual(
            namespaced_block_hash(-5, namespace_seed=seed), -1810974732006142875
        )

    def test_bidir_extra_key_preserves_causal_and_isolates_default_kv_events(self):
        import sys
        import types
        from array import array
        from types import SimpleNamespace

        from sglang.srt.disaggregation.kv_events import (
            _escape_causal_extra_key,
            _is_bidir_extra_key,
            _unescape_causal_extra_key,
        )
        from sglang.srt.managers.req import Req
        from sglang.srt.mem_cache.events import (
            KvEventLoraNames,
            event_namespace_seed,
        )
        from sglang.srt.sampling.sampling_params import SamplingParams

        # Printable causal extra_key values stay unchanged across upgrades.
        for key in ("bidirectional-translation", "bidir", "bidir-foo"):
            req = Req(
                rid=f"c-{key}",
                origin_input_text="",
                origin_input_ids=array("q", [1, 2, 3]),
                sampling_params=SamplingParams(),
                extra_key=key,
                bidir_prefix_len=-1,
            )
            self.assertEqual(req.extra_key, key)
            self.assertFalse(_is_bidir_extra_key(req.extra_key))

        # Adversarial control-prefixed causal keys escape injectively and invert.
        raw_ctrl = "\x1fsglang_bidir:abcd|0|"
        escaped = _escape_causal_extra_key(raw_ctrl)
        self.assertFalse(_is_bidir_extra_key(escaped))
        self.assertEqual(_unescape_causal_extra_key(escaped), raw_ctrl)

        bidir_req = Req(
            rid="b-1",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2, 3, 4]),
            sampling_params=SamplingParams(),
            extra_key="bidirectional-translation",
            bidir_prefix_len=4,
        )
        self.assertTrue(_is_bidir_extra_key(bidir_req.extra_key))

        lora_names = KvEventLoraNames()
        causal_seed = event_namespace_seed(
            extra_key=None,
            cache_salt=None,
            dynamo_format=False,
            lora_names=lora_names,
        )
        bidir_seed = event_namespace_seed(
            extra_key=bidir_req.extra_key,
            cache_salt=None,
            dynamo_format=False,
            lora_names=lora_names,
        )
        self.assertIsNone(causal_seed)
        self.assertIsNotNone(bidir_seed)
        self.assertNotEqual(
            namespaced_block_hash(block_hash=123, namespace_seed=bidir_seed),
            namespaced_block_hash(block_hash=123, namespace_seed=causal_seed),
        )

        # Rust adapter default-format events mirror event_namespace_seed.
        fake_ext = types.ModuleType("sglang.srt.mem_cache.rust_tree_core.extension")
        fake_ext.bindings = SimpleNamespace()
        with patch.dict(
            sys.modules, {"sglang.srt.mem_cache.rust_tree_core.extension": fake_ext}
        ):
            from sglang.srt.mem_cache.rust_tree_core.adapter import (
                _kv_event_from_tagged,
            )

            def convert_event(event):
                return _kv_event_from_tagged(
                    event=event, lora_names=lora_names, dynamo_format=False
                )

            stored_c = convert_event(
                ("block_stored", [123], None, [1, 2], 2, "GPU", None, None, None)
            )
            stored_b = convert_event(
                (
                    "block_stored",
                    [123],
                    None,
                    [1, 2],
                    2,
                    "GPU",
                    None,
                    None,
                    bidir_req.extra_key,
                )
            )
            removed_c = convert_event(("block_removed", [123], "GPU", None))
            removed_b = convert_event(
                ("block_removed", [123], "GPU", bidir_req.extra_key)
            )
        self.assertEqual(stored_c.block_hashes, [123])
        self.assertEqual(removed_c.block_hashes, [123])
        self.assertEqual(
            stored_b.block_hashes,
            [namespaced_block_hash(block_hash=123, namespace_seed=bidir_seed)],
        )
        self.assertEqual(removed_b.block_hashes, stored_b.block_hashes)

        # LoRA table keeps one normalized entry across distinct bidir states.
        lora_id = "a" * 32
        b1 = Req(
            rid="bl1",
            origin_input_text="",
            origin_input_ids=array("q", [1, 2]),
            sampling_params=SamplingParams(),
            lora_id=lora_id,
            bidir_prefix_len=2,
        )
        b2 = Req(
            rid="bl2",
            origin_input_text="",
            origin_input_ids=array("q", [3, 4]),
            sampling_params=SamplingParams(),
            lora_id=lora_id,
            bidir_prefix_len=2,
        )
        from sglang.srt.runtime_context import get_parallel

        lora_names.register(req=b1, lora_name="adapter-x")
        self.assertEqual(lora_names.get(b2.extra_key), "adapter-x")
        with get_parallel().override(tp_rank=0):
            b1.set_finish_with_abort("aborted")
        self.assertEqual(b1.extra_key, lora_id)


class TestReplay(CustomTestCase):
    def test_router_serves_buffered_batches_then_end_seq(self):
        # The router's DEALER client relies on this exact framing.
        replay = f"tcp://127.0.0.1:{get_free_port()}"
        publisher = ZmqEventPublisher(
            attn_dp_rank=0,
            endpoint="inproc://kv-replay-test",
            replay_endpoint=replay,
            topic="kv@prefill@model",
        )
        dealer = zmq.Context.instance().socket(zmq.DEALER)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(replay)
        try:
            for _ in range(3):
                publisher.publish(KVEventBatch(ts=1.0, events=[AllBlocksCleared()]))
            publisher._event_queue.join()
            dealer.send_multipart([b"", (1).to_bytes(8, "big")])
            frames = [dealer.recv_multipart() for _ in range(3)]
        finally:
            dealer.close(linger=0)
            publisher.shutdown()
        self.assertEqual([len(f) for f in frames], [4, 4, 4])
        seqs = [int.from_bytes(f[2], "big", signed=True) for f in frames]
        self.assertEqual(seqs, [1, 2, -1])
        self.assertEqual([f[0] for f in frames], [b""] * 3)
        self.assertEqual([f[1] for f in frames], [b"kv@prefill@model"] * 2 + [b""])
        for frame in frames[:2]:
            batch = msgspec.msgpack.decode(frame[3], type=KVEventBatch)
            self.assertEqual(batch.events, [AllBlocksCleared()])
            self.assertEqual(batch.attn_dp_rank, 0)
        self.assertEqual(frames[2][3], b"")

    def test_publisher_without_replay_endpoint_keeps_no_history(self):
        """Only the replay endpoint reads past batches; without one,
        publishing must not retain them."""
        publisher = ZmqEventPublisher(
            attn_dp_rank=0, endpoint="inproc://kv-no-replay-test"
        )
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher.shutdown)
        for _ in range(3):
            publisher.publish(KVEventBatch(ts=1.0, events=[AllBlocksCleared()]))
        publisher._event_queue.join()
        self.assertEqual(len(publisher._buffer), 0)


class TestZmqReplayBackpressure(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.ctx = zmq.Context()
        self.addCleanup(self.ctx.destroy, linger=0)
        # Exercise the real socket setup and replay loop on the test thread.
        self.publisher = ZmqEventPublisher.__new__(ZmqEventPublisher)
        self.publisher._ctx = self.ctx
        self.publisher._pub = None
        self.publisher._replay = None
        self.publisher._endpoint = "inproc://live"
        self.publisher._replay_endpoint = "inproc://replay"
        self.publisher._hwm = 100
        self.publisher._local_relay = False
        self.publisher._relay_endpoint = None
        self.publisher._relay_dir = None
        self.publisher._bind = None
        self.publisher._topic_bytes = b"kv@prefill@model"
        self.publisher._buffer = deque(maxlen=1024)
        self.publisher._pending_replays = OrderedDict()
        self.publisher._waiting_replays = OrderedDict()
        socket_factory = zmq.Context.socket

        def low_hwm_socket(context, socket_type):
            socket = socket_factory(context, socket_type)
            if socket_type == zmq.ROUTER:
                socket.setsockopt(zmq.SNDHWM, 1)
            return socket

        with patch.object(zmq.Context, "socket", low_hwm_socket):
            self.publisher._socket_setup()

    def _client(self, identity=b"reader"):
        client = self.ctx.socket(zmq.DEALER)
        client.setsockopt(zmq.IDENTITY, identity)
        client.setsockopt(zmq.RCVHWM, 1)
        client.connect("inproc://replay")
        return client

    def _request(self, client, start=0):
        client.send_multipart((b"", start.to_bytes(8, "big")))
        self.assertTrue(self.publisher._replay.poll(1000, zmq.POLLIN))
        self.publisher._service_replay()

    def _collect(self, client):
        frames = []
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            while client.poll(0, zmq.POLLIN):
                message = client.recv_multipart()
                frames.append(message)
                if message == [b"", b"", self.publisher.END_SEQ, b""]:
                    return frames
            self.publisher._service_replay()
            client.poll(1, zmq.POLLIN)
        self.fail("Replay did not deliver its terminal marker")

    def _close_and_wait_for_release(self, client):
        """Close ``client`` and serve the replay socket for up to a second,
        until no replay is pending."""
        client.close(linger=0)
        deadline = time.monotonic() + 1
        while self.publisher._pending_replays and time.monotonic() < deadline:
            self.publisher._service_replay()
            time.sleep(0.001)

    def test_full_queue_retries_tail_and_pins_requested_history(self):
        batches = [(seq, f"batch-{seq}".encode()) for seq in range(1024)]
        self.publisher._buffer.extend(batches)
        client = self._client()
        self._request(client)
        self.assertIn(b"reader", self.publisher._pending_replays)

        # New live events can evict every original batch during a slow replay.
        self.publisher._buffer.extend((seq, b"new") for seq in range(1024, 2048))
        frames = self._collect(client)
        self.assertEqual(
            frames,
            [
                [b"", self.publisher._topic_bytes, seq.to_bytes(8, "big"), payload]
                for seq, payload in batches
            ]
            + [[b"", b"", self.publisher.END_SEQ, b""]],
        )
        self.assertFalse(self.publisher._pending_replays)

    def test_terminal_marker_is_retried_when_queue_is_full(self):
        # Inproc capacity is the sender HWM + receiver HWM, both set to one.
        self.publisher._buffer.extend([(0, b"first"), (1, b"second")])
        client = self._client()
        self._request(client)
        self.assertIn(b"reader", self.publisher._pending_replays)
        self.assertFalse(self.publisher._pending_replays[b"reader"].batches)
        self.assertEqual(
            self._collect(client),
            [
                [b"", self.publisher._topic_bytes, (0).to_bytes(8, "big"), b"first"],
                [b"", self.publisher._topic_bytes, (1).to_bytes(8, "big"), b"second"],
                [b"", b"", self.publisher.END_SEQ, b""],
            ],
        )

    def test_stalled_reader_does_not_block_another_reader(self):
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        stalled = self._client(b"stalled")
        self._request(stalled)
        healthy = self._client(b"healthy")
        self._request(healthy)
        frames = self._collect(healthy)
        self.assertEqual(len(frames), 17)
        self.assertEqual(
            [int.from_bytes(frame[2], "big") for frame in frames[:-1]],
            list(range(16)),
        )
        self.assertIn(b"stalled", self.publisher._pending_replays)

    def test_stalled_replay_does_not_block_live_publication(self):
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        client = self._client()
        self._request(client)
        subscriber = self.ctx.socket(zmq.SUB)
        subscriber.setsockopt(zmq.SUBSCRIBE, b"")
        subscriber.connect("inproc://live")
        publisher = self.publisher
        publisher._running = True
        publisher._seq_gen = iter([16])
        publisher._topic_bytes = b""
        publisher._event_queue = Queue()
        publisher._event_queue.put(KVEventBatch(ts=1.0, events=[]))
        publisher._event_queue.put(None)
        publisher._publisher_thread()
        self.assertTrue(subscriber.poll(1000, zmq.POLLIN))
        frames = subscriber.recv_multipart()
        self.assertEqual(frames[:2], [b"", (16).to_bytes(8, "big")])
        self.assertEqual(msgspec.msgpack.decode(frames[2], type=KVEventBatch).ts, 1.0)
        self.assertIn(b"reader", publisher._pending_replays)

    def test_send_budget_yields_before_finishing_replay(self):
        self.publisher.REPLAY_SEND_BUDGET = 1
        self.publisher._buffer.extend([(0, b"old"), (1, b"first"), (2, b"second")])
        client = self._client()
        self._request(client, start=1)
        self.assertEqual(
            list(self.publisher._pending_replays[b"reader"].batches), [(2, b"second")]
        )
        self.assertEqual(
            self._collect(client),
            [
                [b"", self.publisher._topic_bytes, (1).to_bytes(8, "big"), b"first"],
                [b"", self.publisher._topic_bytes, (2).to_bytes(8, "big"), b"second"],
                [b"", b"", self.publisher.END_SEQ, b""],
            ],
        )

    def test_idle_replay_expires_and_releases_admission_slot(self):
        self.publisher.MAX_PENDING_REPLAYS = 1
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        stalled = self._client(b"stalled")
        self._request(stalled)
        healthy = self._client(b"healthy")
        self._request(healthy)
        self.assertEqual(list(self.publisher._pending_replays), [b"stalled"])
        # The socket is read at the limit: the request waits in the publisher.
        self.assertEqual(list(self.publisher._waiting_replays), [b"healthy"])
        state = self.publisher._pending_replays[b"stalled"]
        with patch(
            "sglang.srt.disaggregation.kv_events.time.monotonic",
            # Advance past the deadline: subtracting floats at the exact boundary
            # can round the elapsed time below REPLAY_IDLE_TIMEOUT.
            return_value=state.last_progress + self.publisher.REPLAY_IDLE_TIMEOUT + 1,
        ):
            self.publisher._service_replay()
        self.assertNotIn(b"stalled", self.publisher._pending_replays)
        self.assertEqual(len(self._collect(healthy)), 17)

    def test_closed_reader_releases_its_slot_at_the_pending_limit(self):
        # libzmq frees a closed peer's pipe only when the socket is read; the
        # next send then fails and the slot frees before the idle timeout.
        self.publisher.MAX_PENDING_REPLAYS = 1
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        client = self._client()
        self._request(client)
        self.assertIn(b"reader", self.publisher._pending_replays)
        self._close_and_wait_for_release(client)
        self.assertFalse(self.publisher._pending_replays)

    def test_repeated_request_from_one_reader_is_ignored(self):
        self.publisher._buffer.extend([(0, b"first"), (1, b"second")])
        client = self._client()
        self._request(client)
        self._request(client)
        self.assertEqual(len(self._collect(client)), 3)
        for _ in range(3):
            self.publisher._service_replay()
        self.assertFalse(client.poll(100, zmq.POLLIN))

    def test_repeated_request_while_waiting_is_ignored(self):
        self.publisher.MAX_PENDING_REPLAYS = 1
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(client=waiting, start=0)
        self._request(client=waiting, start=8)
        # The first request keeps its place and its start.
        self.assertEqual(list(self.publisher._waiting_replays), [b"waiting"])
        self.assertEqual(self.publisher._waiting_replays[b"waiting"][0], 0)

    def test_request_that_waited_too_long_is_dropped(self):
        self.publisher.MAX_PENDING_REPLAYS = 1
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(waiting)
        _start, since = self.publisher._waiting_replays[b"waiting"]
        later = since + self.publisher.REPLAY_IDLE_TIMEOUT + 1
        with patch(
            "sglang.srt.disaggregation.kv_events.time.monotonic", return_value=later
        ):
            with self.assertLogs(
                "sglang.srt.disaggregation.kv_events", "WARNING"
            ) as logs:
                self.publisher._service_replay()
                self.publisher._service_replay()
        self.assertFalse(self.publisher._pending_replays)
        self.assertFalse(self.publisher._waiting_replays)
        self.assertIn("expired waiting", logs.output[-1])

    def test_full_waiting_queue_drops_the_request(self):
        self.publisher.MAX_PENDING_REPLAYS = 1
        self.publisher.MAX_WAITING_REPLAYS = 1
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        stalled = self._client(b"stalled")
        self._request(stalled)
        waiting = self._client(b"waiting")
        self._request(waiting)
        dropped = self._client(b"dropped")
        with self.assertLogs("sglang.srt.disaggregation.kv_events", "WARNING"):
            self._request(dropped)
        self.assertEqual(list(self.publisher._waiting_replays), [b"waiting"])

    def test_disconnected_reader_does_not_retain_replay(self):
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        client = self._client()
        self._request(client)
        self._close_and_wait_for_release(client)
        self.assertFalse(self.publisher._pending_replays)


class TestResidencyOnlyKvEvents(CustomTestCase):
    """residency_only strips raw token_ids and session_id across live, replay,
    and snapshot paths without altering block hashes or tree linkage."""

    def test_recorder_omits_tokens_and_session_while_preserving_hashes(self):
        from array import array

        from sglang.srt.mem_cache.events import KVCacheEventRecorder, _continuing_span
        from sglang.srt.mem_cache.radix_cache import RadixKey

        key = RadixKey(array("q", [11, 22, 33, 44, 55, 66, 77, 88]))
        hashes = [
            "0123456789abcdef" * 4,
            "fedcba9876543210" * 4,
        ]
        node = _continuing_span(key, hash_value=hashes)

        full_recorder = KVCacheEventRecorder(
            enabled=True, page_size=4, residency_only=False
        )
        residency_recorder = KVCacheEventRecorder(
            enabled=True, page_size=4, residency_only=True
        )
        full_recorder.record_store(node, session_id="secret-session")
        residency_recorder.record_store(node, session_id="secret-session")

        full_events = full_recorder.take()
        residency_events = residency_recorder.take()
        self.assertEqual(len(full_events), 1)
        self.assertEqual(len(residency_events), 1)

        full_ev, res_ev = full_events[0], residency_events[0]
        self.assertEqual(res_ev.block_hashes, full_ev.block_hashes)
        self.assertEqual(res_ev.parent_block_hash, full_ev.parent_block_hash)
        self.assertEqual(res_ev.block_size, 4)
        self.assertEqual(res_ev.token_ids, [])
        self.assertIsNone(res_ev.session_id)
        self.assertEqual(full_ev.token_ids, [11, 22, 33, 44, 55, 66, 77, 88])
        self.assertEqual(full_ev.session_id, "secret-session")

    def test_shadow_splits_coalesced_residency_only_run(self):
        encoder = msgspec.msgpack.Encoder()
        shadow = KVCacheShadow()
        stored = BlockStored(
            block_hashes=[10, 20, 30],
            parent_block_hash=None,
            token_ids=[],
            block_size=4,
            lora_id=None,
            medium=StorageMedium.GPU,
        )
        shadow.apply(stored, encoder.encode(stored))
        removed = BlockRemoved(block_hashes=[20], medium=StorageMedium.GPU)
        shadow.apply(removed, encoder.encode(removed))

        exported = [
            msgspec.msgpack.decode(piece, type=BlockStored) for piece in shadow.export()
        ]
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0].block_hashes, [10])
        self.assertIsNone(exported[0].parent_block_hash)
        self.assertEqual(exported[0].token_ids, [])
        self.assertEqual(exported[1].block_hashes, [30])
        self.assertEqual(exported[1].parent_block_hash, 20)
        self.assertEqual(exported[1].token_ids, [])

    def test_publisher_strips_tokens_and_session_in_live_replay_and_snapshot(self):
        pub_port = get_free_port()
        replay_port = get_free_port()
        snapshot_port = get_free_port()
        cfg = json.dumps(
            {
                "publisher": "zmq",
                "endpoint": f"tcp://127.0.0.1:{pub_port}",
                "bind": True,
                "replay_endpoint": f"tcp://127.0.0.1:{replay_port}",
                "snapshot_endpoint": f"tcp://127.0.0.1:{snapshot_port}",
                "snapshot_min_interval": 0,
                "residency_only": True,
            }
        )
        self.assertTrue(KVEventsConfig.from_cli(cfg).residency_only)
        publisher = EventPublisherFactory.create(cfg, attn_dp_rank=0)
        atexit.unregister(publisher.shutdown)
        self.addCleanup(publisher.shutdown)

        raw_event = BlockStored(
            block_hashes=[100, 200],
            parent_block_hash=None,
            token_ids=[9001, 9002, 9003, 9004],
            block_size=2,
            lora_id=None,
            medium=StorageMedium.GPU,
            session_id="private-session-xyz",
            mm_routing_spans=[[(0, 2, "private-label")], []],
        )
        publisher.publish(KVEventBatch(ts=1.0, events=[raw_event]))

        # Wait until the publisher thread has processed the batch.
        deadline = time.monotonic() + 5.0
        while publisher._last_seq < 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(publisher._last_seq, 0)

        # Replay buffer must never retain raw token_ids, session_id, or routing labels.
        self.assertEqual(len(publisher._buffer), 1)
        _, buffered_payload = publisher._buffer[0]
        self.assertNotIn(b"private-session-xyz", buffered_payload)
        self.assertNotIn(b"private-label", buffered_payload)
        raw_decoded = msgspec.msgpack.decode(buffered_payload)
        self.assertEqual(raw_decoded[1][0]["token_ids"], [])
        self.assertNotIn("session_id", raw_decoded[1][0])
        self.assertNotIn("mm_routing_spans", raw_decoded[1][0])

        # Replay ROUTER serves the sanitized batch.
        with zmq.Context() as ctx:
            replay_sock = ctx.socket(zmq.DEALER)
            replay_sock.connect(f"tcp://127.0.0.1:{replay_port}")
            replay_sock.send_multipart([b"", (0).to_bytes(8, "big")])
            self.assertTrue(replay_sock.poll(2000))
            _, _, seq_bytes, payload = replay_sock.recv_multipart()
            self.assertEqual(int.from_bytes(seq_bytes, "big"), 0)
            decoded = msgspec.msgpack.decode(payload)
            self.assertEqual(decoded[1][0]["block_hashes"], [100, 200])
            self.assertEqual(decoded[1][0]["token_ids"], [])
            self.assertNotIn("session_id", decoded[1][0])
            replay_sock.close(linger=0)

            # Snapshot ROUTER serves the sanitized cache state.
            snap_sock = ctx.socket(zmq.DEALER)
            snap_sock.connect(f"tcp://127.0.0.1:{snapshot_port}")
            snap_sock.send_multipart([b"", SNAPSHOT_REQUEST])
            self.assertTrue(snap_sock.poll(2000))
            _, header_bytes, batch_bytes = snap_sock.recv_multipart()
            header = msgspec.msgpack.decode(header_bytes, type=KVSnapshotHeader)
            self.assertEqual(header.cursor, 0)
            batch = msgspec.msgpack.decode(batch_bytes, type=KVEventBatch)
            self.assertEqual(len(batch.events), 1)
            self.assertEqual(batch.events[0].block_hashes, [100, 200])
            self.assertEqual(batch.events[0].token_ids, [])
            self.assertIsNone(batch.events[0].session_id)
            snap_sock.close(linger=0)


if __name__ == "__main__":
    unittest.main()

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
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    EncodedKVEvents,
    EventBatch,
    EventPublisherFactory,
    KVEventBatch,
    NullEventPublisher,
    RustZmqEventPublisher,
    StorageMedium,
    ZmqEventPublisher,
    kv_event_namespace_seed,
    namespaced_block_hash,
)
from sglang.srt.environ import envs
from sglang.srt.utils.network import get_free_port, get_free_port_below_ephemeral
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

RUST_KV_EVENT_BATCH_FIXTURE = os.path.join(
    os.path.dirname(__file__),
    *[os.pardir] * 4,
    "rust/sglang-server/testdata/kv_event_batch.hex",
)


def create_zmq_publisher(
    test, *, backend="python", attn_dp_rank=0, local_relay=False, **config
):
    with envs.SGLANG_KV_EVENT_PUBLISHER_BACKEND.override(backend):
        publisher = EventPublisherFactory.create(
            json.dumps({"publisher": "zmq", **config}),
            attn_dp_rank=attn_dp_rank,
            local_relay=local_relay,
        )
    atexit.unregister(publisher.shutdown)
    test.addCleanup(publisher.shutdown)
    return publisher


class TestLocalKvEventSource(CustomTestCase):
    def test_advertised_source_delivers_events(self):
        cases = [
            (backend, host, bind, topic)
            for backend in ("python", "rust")
            for host, bind, topic in (("*", None, "kv"), ("127.0.0.1", True, ""))
        ]
        for backend, host, bind, topic in cases:
            with self.subTest(backend=backend, host=host):
                # Below the ephemeral range: a subscriber's source port can take
                # an ephemeral one between this probe and the publisher's bind.
                port = get_free_port_below_ephemeral()
                publisher = create_zmq_publisher(
                    self,
                    backend=backend,
                    attn_dp_rank=4,
                    endpoint=f"tcp://{host}:{port - 4}",
                    bind=bind,
                    topic=topic,
                )
                self.assertIsInstance(
                    publisher,
                    RustZmqEventPublisher if backend == "rust" else ZmqEventPublisher,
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
        publisher = create_zmq_publisher(self, endpoint=f"tcp://*:{port}")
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

        for backend, endpoint in (
            ("python", "inproc://kv-relay-test"),
            ("rust", f"tcp://127.0.0.1:{get_free_port_below_ephemeral()}"),
        ):
            with self.subTest(backend=backend):
                publisher = create_zmq_publisher(
                    self,
                    backend=backend,
                    local_relay=True,
                    endpoint=endpoint,
                    bind=True,
                )
                self.assertIsInstance(
                    publisher,
                    RustZmqEventPublisher if backend == "rust" else ZmqEventPublisher,
                )
                relay = publisher.local_relay_endpoint()
                self.assertTrue(relay.startswith("ipc://"))
                self._assert_event_received(
                    publisher, {"endpoint": relay, "topic": "", "dp_rank": 0}
                )
                publisher.shutdown()
                self.assertFalse(
                    os.path.exists(os.path.dirname(relay[len("ipc://") :]))
                )

    def test_relay_socket_that_cannot_bind_leaves_the_launch_running(self):
        """A TMPDIR too long for a socket path turns off only the gRPC stream."""
        long_tmpdir = os.path.join(tempfile.mkdtemp(), "d" * 120)
        os.mkdir(long_tmpdir)
        self.addCleanup(shutil.rmtree, os.path.dirname(long_tmpdir))
        for backend, endpoint in (
            ("python", "inproc://kv-relay-too-long"),
            ("rust", f"tcp://127.0.0.1:{get_free_port_below_ephemeral()}"),
        ):
            with (
                self.subTest(backend=backend),
                patch.object(tempfile, "tempdir", long_tmpdir),
            ):
                publisher = create_zmq_publisher(
                    self,
                    backend=backend,
                    local_relay=True,
                    endpoint=endpoint,
                    bind=True,
                )
                self.assertIsNone(publisher.local_relay_endpoint())
                self.assertEqual(os.listdir(long_tmpdir), [])


class TestKvEventPublisherBackend(CustomTestCase):
    def test_rust_backend_leaves_unsupported_endpoints_to_python(self):
        """The Rust publisher only binds, has no inproc or abstract ipc transport
        and does not resolve host names; selecting it there would turn a working
        config into a startup failure or a bind on another address."""
        for config in (
            dict(endpoint="inproc://kv-fallback-test"),
            dict(endpoint=f"ipc://@kv-fallback-{get_free_port()}"),
            dict(endpoint=f"tcp://127.0.0.1:{get_free_port()}"),
            dict(endpoint=f"tcp://localhost:{get_free_port()}", bind=True),
            dict(
                endpoint=f"tcp://*:{get_free_port()}",
                replay_endpoint="inproc://kv-fallback-replay",
            ),
        ):
            with self.subTest(config=config):
                publisher = create_zmq_publisher(self, backend="rust", **config)
                self.assertIsInstance(publisher, ZmqEventPublisher)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "SGLANG_KV_EVENT_PUBLISHER_BACKEND"):
            create_zmq_publisher(
                self, backend="cpp", endpoint=f"tcp://*:{get_free_port()}"
            )


class TestNullPublisherConfig(CustomTestCase):
    def test_config_without_a_real_publisher_builds_the_noop(self):
        """A config that names the "null" publisher, or omits the key (the schema
        default), builds the no-op publisher instead of failing at startup."""
        for config in ({"publisher": "null"}, {"endpoint": "tcp://*:5557"}):
            with self.subTest(config=config):
                publisher = EventPublisherFactory.create(json.dumps(config))
                self.assertIsInstance(publisher, NullEventPublisher)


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

            stored_c = _kv_event_from_tagged(
                event=("block_stored", [123], None, [1, 2], 2, "GPU", None, None, None),
                lora_names=lora_names,
                dynamo_format=False,
            )
            stored_b = _kv_event_from_tagged(
                event=(
                    "block_stored",
                    [123],
                    None,
                    [1, 2],
                    2,
                    "GPU",
                    None,
                    None,
                    bidir_req.extra_key,
                ),
                lora_names=lora_names,
                dynamo_format=False,
            )
            removed_c = _kv_event_from_tagged(
                event=("block_removed", [123], "GPU", None),
                lora_names=lora_names,
                dynamo_format=False,
            )
            removed_b = _kv_event_from_tagged(
                event=("block_removed", [123], "GPU", bidir_req.extra_key),
                lora_names=lora_names,
                dynamo_format=False,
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
        for backend in ("python", "rust"):
            with self.subTest(backend=backend):
                self._assert_replay_framing(backend)

    def _assert_replay_framing(self, backend):
        replay = f"tcp://127.0.0.1:{get_free_port()}"
        publisher = create_zmq_publisher(
            self,
            backend=backend,
            endpoint=f"tcp://*:{get_free_port()}",
            replay_endpoint=replay,
            topic="kv@prefill@model",
        )
        dealer = zmq.Context.instance().socket(zmq.DEALER)
        self.addCleanup(dealer.close, linger=0)
        dealer.setsockopt(zmq.RCVTIMEO, 5000)
        dealer.connect(replay)
        # Batch 1 arrives pre-encoded, as the Rust tree core hands it over, and
        # must go out as the same bytes as the batch built in Python.
        cleared = EncodedKVEvents(
            count=1, data=msgspec.msgpack.encode(AllBlocksCleared())
        )
        publisher.publish(KVEventBatch(ts=1.0, events=[AllBlocksCleared()]))
        publisher.publish_encoded(ts=1.0, events=cleared)
        publisher.publish(KVEventBatch(ts=1.0, events=[AllBlocksCleared()]))
        # Ask until batch 1 is buffered; a replay that comes too early holds only
        # the end marker.
        deadline = time.monotonic() + 5
        while True:
            dealer.send_multipart([b"", (1).to_bytes(8, "big")])
            frames = [dealer.recv_multipart()]
            while frames[-1][2] != ZmqEventPublisher.END_SEQ:
                frames.append(dealer.recv_multipart())
            if len(frames) == 3 or time.monotonic() > deadline:
                break
            time.sleep(0.01)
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
        self.assertEqual(frames[0][3], frames[1][3])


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

    def test_disconnected_reader_does_not_retain_replay(self):
        self.publisher._buffer.extend((seq, b"data") for seq in range(16))
        client = self._client()
        self._request(client)
        client.close(linger=0)
        deadline = time.monotonic() + 1
        while self.publisher._pending_replays and time.monotonic() < deadline:
            self.publisher._service_replay()
            time.sleep(0.001)
        self.assertFalse(self.publisher._pending_replays)


if __name__ == "__main__":
    unittest.main()

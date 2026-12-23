"""Wire contract and port/rank gating for the LoadStat load snapshot.

Locks the msgpack array shape the sgl-router engine load subscriber in #38108
will decode positionally (that consumer is not yet in this tree, so this pins
only the Python side):

    ["LoadStat", num_running_reqs, num_waiting_reqs, num_tokens,
     max_total_num_tokens, attn_dp_rank,
     num_waiting_uncached_tokens, num_total_tokens, max_running_requests,
     total_prefill_uncached_tokens, total_prefill_busy_us,
     num_waiting_prefetch_tokens, total_prefetch_tokens, total_prefetch_busy_us,
     total_prefill_steps, total_decode_steps, total_decode_busy_us,
     total_prefetch_reqs]

carried as the payload of a three-frame message ``[b"load", BE-i64 seq,
payload]``. A field reorder or rename is a silent cross-language break, so
`test_loadstat_golden_bytes` pins the exact encoding — assert the same hex
on the Rust side when that PR lands to actually close the loop.
TestLoadPublisherGating pins which schedulers publish and on which port.
CPU-only: the socket bind is stubbed at the `_open_pub_socket` seam.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec.msgpack

from sglang.srt.managers.scheduler_components.load_publisher import (
    LoadStat,
    SchedulerLoadPublisher,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, stage="nightly", runner_config="cpu-intel-ut")


class TestLoadStatWire(CustomTestCase):
    def test_loadstat_golden_bytes(self):
        # Exact on-the-wire encoding. Assert the identical hex from the Rust
        # decoder's test when the router PR lands — that is what actually pins
        # a cross-language format; the decode-round-trip below only pins Python.
        raw = msgspec.msgpack.Encoder().encode(
            LoadStat(
                num_running_reqs=7,
                num_waiting_reqs=3,
                num_tokens=1024,
                max_total_num_tokens=8192,
                attn_dp_rank=2,
            )
        )
        self.assertEqual(
            raw.hex(),
            "dc0012a84c6f6164537461740703cd0400cd200002000000000000000000000000",
        )


ZMQ_ENDPOINT = '{"publisher": "zmq", "endpoint": "tcp://*:5557"}'


class TestLoadPublisherGating(CustomTestCase):
    """One load publisher per independent KV cache, on a resolvable port.

    Getting either half wrong makes several schedulers bind the same port,
    which is an uncaught ZMQError at startup for a bind-style endpoint and —
    worse — silently merges every worker's load onto one rank for a
    connect-style one.
    """

    def _build(self, *, config=ZMQ_ENDPOINT, explicit="auto", ranks=None, **topology):
        """Return a publisher and its mocked socket factory under a published topology.

        ``explicit="auto"`` enables load publication by default.
        """
        with (
            published_topology(ranks=ranks, **topology),
            patch(
                "sglang.srt.managers.scheduler_components.load_publisher._open_pub_socket"
            ) as open_sock,
        ):
            pub = SchedulerLoadPublisher(
                kv_events_config=config,
                load_publish_endpoint=explicit,
            )
        return pub, open_sock

    def test_load_port_is_packed_after_the_kv_range(self):
        _, open_sock = self._build(dp_size=2)
        open_sock.assert_called_once_with("tcp://*:5559")

    def test_replay_port_collision_skips_past_the_replay_range(self):
        # Conventional config inherited from upstream: KV on 5557, replay on
        # 5558. With dp_size=1 the load socket would land exactly on the
        # replay ROUTER's port; instead of declining (which would silently
        # turn the feature off on exactly this common config) the load range
        # packs after the replay range: 5558 + dp_size = 5559.
        pub, open_sock = self._build(
            config='{"publisher": "zmq", "endpoint": "tcp://*:5557", '
            '"replay_endpoint": "tcp://*:5558"}'
        )
        self.assertTrue(pub.enable)
        open_sock.assert_called_once_with("tcp://*:5559")

    def test_snapshot_port_collision_skips_past_the_snapshot_range(self):
        # With a snapshot ROUTER on 5559, packing after the replay range
        # would land on it; the load range moves past it too.
        pub, open_sock = self._build(
            config='{"publisher": "zmq", "endpoint": "tcp://*:5557", '
            '"replay_endpoint": "tcp://*:5558", '
            '"snapshot_endpoint": "tcp://*:5559"}'
        )
        self.assertTrue(pub.enable)
        open_sock.assert_called_once_with("tcp://*:5560")

    def test_explicit_port_on_the_snapshot_range_declines(self):
        pub, open_sock = self._build(
            config='{"publisher": "zmq", "endpoint": "tcp://*:5557", '
            '"snapshot_endpoint": "tcp://*:5559"}',
            explicit="tcp://*:5559",
        )
        self.assertFalse(pub.enable)
        open_sock.assert_not_called()

    def test_port_overflow_declines_instead_of_crashing(self):
        # kv base 65535 + dp_size pushes the load range past u16;
        # /server_info omits the key for the same reason.
        pub, open_sock = self._build(
            config='{"publisher": "zmq", "endpoint": "tcp://*:65535"}'
        )
        self.assertFalse(pub.enable)
        open_sock.assert_not_called()

    # ----- publish path -------------------------------------------------

    @staticmethod
    def _provider(running):
        return MagicMock(
            return_value=SimpleNamespace(
                num_running_reqs=running,
                num_waiting_reqs=2,
                num_used_tokens=3,
                max_total_num_tokens=4,
                num_waiting_uncached_tokens=5,
                num_total_tokens=6,
                max_running_requests=7,
                total_prefill_uncached_tokens=8,
                total_prefill_busy_us=9,
                num_waiting_prefetch_tokens=10,
                total_prefetch_tokens=11,
                total_prefetch_busy_us=12,
                total_prefill_steps=13,
                decode_moments=[14.0, 0.0, 15.0],
                total_prefetch_reqs=16,
            )
        )

    def test_publish_frames_are_topic_seq_payload(self):
        # Three frames, matching the KV-event socket's layout so one
        # subscriber loop handles both.
        pub, _ = self._build()
        pub.publish_load_stat(self._provider(running=1), force=True)
        (frames,), _ = pub._socket.send_multipart.call_args
        topic, seq, payload = frames
        self.assertEqual(topic, b"load")
        self.assertEqual(seq, (0).to_bytes(8, "big"))
        self.assertEqual(
            msgspec.msgpack.Decoder().decode(payload),
            ["LoadStat", 1, 2, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        )

    def test_unchanged_stat_is_deduped_to_the_heartbeat(self):
        # force=True fires per idle-loop iteration (which busy-spins without
        # --sleep-on-idle); an unchanged gauge must go out once per heartbeat,
        # not per iteration. time is patched so the test cannot race the
        # wall clock.
        pub, _ = self._build()
        provider = self._provider(running=1)
        with patch(
            "sglang.srt.managers.scheduler_components.load_publisher.time"
        ) as fake_time:
            fake_time.monotonic.return_value = 100.0
            pub.publish_load_stat(provider, force=True)  # first: publishes
            pub.publish_load_stat(provider, force=True)  # unchanged: deduped
            self.assertEqual(pub._socket.send_multipart.call_count, 1)
            fake_time.monotonic.return_value = 101.5  # heartbeat elapsed
            pub.publish_load_stat(provider, force=True)
            self.assertEqual(pub._socket.send_multipart.call_count, 2)

    def test_provider_failure_never_raises(self):
        # get_loads raising must not crash the scheduler loop; it warns and
        # leaves the counter reset (not saturated).
        def boom():
            raise RuntimeError("get_loads exploded")

        pub, _ = self._build()
        with self.assertLogs(
            "sglang.srt.managers.scheduler_components.load_publisher",
            level="WARNING",
        ):
            pub.publish_load_stat(boom, force=True)
        self.assertEqual(pub._publish_counter, 0)

    def test_changed_stat_publishes_immediately(self):
        # The busy->idle (and idle->busy) transition must never be delayed:
        # a changed gauge bypasses the heartbeat dedup even when the last
        # send was a moment ago.
        pub, _ = self._build()
        with patch(
            "sglang.srt.managers.scheduler_components.load_publisher.time"
        ) as fake_time:
            fake_time.monotonic.return_value = 100.0
            pub.publish_load_stat(self._provider(running=7), force=True)
            pub.publish_load_stat(self._provider(running=0), force=True)
            self.assertEqual(pub._socket.send_multipart.call_count, 2)


class TestLoadStatIntegration(CustomTestCase):
    """The one path every gating test stubs: a real socket bind + SUB
    round-trip. Covers _open_pub_socket (bind, HWM/LINGER/IPV6 order) and the
    three-frame wire end to end."""

    def test_binds_and_delivers_three_decodable_frames(self):
        import socket as _socket
        import time as _time

        import zmq

        # Probe on "" (all interfaces) to match ZMQ's wildcard bind, and retry:
        # probe-then-bind is a TOCTOU race and the publisher swallows bind
        # errors, so a lost race shows up only as a disabled publisher.
        pub = None
        for _ in range(3):
            with _socket.socket() as probe:
                probe.bind(("", 0))
                port = probe.getsockname()[1]
            with published_topology():
                pub = SchedulerLoadPublisher(
                    kv_events_config='{"publisher": "zmq", "endpoint": "tcp://*:5557"}',
                    load_publish_endpoint=f"tcp://*:{port}",
                )
            if pub.enable:
                break
        self.assertTrue(pub.enable, "load socket never bound a free port")
        self.addCleanup(pub.close)

        sub = zmq.Context.instance().socket(zmq.SUB)
        sub.connect(f"tcp://127.0.0.1:{port}")
        sub.setsockopt_string(zmq.SUBSCRIBE, "load")  # exact advertised topic
        self.addCleanup(sub.close)

        snap = SimpleNamespace(
            num_running_reqs=7,
            num_waiting_reqs=3,
            num_used_tokens=1024,
            max_total_num_tokens=8192,
            num_waiting_uncached_tokens=512,
            num_total_tokens=4096,
            max_running_requests=64,
            total_prefill_uncached_tokens=20_000,
            total_prefill_busy_us=2_000_000,
            num_waiting_prefetch_tokens=1024,
            total_prefetch_tokens=4096,
            total_prefetch_busy_us=50_000,
            total_prefill_steps=12,
            decode_moments=[30.0, 0.0, 300_000.0],
            total_prefetch_reqs=4,
        )
        # PUB/SUB drops messages sent before the subscription propagates, so
        # re-publish until one lands (heartbeat reset each pass).
        frames = None
        deadline = _time.time() + 5
        while frames is None and _time.time() < deadline:
            pub._last_publish_ts = 0.0
            pub.publish_load_stat(lambda: snap, force=True)
            if sub.poll(100):
                frames = sub.recv_multipart()
        self.assertIsNotNone(frames, "no load frame received within 5s")

        topic, seq, payload = frames
        self.assertEqual(topic, b"load")
        self.assertEqual(len(seq), 8)
        self.assertEqual(
            msgspec.msgpack.Decoder().decode(payload),
            [
                "LoadStat",
                7,
                3,
                1024,
                8192,
                0,
                512,
                4096,
                64,
                20_000,
                2_000_000,
                1024,
                4096,
                50_000,
                12,
                30,
                300_000,
                4,
            ],
        )


if __name__ == "__main__":
    unittest.main()

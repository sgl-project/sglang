"""Bounded outbound ZMQ PUSH socket cache prevents socket/FD exhaustion under churn."""

import threading
import time
import unittest
from typing import List, Tuple

import zmq

from sglang.srt.disaggregation.zmq_socket_cache import (
    ZmqPushSocketCache,
    compute_max_cached_endpoints,
    max_cached_endpoints_for_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestZmqPushSocketCache(CustomTestCase):
    def setUp(self):
        self._contexts: List[zmq.Context] = []
        self._sockets: List[zmq.Socket] = []

    def tearDown(self):
        for sock in self._sockets:
            try:
                sock.close(linger=0)
            except Exception:
                pass
        for ctx in self._contexts:
            try:
                ctx.destroy(linger=0)
            except Exception:
                pass

    def _new_context(self, max_sockets: int) -> zmq.Context:
        ctx = zmq.Context()
        ctx.set(zmq.MAX_SOCKETS, max_sockets)
        self._contexts.append(ctx)
        return ctx

    def _bind_pull_peer(self, peer_ctx: zmq.Context) -> Tuple[str, zmq.Socket]:
        sock = peer_ctx.socket(zmq.PULL)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        self._sockets.append(sock)
        return f"tcp://127.0.0.1:{port}", sock

    @staticmethod
    def _wait_for_monitor_disconnect(
        cache: ZmqPushSocketCache, endpoint: str, timeout_s: float = 2.0
    ) -> None:
        """Wait until libzmq delivers EVENT_DISCONNECTED to the endpoint's monitor."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with cache._lock:
                monitor = cache._monitors.get(endpoint)
            if monitor is None:
                return
            if monitor.poll(timeout=10, flags=zmq.POLLIN):
                return
        raise AssertionError(f"Timed out waiting for disconnect event on {endpoint}")

    def test_disconnected_peers_reaped_without_evicting_live_peer(self):
        ctx = self._new_context(max_sockets=16)
        peer_ctx = self._new_context(max_sockets=128)
        # Reserve one socket slot for the manager's inbound PULL server_socket.
        _, _server_sock = self._bind_pull_peer(ctx)

        max_entries = max_cached_endpoints_for_context(
            ctx, reserved_sockets=1, monitor_disconnect=True
        )
        self.assertGreaterEqual(max_entries, 2)
        cache = ZmqPushSocketCache(
            ctx=ctx,
            max_entries=max_entries,
            send_timeout_ms_fn=lambda: 2000,
            monitor_disconnect=True,
            reconnect_ivl=-1,
            tcp_keepalive=True,
            reap_interval_s=0.0,
        )
        self.addCleanup(cache.close_all)

        live_ep, live_peer = self._bind_pull_peer(peer_ctx)
        cache.send_multipart(live_ep, [b"live-init"])
        self.assertEqual(live_peer.recv_multipart(), [b"live-init"])

        # Churn well past MAX_SOCKETS (each monitored endpoint uses 3 slots).
        prev_dead_ep = None
        for idx in range(20):
            ep, peer = self._bind_pull_peer(peer_ctx)
            payload = [f"msg-{idx}".encode("ascii")]
            cache.send_multipart(ep, payload)
            self.assertEqual(peer.recv_multipart(), payload)
            if prev_dead_ep is not None:
                self.assertNotIn(prev_dead_ep, cache)
            peer.close(linger=0)
            self._wait_for_monitor_disconnect(cache, ep)
            prev_dead_ep = ep

        # One more miss reaps the last dead peer while preserving the live peer.
        final_ep, final_peer = self._bind_pull_peer(peer_ctx)
        cache.send_multipart(final_ep, [b"final"])
        self.assertEqual(final_peer.recv_multipart(), [b"final"])
        self.assertNotIn(prev_dead_ep, cache)
        self.assertIn(live_ep, cache)

        cache.send_multipart(live_ep, [b"live-after-churn"])
        self.assertEqual(live_peer.recv_multipart(), [b"live-after-churn"])

    def test_lru_eviction_bounds_active_endpoints_and_transparently_reconnects(self):
        ctx = self._new_context(max_sockets=16)
        peer_ctx = self._new_context(max_sockets=128)
        _, _server_sock = self._bind_pull_peer(ctx)

        max_entries = max_cached_endpoints_for_context(
            ctx, reserved_sockets=1, monitor_disconnect=True
        )
        self.assertEqual(max_entries, 3)
        cache = ZmqPushSocketCache(
            ctx=ctx,
            max_entries=max_entries,
            send_timeout_ms_fn=lambda: 2000,
            monitor_disconnect=True,
            reconnect_ivl=-1,
        )
        self.addCleanup(cache.close_all)

        peers = [self._bind_pull_peer(peer_ctx) for _ in range(15)]

        # Fill cache to capacity: peers 0, 1, 2.
        for idx in range(3):
            ep, peer = peers[idx]
            cache.send_multipart(ep, [f"init-{idx}".encode("ascii")])
            self.assertEqual(peer.recv_multipart(), [f"init-{idx}".encode("ascii")])
        self.assertEqual(len(cache), 3)

        # Refresh peer 0 so peer 1 becomes the least-recently-used entry.
        cache.send_multipart(peers[0][0], [b"refresh-0"])
        self.assertEqual(peers[0][1].recv_multipart(), [b"refresh-0"])

        # Connecting peer 3 must evict peer 1, keeping peers 0, 2, 3.
        cache.send_multipart(peers[3][0], [b"init-3"])
        self.assertEqual(peers[3][1].recv_multipart(), [b"init-3"])
        self.assertIn(peers[0][0], cache)
        self.assertNotIn(peers[1][0], cache)
        self.assertIn(peers[2][0], cache)
        self.assertIn(peers[3][0], cache)

        # Continue across all remaining live peers without hitting EMFILE.
        for idx in range(4, len(peers)):
            ep, peer = peers[idx]
            payload = [f"live-{idx}".encode("ascii")]
            cache.send_multipart(ep, payload)
            self.assertEqual(peer.recv_multipart(), payload)
            self.assertLessEqual(len(cache), max_entries)

        # Re-sending to previously evicted peer 1 transparently reconnects.
        cache.send_multipart(peers[1][0], [b"reconnected-1"])
        self.assertEqual(peers[1][1].recv_multipart(), [b"reconnected-1"])
        self.assertIn(peers[1][0], cache)

    def test_disconnect_waits_for_in_flight_sender_before_closing(self):
        ctx = self._new_context(max_sockets=16)
        peer_ctx = self._new_context(max_sockets=32)
        cache = ZmqPushSocketCache(
            ctx=ctx,
            max_entries=4,
            send_timeout_ms_fn=lambda: 2000,
            monitor_disconnect=True,
            reconnect_ivl=-1,
        )
        self.addCleanup(cache.close_all)

        ep, peer = self._bind_pull_peer(peer_ctx)
        sock, send_lock = cache.get_or_connect(ep)
        disconnected = threading.Event()

        def close_endpoint() -> None:
            cache.disconnect(ep)
            disconnected.set()

        with send_lock:
            closer = threading.Thread(target=close_endpoint)
            closer.start()
            deadline = time.monotonic() + 2.0
            while ep in cache and time.monotonic() < deadline:
                time.sleep(0.005)
            self.assertNotIn(ep, cache)
            # Closer popped the entry but must wait for send_lock before closing.
            self.assertFalse(disconnected.wait(timeout=0.05))
            self.assertFalse(sock.closed)
            sock.send_multipart([b"in-flight"])
            self.assertEqual(peer.recv_multipart(), [b"in-flight"])

        closer.join(timeout=2.0)
        self.assertFalse(closer.is_alive())
        self.assertTrue(disconnected.is_set())
        self.assertTrue(sock.closed)

    def test_concurrent_sends_with_eviction_are_race_free(self):
        ctx = self._new_context(max_sockets=16)
        peer_ctx = self._new_context(max_sockets=128)
        cache = ZmqPushSocketCache(
            ctx=ctx,
            max_entries=3,
            send_timeout_ms_fn=lambda: 5000,
            monitor_disconnect=True,
            reconnect_ivl=-1,
        )
        self.addCleanup(cache.close_all)

        num_peers = 8
        peers = [self._bind_pull_peer(peer_ctx) for _ in range(num_peers)]
        num_threads = 8
        msgs_per_thread = 16
        errors: List[BaseException] = []
        errors_lock = threading.Lock()
        barrier = threading.Barrier(num_threads)

        def worker(tid: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                for step in range(msgs_per_thread):
                    target = (tid + step) % num_peers
                    ep, _ = peers[target]
                    cache.send_multipart(ep, [f"{tid}:{step}".encode("ascii")])
            except BaseException as exc:
                with errors_lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15.0)
            self.assertFalse(t.is_alive(), "sender thread deadlocked under eviction")

        self.assertEqual(errors, [])
        self.assertLessEqual(len(cache), 3)

        # Confirm every peer still receives fresh messages after the churn storm.
        for idx, (ep, peer) in enumerate(peers):
            marker = f"post-storm-{idx}".encode("ascii")
            cache.send_multipart(ep, [marker])
            while peer.recv_multipart() != [marker]:
                pass

    def test_unmonitored_cache_bounds_disconnect_and_close_all(self):
        ctx = self._new_context(max_sockets=8)
        peer_ctx = self._new_context(max_sockets=128)
        max_entries = max_cached_endpoints_for_context(
            ctx, reserved_sockets=0, monitor_disconnect=False
        )
        cache = ZmqPushSocketCache(
            ctx=ctx,
            max_entries=max_entries,
            send_timeout_ms_fn=lambda: 2000,
            monitor_disconnect=False,
        )
        self.addCleanup(cache.close_all)

        peers = [self._bind_pull_peer(peer_ctx) for _ in range(15)]
        for idx, (ep, peer) in enumerate(peers):
            sock, lock = cache.get_or_connect(ep)
            with lock:
                sock.send_multipart([f"recv-{idx}".encode("ascii")])
            self.assertEqual(peer.recv_multipart(), [f"recv-{idx}".encode("ascii")])
            self.assertLessEqual(len(cache), max_entries)

        last_ep = peers[-1][0]
        last_sock, _ = cache.get_or_connect(last_ep)
        self.assertTrue(cache.disconnect(last_ep))
        self.assertFalse(cache.disconnect(last_ep))
        self.assertTrue(last_sock.closed)
        self.assertNotIn(last_ep, cache)

        closed_count = cache.close_all()
        self.assertGreater(closed_count, 0)
        self.assertEqual(len(cache), 0)

        # Context remains reusable after close_all (required by PD role switch).
        ep0, peer0 = peers[0]
        cache.send_multipart(ep0, [b"after-close-all"])
        self.assertEqual(peer0.recv_multipart(), [b"after-close-all"])

    def test_compute_max_cached_endpoints_bounds(self):
        # Monitored endpoints take 3 slots plus 25% async-reaper headroom.
        self.assertEqual(
            compute_max_cached_endpoints(
                max_sockets=16384,
                reserved_sockets=1,
                monitor_disconnect=True,
                nofile_limit=1048576,
            ),
            4095,
        )
        # Unmonitored endpoints take 1 slot plus 25% headroom.
        self.assertEqual(
            compute_max_cached_endpoints(
                max_sockets=16384,
                reserved_sockets=0,
                monitor_disconnect=False,
                nofile_limit=1048576,
            ),
            12288,
        )
        # Tight RLIMIT_NOFILE caps cache size within half of the OS FD budget.
        self.assertEqual(
            compute_max_cached_endpoints(
                max_sockets=16384,
                reserved_sockets=1,
                monitor_disconnect=True,
                nofile_limit=1024,
            ),
            127,
        )
        # Floor is always at least 1 entry even for minimal limits.
        self.assertEqual(
            compute_max_cached_endpoints(
                max_sockets=4,
                reserved_sockets=1,
                monitor_disconnect=True,
                nofile_limit=64,
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()

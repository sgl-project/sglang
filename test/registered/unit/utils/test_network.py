"""Unit tests for srt/utils/network.py: ZMQ peer allowlist and source pinning,
and their use by the shm_broadcast MessageQueue."""

import unittest
from unittest.mock import patch

import zmq
from zmq.utils.monitor import recv_monitor_message

from sglang.srt.distributed.device_communicators import shm_broadcast
from sglang.srt.distributed.device_communicators.shm_broadcast import (
    Handle,
    MessageQueue,
)
from sglang.srt.environ import envs
from sglang.srt.utils import network
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class TestZmqSourceIpEndpoint(CustomTestCase):
    def test_rewrites_only_matching_tcp_ip_endpoints(self):
        """`SGLANG_ZMQ_SOURCE_IP` is spliced in with libzmq's `src:0;dst` form;
        hostnames, ipc endpoints and the other address family pass unchanged."""
        cases = [
            ("10.0.0.5", "tcp://10.0.0.1:5555", "tcp://10.0.0.5:0;10.0.0.1:5555"),
            (
                "2001:db8::2",
                "tcp://[2001:db8::1]:5555",
                "tcp://[2001:db8::2]:0;[2001:db8::1]:5555",
            ),
            ("2001:db8::2", "tcp://127.0.0.1:5555", "tcp://127.0.0.1:5555"),
            ("10.0.0.5", "tcp://somehost:5555", "tcp://somehost:5555"),
            ("10.0.0.5", "ipc:///tmp/sock", "ipc:///tmp/sock"),
            (
                "10.0.0.5",
                "tcp://10.0.0.9:0;10.0.0.1:5555",
                "tcp://10.0.0.9:0;10.0.0.1:5555",
            ),
            (None, "tcp://10.0.0.1:5555", "tcp://10.0.0.1:5555"),
        ]
        for source, endpoint, expected in cases:
            with self.subTest(source=source, endpoint=endpoint):
                with envs.SGLANG_ZMQ_SOURCE_IP.override(source):
                    if source is None:
                        envs.SGLANG_ZMQ_SOURCE_IP.clear()
                    self.assertEqual(network._with_source_ip(endpoint), expected)


class TestZmqAllowlistAdmitsPinnedSource(CustomTestCase):
    """A multi-homed client whose kernel picks a source address outside the
    peer allowlist is rejected and its PUSH blocks; pinning the source to the
    allowlisted address must get the message through."""

    def _delivered(self, source: str | None) -> bool:
        server_ctx, client_ctx = zmq.Context(), zmq.Context()
        try:
            with envs.SGLANG_ZMQ_ALLOWED_PEERS.override("127.0.0.2"):
                port, server = network.get_zmq_socket(server_ctx, zmq.PULL)
                with envs.SGLANG_ZMQ_SOURCE_IP.override(source):
                    if source is None:
                        envs.SGLANG_ZMQ_SOURCE_IP.clear()
                    client = network.get_zmq_socket(
                        client_ctx, zmq.PUSH, f"tcp://127.0.0.1:{port}", bind=False
                    )
            client.send(b"ping")
            return server.poll(2000) != 0
        finally:
            with network._zmq_authenticators_lock:
                auth = network._zmq_authenticators.pop(server_ctx.underlying, None)
            if auth is not None:
                auth.stop()
            server_ctx.destroy(linger=0)
            client_ctx.destroy(linger=0)

    def test_unpinned_connect_is_rejected(self):
        self.assertFalse(self._delivered(None))

    def test_pinned_connect_is_admitted(self):
        self.assertTrue(self._delivered("127.0.0.2"))


class _StopWaiting(Exception):
    pass


class TestShmBroadcastRemoteSocketAllowlist(CustomTestCase):
    def test_unpinned_reader_warns_that_it_may_be_refused(self):
        # Nothing listens there; the connect is asynchronous.
        handle = Handle(connect_ip="127.0.0.1", remote_subscribe_port=1)
        with (
            envs.SGLANG_ZMQ_ALLOWED_PEERS.override("127.0.0.2"),
            envs.SGLANG_ZMQ_SOURCE_IP.override(None),
        ):
            envs.SGLANG_ZMQ_SOURCE_IP.clear()
            with self.assertLogs(shm_broadcast.logger, "WARNING") as logs:
                reader = MessageQueue.create_from_handle(handle, 1)
        reader.remote_socket.context.destroy(linger=0)
        self.assertIn("SGLANG_ZMQ_SOURCE_IP is not", logs.output[0])
        self.assertIn("wait_until_ready", logs.output[0])

    def test_outsider_is_refused_and_pinned_reader_admitted(self):
        with envs.SGLANG_ZMQ_ALLOWED_PEERS.override("127.0.0.2"):
            writer = MessageQueue(n_reader=1, n_local_reader=0, connect_ip="127.0.0.1")
        contexts = [writer.remote_socket.context, zmq.Context()]
        try:
            outsider = contexts[1].socket(zmq.SUB)
            monitor = outsider.get_monitor_socket(
                zmq.EVENT_HANDSHAKE_SUCCEEDED
                | zmq.EVENT_HANDSHAKE_FAILED_AUTH
                | zmq.EVENT_HANDSHAKE_FAILED_PROTOCOL
                | zmq.EVENT_HANDSHAKE_FAILED_NO_DETAIL
            )
            outsider.setsockopt(zmq.SUBSCRIBE, b"")
            # Unpinned, so the kernel picks source 127.0.0.1.
            outsider.connect(f"tcp://127.0.0.1:{writer.handle.remote_subscribe_port}")
            self.assertTrue(monitor.poll(10_000))
            event = recv_monitor_message(monitor)
            self.assertEqual(event["event"], zmq.EVENT_HANDSHAKE_FAILED_AUTH)
            self.assertEqual(event["value"], 400)

            # Only the refused outsider is connected: the writer keeps waiting
            # and warns each interval (escape at the first warning).
            writer.remote_socket.rcvtimeo = 10_000  # a blocking recv fails, not hangs
            with (
                patch.object(
                    shm_broadcast, "REMOTE_READER_WAIT_WARNING_INTERVAL_S", 0.05
                ),
                patch.object(
                    shm_broadcast.logger, "warning", side_effect=_StopWaiting
                ) as warning,
                self.assertRaises(_StopWaiting),
            ):
                writer.wait_until_ready()
            message = warning.call_args.args[0] % warning.call_args.args[1:]
            self.assertIn("Waiting for 1 of 1 remote readers", message)
            self.assertIn("SGLANG_ZMQ_SOURCE_IP", message)

            with (
                envs.SGLANG_ZMQ_ALLOWED_PEERS.override("127.0.0.2"),
                envs.SGLANG_ZMQ_SOURCE_IP.override("127.0.0.2"),
                self.assertNoLogs(shm_broadcast.logger, "WARNING"),
            ):
                reader = MessageQueue.create_from_handle(writer.export_handle(), 1)
            contexts.append(reader.remote_socket.context)
            self.assertTrue(writer.remote_socket.poll(10_000))
            writer.wait_until_ready()
            self.assertTrue(reader.remote_socket.poll(10_000))
            reader.wait_until_ready()
        finally:
            with network._zmq_authenticators_lock:
                auth = network._zmq_authenticators.pop(contexts[0].underlying, None)
            if auth is not None:
                auth.stop()
            for ctx in contexts:
                ctx.destroy(linger=0)


if __name__ == "__main__":
    unittest.main()

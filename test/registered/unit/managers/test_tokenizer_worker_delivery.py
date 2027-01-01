"""Detokenizer-to-TokenizerWorker delivery metric (#43304, last hop), CPU only.

Covers the async timestamped receive, the SocketMapping send path, and the
TokenizerManager receive path with a real ZMQ socket and a private registry.
"""

import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import zmq
import zmq.asyncio
from prometheus_client import CollectorRegistry, Histogram

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import io_struct, ipc_metrics
from sglang.srt.managers import tokenizer_manager as tm_module
from sglang.srt.managers.io_struct import AbortReq, sock_send
from sglang.srt.managers.multi_tokenizer_mixin import SocketMapping
from sglang.srt.managers.tokenizer_manager import TokenizerManager

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DOMAIN = b"a" * 24
OTHER_DOMAIN = b"b" * 24
METRIC = "sglang:tokenizer_worker_delivery_seconds"


def _opts(sock):
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 5000)
    sock.setsockopt(zmq.SNDTIMEO, 5000)
    return sock


class _IpcPair:
    """Sync PUSH sender and asyncio PULL receiver on one ipc endpoint."""

    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="tw-delivery-")
        self.endpoint = f"ipc://{os.path.join(self.dir, 'sock')}"
        self.actx = zmq.asyncio.Context()
        self.receiver = _opts(self.actx.socket(zmq.PULL))
        self.receiver.bind(self.endpoint)
        self.ctx = zmq.Context()
        self.sender = _opts(self.ctx.socket(zmq.PUSH))
        self.sender.connect(self.endpoint)

    def close(self):
        self.sender.close()
        self.ctx.term()
        self.receiver.close()
        self.actx.term()


def _recv(sock, domain):
    return asyncio.run(
        asyncio.wait_for(
            ipc_metrics.async_sock_recv_with_timestamp(
                sock, expected_clock_domain=domain
            ),
            5,
        )
    )


class TestAsyncTimestampedReceive(CustomTestCase):
    def setUp(self):
        self.pair = _IpcPair()
        self.addCleanup(self.pair.close)

    def test_both_codecs_round_trip(self):
        message = AbortReq(rid="round-trip")
        for pickle_ipc in (False, True):
            with (
                self.subTest(pickle_ipc=pickle_ipc),
                patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
                patch.object(ipc_metrics.time, "monotonic_ns", return_value=123),
            ):
                ipc_metrics.sock_send_with_timestamp(
                    self.pair.sender, message, clock_domain=DOMAIN
                )
                self.assertEqual(_recv(self.pair.receiver, DOMAIN), (123, message))

    def test_timestamp_is_taken_before_serialization(self):
        """Reading the clock after encoding would leave sender work unmeasured."""
        clock = [100]
        encode = io_struct.msgpack_encode

        def slow_encode(*args, **kwargs):
            clock[0] = 200
            return encode(*args, **kwargs)

        with (
            patch.object(io_struct, "_USE_PICKLE_IPC", False),
            patch.object(io_struct, "msgpack_encode", side_effect=slow_encode),
            patch.object(
                ipc_metrics.time, "monotonic_ns", side_effect=lambda: clock[0]
            ),
        ):
            ipc_metrics.sock_send_with_timestamp(
                self.pair.sender, AbortReq(rid="clock"), clock_domain=DOMAIN
            )
            stamp, _ = _recv(self.pair.receiver, DOMAIN)
        self.assertEqual(stamp, 100)

    def test_unverified_frames_keep_payload_and_next_message(self):
        """Legacy, foreign-domain and malformed metadata must not be sampled or
        leave frames behind for the next receive."""
        stamp = (7).to_bytes(8, "big")
        cases = [
            [],
            [stamp],
            [stamp + b"\x01" + OTHER_DOMAIN],
            [stamp + b"\x02" + DOMAIN],
            [stamp + b"\x01" + DOMAIN, b"extra"],
        ]
        for extra in cases:
            with self.subTest(frames=len(extra)):
                sock_send(
                    self.pair.sender,
                    AbortReq(rid="first"),
                    flags=zmq.SNDMORE if extra else 0,
                )
                for i, frame in enumerate(extra):
                    last = i == len(extra) - 1
                    self.pair.sender.send(frame, flags=0 if last else zmq.SNDMORE)
                sock_send(self.pair.sender, AbortReq(rid="next"))
                self.assertEqual(
                    _recv(self.pair.receiver, DOMAIN), (None, AbortReq(rid="first"))
                )
                self.assertEqual(
                    _recv(self.pair.receiver, DOMAIN), (None, AbortReq(rid="next"))
                )

    def test_unknown_receiver_domain_never_samples(self):
        ipc_metrics.sock_send_with_timestamp(
            self.pair.sender, AbortReq(rid="x"), clock_domain=DOMAIN
        )
        self.assertEqual(_recv(self.pair.receiver, None), (None, AbortReq(rid="x")))


class TestSocketMappingSend(CustomTestCase):
    def _frames_sent(self, clock_domain):
        pair = _IpcPair()
        self.addCleanup(pair.close)
        mapping = SocketMapping(clock_domain=clock_domain)
        self.addCleanup(mapping.clear_all_sockets)
        mapping.send_output(pair.endpoint, AbortReq(rid="m"), is_tokenizer=True)

        async def recv_all():
            frames = [await pair.receiver.recv()]
            while pair.receiver.getsockopt(zmq.RCVMORE):
                frames.append(await pair.receiver.recv())
            return frames

        return asyncio.run(asyncio.wait_for(recv_all(), 5))

    def test_metrics_off_keeps_single_frame(self):
        self.assertEqual(len(self._frames_sent(None)), 1)

    def test_clock_domain_adds_one_metadata_frame(self):
        frames = self._frames_sent(DOMAIN)
        self.assertEqual(len(frames), 2)
        self.assertEqual(len(frames[1]), 33)
        self.assertEqual(frames[1][8:], b"\x01" + DOMAIN)


class TestTokenizerManagerReceive(CustomTestCase):
    def _manager(self, pair, domain):
        registry = CollectorRegistry()
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.recv_from_detokenizer = pair.receiver
        manager.tokenizer_worker_delivery_clock_domain = domain
        manager.tokenizer_worker_delivery_seconds = Histogram(
            METRIC, "test", registry=registry
        )
        return manager, registry

    def _count(self, registry):
        return registry.get_sample_value(f"{METRIC}_count") or 0.0

    def test_matching_domain_observes_once(self):
        pair = _IpcPair()
        self.addCleanup(pair.close)
        manager, registry = self._manager(pair, DOMAIN)
        with patch.object(ipc_metrics.time, "monotonic_ns", return_value=1_000_000_000):
            ipc_metrics.sock_send_with_timestamp(
                pair.sender, AbortReq(rid="a"), clock_domain=DOMAIN
            )
        with patch.object(tm_module.time, "monotonic_ns", return_value=1_005_000_000):
            obj = asyncio.run(manager._recv_from_detokenizer_with_delivery_metric())
        self.assertEqual(obj, AbortReq(rid="a"))
        self.assertEqual(self._count(registry), 1.0)
        self.assertAlmostEqual(registry.get_sample_value(f"{METRIC}_sum"), 0.005)

    def test_clock_rollback_and_foreign_domain_skip_only_the_observation(self):
        pair = _IpcPair()
        self.addCleanup(pair.close)
        manager, registry = self._manager(pair, DOMAIN)
        with patch.object(ipc_metrics.time, "monotonic_ns", return_value=9_000_000_000):
            ipc_metrics.sock_send_with_timestamp(
                pair.sender, AbortReq(rid="rollback"), clock_domain=DOMAIN
            )
        ipc_metrics.sock_send_with_timestamp(
            pair.sender, AbortReq(rid="foreign"), clock_domain=OTHER_DOMAIN
        )
        with patch.object(tm_module.time, "monotonic_ns", return_value=1_000_000_000):
            first = asyncio.run(manager._recv_from_detokenizer_with_delivery_metric())
            second = asyncio.run(manager._recv_from_detokenizer_with_delivery_metric())
        self.assertEqual([first.rid, second.rid], ["rollback", "foreign"])
        self.assertEqual(self._count(registry), 0.0)


class TestMetricCreation(CustomTestCase):
    def _init(self, tokenizer_worker_num):
        manager = TokenizerManager.__new__(TokenizerManager)
        manager.tokenizer_worker_delivery_seconds = None
        manager.tokenizer_worker_delivery_clock_domain = None
        registry = CollectorRegistry()
        with (
            patch.object(
                tm_module,
                "get_serving",
                return_value=SimpleNamespace(tokenizer_worker_num=tokenizer_worker_num),
            ),
            patch.object(tm_module, "read_clock_domain", return_value=DOMAIN),
            patch(
                "prometheus_client.Histogram",
                side_effect=lambda *a, **k: Histogram(*a, registry=registry, **k),
            ),
        ):
            manager._init_tokenizer_worker_delivery_metric()
        return manager

    def test_single_tokenizer_worker_creates_no_metric(self):
        manager = self._init(1)
        self.assertIsNone(manager.tokenizer_worker_delivery_seconds)
        self.assertIsNone(manager.tokenizer_worker_delivery_clock_domain)

    def test_multiple_tokenizer_workers_create_metric(self):
        manager = self._init(2)
        self.assertIsNotNone(manager.tokenizer_worker_delivery_seconds)
        self.assertEqual(manager.tokenizer_worker_delivery_clock_domain, DOMAIN)


if __name__ == "__main__":
    unittest.main()

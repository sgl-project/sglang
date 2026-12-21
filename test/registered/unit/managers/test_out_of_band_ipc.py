"""The scheduler sends an output's large arrays from their own memory: the receiver
gets what a pickled copy delivered, in the order sent."""

import asyncio
import gc
import pickle
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch
import zmq
import zmq.asyncio

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (
    BatchTokenIDOutput,
    async_sock_recv,
    sock_recv,
    sock_send,
)
from sglang.srt.managers.scheduler_components.output_sender import SenderWrapper
from sglang.srt.state_capturer import indexer_topk as indexer_topk_mod
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.indexer_topk_codec import ZSTD, IndexerTopkEncoder
from sglang.srt.state_capturer.routed_experts_codec import (
    BASE64_INT32,
    RoutedExpertsEncoder,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

LAYERS, WIDTH = 8, 512
# Rows of one megabyte and more leave the pickle; these are 16 KiB each.
LARGE = 90

# Binds the endpoint, takes ``frames`` frames, and dies without closing.
_DYING_RECEIVER = """
import os, sys, zmq
pull = zmq.Context().socket(zmq.PULL)
pull.bind(sys.argv[1])
for _ in range(int(sys.argv[2])):
    pull.recv()
os._exit(0)
"""


def _rows(seed, num_rows, layers=LAYERS, width=WIDTH):
    """int32 [num_rows, layers, width]: each row's ids distinct and unsorted."""
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((num_rows, layers, 2 * width)), axis=-1)
    return order[..., :width].astype(np.int32)


def _output(rid="r", indexer_topk=None, routed_experts=None):
    n = len(indexer_topk) if indexer_topk is not None else 1
    return BatchTokenIDOutput(
        rids=[f"{rid}{i}" for i in range(n)],
        finished_reasons=[{"type": "length"}] * n,
        output_ids_flat=list(range(n)),
        output_ids_offsets=list(range(n + 1)),
        reasoning_tokens=[0] * n,
        completion_tokens=[1] * n,
        input_token_logprobs_val=None,
        input_token_logprobs_idx=None,
        output_token_logprobs_val=None,
        output_token_logprobs_idx=None,
        input_top_logprobs_val=None,
        input_top_logprobs_idx=None,
        output_top_logprobs_val=None,
        output_top_logprobs_idx=None,
        input_token_ids_logprobs_val=None,
        input_token_ids_logprobs_idx=None,
        output_token_ids_logprobs_val=None,
        output_token_ids_logprobs_idx=None,
        output_token_entropy_val=None,
        output_token_sampling_mask=None,
        output_hidden_states=None,
        routed_experts=routed_experts,
        indexer_topk=indexer_topk,
        placeholder_tokens_idx=None,
        placeholder_tokens_val=None,
    )


def _pickled(obj):
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


class _Sockets(CustomTestCase):
    """The scheduler's side connects and the receiver's binds, as in the server."""

    def setUp(self):
        self.context = zmq.Context()
        self.addCleanup(self.context.destroy, linger=0)
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.endpoint = f"ipc://{tmp}/scheduler-out"

    def _push(self):
        push = self.context.socket(zmq.PUSH)
        self.addCleanup(push.close, linger=0)
        push.connect(self.endpoint)
        return push

    def _pull(self):
        pull = self.context.socket(zmq.PULL)
        self.addCleanup(pull.close, linger=0)
        pull.bind(self.endpoint)
        return pull


class TestOutOfBandSend(_Sockets):
    def test_an_output_without_a_large_array_is_the_frame_of_send_pyobj(self):
        pull, sender = self._pull(), SenderWrapper(self._push())
        small = np.arange(64, dtype=np.int16).reshape(4, 2, 8)
        for output in (
            _output(),
            _output(indexer_topk=[_rows(0, 3), None], routed_experts=[small, None]),
        ):
            sender.send_output(output)

            self.assertEqual(pull.recv_multipart(), [_pickled(output)])

    def test_large_rows_arrive_as_a_pickled_copy_delivers_them_in_order(self):
        routes = np.arange(LARGE * 4000, dtype=np.int16).reshape(LARGE, 500, 8)
        outputs = [
            _output("a", indexer_topk=[_rows(1, LARGE)]),
            _output("b"),
            _output(
                "c",
                indexer_topk=[_rows(2, 2), None, _rows(3, 2 * LARGE)],
                routed_experts=[routes, None, routes[:3].copy()],
            ),
            _output("d", indexer_topk=[_rows(4, 1)]),
        ]
        pull, push = self._pull(), self._push()
        for output in outputs:
            sock_send(push, output)
        copied = [sock_recv(pull) for _ in outputs]

        for output in outputs:
            SenderWrapper(push).send_output(output)
        uncopied = [sock_recv(pull) for _ in outputs]

        encode_routes = RoutedExpertsEncoder(BASE64_INT32).encode_per_request
        for output, old, new in zip(outputs, copied, uncopied):
            self.assertEqual(new.rids, output.rids)
            # Every field, and each array's dtype, shape, order and writability.
            self.assertEqual(_pickled(new), _pickled(old))
            self.assertEqual(_pickled(new), _pickled(output))
            # What the detokenizer makes of them.
            for encoding in (BASE64_INT32, ZSTD):
                encode = IndexerTopkEncoder(encoding).encode_per_request
                self.assertEqual(
                    encode(new.indexer_topk), encode(output.indexer_topk), encoding
                )
            self.assertEqual(
                encode_routes(new.routed_experts), encode_routes(old.routed_experts)
            )

    def test_large_arrays_travel_in_frames_of_their_own(self):
        pull, sender = self._pull(), SenderWrapper(self._push())
        rows, routes = _rows(5, LARGE), np.ones((LARGE, 6000, 2), dtype=np.int16)
        output = _output(
            indexer_topk=[rows, _rows(6, 2)], routed_experts=[routes, None]
        )

        sender.send_output(output)

        frames = pull.recv_multipart()
        # The marker, the pickle that refers to the arrays, and the arrays in the
        # order their fields are pickled: routed_experts, then indexer_topk.
        self.assertEqual(len(frames), 4)
        self.assertLess(len(frames[0]) + len(frames[1]), 100_000)
        self.assertEqual(frames[2], routes.tobytes())
        self.assertEqual(frames[3], rows.tobytes())

    def test_the_async_receiver_takes_them(self):
        outputs = [_output("a", indexer_topk=[_rows(7, LARGE)]), _output("b")]
        outputs.append(_output("c", indexer_topk=[_rows(8, LARGE), None]))

        async def receive():
            context = zmq.asyncio.Context()
            pull = context.socket(zmq.PULL)
            pull.bind(self.endpoint)
            try:
                sender = SenderWrapper(self._push())
                for output in outputs:
                    sender.send_output(output)
                return [await async_sock_recv(pull) for _ in outputs]
            finally:
                context.destroy(linger=0)

        received = asyncio.run(receive())

        self.assertEqual(
            [_pickled(r) for r in received], [_pickled(o) for o in outputs]
        )


class TestRowsOutliveTheRequest(_Sockets):
    """ZMQ sends the rows after ``send_output`` returns. They are still the rows
    the request collected once its files are removed and its slots hold another
    request's rows."""

    TOKENS, HELD = 1024, 300

    def test_rows_sent_are_those_collected(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        layers, width = 2, 512
        cache = indexer_topk_mod.NvmeMmapHostCache(
            2 * self.TOKENS,
            layers,
            width,
            "test",
            cache_dir=tmp,
            evict_interval_bytes=0,
        )
        self.addCleanup(cache.destroy)
        capturer = indexer_topk_mod.IndexerTopkCapturer.__new__(
            indexer_topk_mod.IndexerTopkCapturer
        )
        BaseTopkCapturer.__init__(
            capturer,
            2 * self.TOKENS,
            1,
            layers,
            width,
            "cpu",
            "test",
            allocate_device_cache=False,
            host_cache=cache,
        )
        slots = torch.arange(1, self.TOKENS + 1)
        pool = SimpleNamespace(
            req_to_token=torch.zeros((2, self.TOKENS + 1), dtype=torch.int32)
        )
        pool.req_to_token[1, : self.TOKENS] = slots
        expected = _rows(9, self.TOKENS, layers, width)
        cache.write_rows(slots, torch.from_numpy(expected))
        # The first rows come from a held file, the rest from the cache.
        held = indexer_topk_mod.HeldIndexerRows(0)
        held.extend(cache.hold_rows(slots[: self.HELD]), self.HELD)
        rows = capturer.get_topk(
            req_pool_idx=1,
            seqlen=self.TOKENS + 1,
            req_to_token_pool=pool,
            held=held,
        )
        self.assertEqual(rows.shape, expected.shape)

        # No receiver yet: all four megabytes wait in the sender's process.
        SenderWrapper(self._push()).send_output(_output(indexer_topk=[rows.numpy()]))
        # The request is freed, another takes its slots, and the cache is flushed.
        del rows, held
        gc.collect()
        cache.write_rows(slots, torch.full(expected.shape, 77, dtype=torch.int32))
        cache.on_flush_cache()
        reused = [np.full(expected.shape, 78, dtype=np.int32) for _ in range(4)]

        received = sock_recv(self._pull())

        self.assertEqual(received.indexer_topk[0].tobytes(), expected.tobytes())
        del reused


class TestReceiverRestart(_Sockets):
    """A multipart message reaches a receiver whole or not at all: one that takes
    over from a receiver that died inside a message starts at a message."""

    SHAPE = (LARGE, LAYERS, WIDTH)

    def _send_until(self, stop):
        push = self._push()
        for seq in range(20_000):
            if stop.is_set():
                break
            rows = np.full(self.SHAPE, seq, dtype=np.int32)
            sock_send(push, (seq, rows), out_of_band=True)
            time.sleep(0.002)

    def test_a_restarted_receiver_gets_whole_messages_in_order(self):
        stop = threading.Event()
        sender = threading.Thread(target=self._send_until, args=(stop,), daemon=True)
        sender.start()
        self.addCleanup(sender.join, 60)
        self.addCleanup(stop.set)
        # Three messages of three frames, and the first frame of a fourth.
        dying = subprocess.run(
            [sys.executable, "-c", _DYING_RECEIVER, self.endpoint, "10"], timeout=120
        )
        self.assertEqual(dying.returncode, 0)

        pull = self._pull()
        received = []
        while len(received) < 8:
            self.assertTrue(pull.poll(60_000), "nothing reached the new receiver")
            received.append(sock_recv(pull))

        seqs = [seq for seq, _ in received]
        self.assertEqual(seqs, sorted(set(seqs)))
        self.assertGreaterEqual(seqs[0], 3)
        for seq, rows in received:
            self.assertEqual(rows.shape, self.SHAPE)
            self.assertTrue((rows == seq).all(), seq)


if __name__ == "__main__":
    unittest.main()

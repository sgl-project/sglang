# SPDX-License-Identifier: Apache-2.0
"""CPU-only ring and split-ready checks with synthetic HIP packet queues."""

import unittest
from unittest.mock import Mock, patch

import torch
from sglang.srt.distributed.device_communicators.pp_sdma import PipelineSDMA
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MASK = (1 << 32) - 1
BASE = (0x10000, 0x20000)
HEADER = 512
CAP = 768


def _tensor(rank, ptr, size):
    tensor = Mock(device=torch.device("cuda", rank), nbytes=size)
    tensor.data_ptr.return_value = ptr
    tensor.is_contiguous.return_value = True
    tensor.is_conj.return_value = tensor.is_neg.return_value = False
    return tensor


class Link:
    """Run production send/receive, replacing raw HIP calls with checked copies."""

    def __init__(self, slots, split, start):
        self.data = {}
        self.trace = []
        self.flags = {}
        self.current = Mock(cuda_stream=20)
        self.channels = []
        for slot in range(slots):
            first = start + (slot - start) % slots
            value = 0 if start == 0 else (first + 1 - slots) & MASK
            for rank, flag in ((0, 128), (1, 0), (1, 256)):
                self.flags[BASE[rank] + HEADER * slot + flag] = value
        for rank in range(2):
            c = PipelineSDMA.__new__(PipelineSDMA)
            c.rank, c.device = rank, torch.device("cuda", rank)
            c.peers = {1 - rank: BASE[1 - rank]}
            c.slots, c.split_ready = slots, split
            c.capacity, c.minimum, c.timing = CAP, 16, False
            c.sent = c.received = start
            c.stream = Mock(cuda_stream=10)
            c.aux_stream = Mock(cuda_stream=30) if rank and split else None
            c.buffer = Mock()
            c.buffer.data_ptr.return_value = BASE[rank]
            c._signal = self.signal
            c._copy = self.copy
            c._wait = lambda *args, r=rank: self.wait(r, *args)
            self.channels.append(c)

    def wait(self, rank, queue, offset, ticket):
        self.trace.append(("wait", queue, BASE[rank] + offset, ticket))
        assert self.flags[BASE[rank] + offset] == ticket

    def signal(self, queue, address, ticket):
        self.trace.append(("signal", queue, address, ticket))
        self.flags[address] = ticket

    def copy(self, queue, target, source, size):
        self.trace.append(("copy", queue, target, source))
        assert len(self.data[source]) == size
        self.data[target] = self.data[source]


class TestSplitRing(unittest.TestCase):
    def test_three_queued_slots_and_wrap(self):
        for slots in (1, 3):
            for split in (False, True):
                for start in (0, MASK - 3):
                    with self.subTest(slots=slots, split=split, start=start):
                        self._exercise(slots, split, start)

    def _exercise(self, slots, split, start):
        link = Link(slots, split, start)
        tx, rx = link.channels
        with patch.object(torch.cuda, "current_stream", return_value=link.current):
            for begin in range(0, 9, slots):
                # Fill every slot before returning any ACKs. Place the draft
                # entry between main and residual to check the split ordering.
                queued = []
                for i in range(begin, begin + slots):
                    seq = (start + i + 1) & MASK
                    slot = (start + i) % slots
                    payload = BASE[1] + slots * HEADER + slot * CAP
                    header = BASE[1] + slot * HEADER
                    sizes = (23, 255, 128)
                    src = [_tensor(0, p, n) for p, n in enumerate(sizes)]
                    for p, n in enumerate(sizes):
                        link.data[p] = bytes([i * 4 + p]) * n
                    link.trace.clear()
                    offsets, ticket, _ = tx.send(1, src, aux_ordinal=1)
                    self.assertEqual(offsets, {0: 0, 1: 256, 2: 512})
                    self.assertEqual(ticket, seq)
                    for tensor in src:
                        tensor.record_stream.assert_called_once_with(tx.stream)
                    ack = BASE[0] + slot * HEADER + 128
                    prev = (seq - slots) & MASK if start + i >= slots else 0
                    expected = [
                        ("wait", 10, ack, prev),
                        ("copy", 10, payload, 0),
                        ("copy", 10, payload + 256, 1),
                        ("copy", 10, payload + 512, 2),
                        ("signal", 10, header, seq),
                    ]
                    if split:
                        expected.append(expected.pop(2))
                        expected.append(("signal", 10, header + 256, seq))
                    self.assertEqual(link.trace, expected)
                    queued.append((i, ticket, header, ack, payload))

                for i, ticket, header, ack, payload in queued:
                    dst = [_tensor(1, 3 + p, n) for p, n in enumerate(sizes)]
                    entries = [
                        (tensor, ticket, p * 256) for p, tensor in enumerate(dst)
                    ]
                    link.trace.clear()
                    ready = rx.receive(0, entries, aux_index=1)
                    for p, n in enumerate(sizes):
                        self.assertEqual(link.data[3 + p], bytes([i * 4 + p]) * n)
                    expected = [
                        ("wait", 20, header, ticket),
                        ("copy", 20, 3, payload),
                        ("copy", 20, 4, payload + 256),
                        ("copy", 20, 5, payload + 512),
                    ]
                    if split:
                        expected.pop(2)
                        expected.extend(
                            [
                                ("wait", 30, header + 256, ticket),
                                ("copy", 30, 4, payload + 256),
                            ]
                        )
                        self.assertIs(ready, rx.aux_stream.record_event.return_value)
                        rx.aux_stream.wait_stream.assert_called_with(link.current)
                        ready.wait.assert_not_called()
                        dst[1].record_stream.assert_called_once_with(rx.aux_stream)
                    else:
                        self.assertIsNone(ready)
                    expected.append(("signal", 30 if split else 20, ack, ticket))
                    self.assertEqual(link.trace, expected)
                    with self.assertRaises(RuntimeError):
                        rx.receive(0, entries, aux_index=1)
                    self.assertEqual(link.trace, expected)
            self.assertEqual((tx.sent, rx.received), (start + 9, start + 9))
            link.current.wait_stream.assert_not_called()

    def test_fallback_does_not_spend_a_ticket(self):
        link = Link(3, True, 0)
        tx, rx = link.channels
        with patch.object(torch.cuda, "current_stream", return_value=link.current):
            self.assertIsNone(tx.send(1, [_tensor(0, 0, CAP + 1)], aux_ordinal=0))
            self.assertEqual(tx.sent, 0)
            for entries, aux in (([], None), ([(_tensor(1, 5, 32), 1, 0)], 1)):
                with self.assertRaises(RuntimeError):
                    rx.receive(0, entries, aux_index=aux)
            self.assertFalse(link.trace)
            self.assertEqual(rx.received, 0)

    def test_unsplit_advances_aux_heartbeat(self):
        link = Link(1, True, MASK)
        tx, rx = link.channels
        with patch.object(torch.cuda, "current_stream", return_value=link.current):
            link.data[0] = b"x" * 32
            offsets, ticket, _ = tx.send(
                1, [_tensor(0, 0, 32), _tensor(0, 1, 8)], aux_ordinal=1
            )
            self.assertEqual((offsets, ticket), ({0: 0}, 0))
            self.assertEqual(link.flags[BASE[1] + 256], 0)
            self.assertIsNone(rx.receive(0, [(_tensor(1, 2, 32), ticket, 0)]))
            self.assertEqual(link.data[2], link.data[0])
            rx.aux_stream.record_event.assert_not_called()

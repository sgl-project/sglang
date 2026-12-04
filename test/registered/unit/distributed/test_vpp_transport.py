"""VPP scheduling lifetimes and FIFO transport without a model or accelerator."""

import unittest
from collections import deque
from threading import Event
from types import SimpleNamespace

import torch

from sglang.srt.distributed.vpp_transport import (
    P2PWorkGroup,
    VPPSchedulerActivationReceiver,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _CPUWork:
    def __init__(self, payload, error=None):
        self.payload = payload
        self.work = self
        self.entered = Event()
        self.release = Event()
        self.error = error

    def wait(self):
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("CPU work was not released")
        if self.error is not None:
            raise self.error

    def is_completed(self):
        raise AssertionError("CPU P2P progress requires wait(), not is_completed()")


class TestVPPTransport(CustomTestCase):
    def test_send_credit_retains_payload_until_cpu_and_device_work_finish(self):
        """Host metadata completion alone must not release device send credit."""
        cpu = _CPUWork(torch.ones(4))
        device = SimpleNamespace(
            payload=None,
            work=SimpleNamespace(is_completed=lambda: device_done.is_set()),
            wait=lambda: None,
        )
        device_done = Event()
        items = [cpu, device]
        group = P2PWorkGroup(items)
        try:
            self.assertTrue(cpu.entered.wait(timeout=5))
            self.assertFalse(group.poll())
            self.assertEqual(group.payload_bytes(), 16)
            cpu.release.set()
            self.assertTrue(group._done.wait(timeout=5))
            self.assertFalse(group.poll())
            self.assertEqual(group.payload_bytes(), 16)
            device_done.set()
            self.assertTrue(group.poll())
            self.assertEqual(items, [])
            self.assertEqual(group.payload_bytes(), 0)
        finally:
            cpu.release.set()
            group._done.wait(timeout=5)

    def test_cpu_send_failure_propagates_without_releasing_credit(self):
        cpu = _CPUWork(torch.ones(1), error=RuntimeError("send failed"))
        items = [cpu]
        group = P2PWorkGroup(items)
        cpu.release.set()
        self.assertTrue(group._done.wait(timeout=5))
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            group.poll()
        self.assertEqual(items, [cpu])
        self.assertEqual(group.payload_bytes(), 4)

    def test_receiver_consumes_only_the_ready_fifo_head(self):
        """A ready later receive cannot overtake the pending FIFO head."""
        ready = [Event(), Event()]
        ready[1].set()
        handles = deque(
            SimpleNamespace(
                poll_metadata_ready=event.is_set,
                wait=lambda index=index: {"batch_seq": index},
            )
            for index, event in enumerate(ready)
        )
        # The continuous scheduler posts the next receive after every take.
        handles.append(SimpleNamespace(poll_metadata_ready=lambda: False))
        group = SimpleNamespace(
            device="cpu",
            recv_tensor_dict_async=lambda *, tag, all_gather_group, batch_p2p: (
                handles.popleft()
            ),
        )
        receiver = VPPSchedulerActivationReceiver(group, None, batch_p2p=False, tag=17)
        receiver.start()
        receiver.progress()
        self.assertEqual(receiver.receive_count(), 0)
        ready[0].set()
        receiver.progress()
        self.assertEqual(receiver.receive_count(), 1)
        self.assertEqual(receiver.take(), {"batch_seq": 0})
        self.assertEqual(receiver.receive_count(), 0)
        receiver.progress()
        self.assertEqual(receiver.receive_count(), 1)
        self.assertEqual(receiver.take(), {"batch_seq": 1})
        receiver.progress()
        self.assertEqual(receiver.receive_count(), 0)


if __name__ == "__main__":
    unittest.main()

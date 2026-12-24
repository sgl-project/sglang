import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll
from sglang.srt.disaggregation.fake.conn import FakeKVManager, FakeKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import PrefillBootstrapQueue
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestFakeKVSender(unittest.TestCase):
    """A FakeKVSender whose send() never comes must not pin the prefill
    inflight queue forever, and a healthy request must never be failed early."""

    def setUp(self):
        self.mgr = self._make_mgr()
        self.sender = self._make_sender()

    def _make_mgr(self) -> FakeKVManager:
        return FakeKVManager(
            args=KVArgs(),
            disaggregation_mode=DisaggregationMode.PREFILL,
            server_args=MagicMock(),
        )

    def _make_sender(self, mgr=None) -> FakeKVSender:
        return FakeKVSender(
            mgr=self.mgr if mgr is None else mgr,
            bootstrap_addr="fake_addr:1234",
            bootstrap_room=42,
        )

    def _expire_deadline(self, sender: FakeKVSender, by: float = 1.0) -> None:
        """Push the armed deadline `by` seconds past the timeout."""
        sender.waiting_since -= sender.waiting_timeout + by

    def test_fully_cached_request_concludes(self):
        """Regression: a request whose last send carries no pages still reaches
        a terminal poll state instead of accumulating in the inflight queue."""
        self.sender.init(0, 0)
        self.sender.send(np.array([], dtype=np.int32))
        self.assertEqual(self.sender.poll(), KVPoll.Success)

    def test_poll_does_not_read_the_timeout_off_the_manager(self):
        """Regression: a FAKE_BOOTSTRAP_HOST req on a real transfer backend pairs
        FakeKVSender with that backend's KVManager, which defines no
        waiting_timeout in prefill mode. Reading the knob off the manager raised
        AttributeError in the scheduler loop on the first poll after init()."""

        class ManagerWithoutWaitingTimeout:
            pass

        sender = self._make_sender(mgr=ManagerWithoutWaitingTimeout())
        sender.init(1, 0)
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)

        self._expire_deadline(sender)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_queue_and_prefill_time_is_not_charged_to_the_deadline(self):
        """The scheduler stops polling between init() and the last send, so the
        deadline starts at the first poll. Arming it at init() instead would fail
        a healthy request that merely queued for longer than the timeout."""
        self.sender.init(1, 0)
        self.assertIsNone(self.sender.waiting_since)

        after_init = time.monotonic()
        self.assertEqual(self.sender.poll(), KVPoll.WaitingForInput)
        self.assertGreaterEqual(self.sender.waiting_since, after_init)

    def test_a_fake_prefill_server_enqueues_a_request(self):
        """Regression: the bootstrap queue asks its manager for the deferred
        bootstrap of the real backends, which the fake one has none of."""
        queue = MagicMock(kv_manager=self.mgr)
        queue._check_if_req_exceed_kv_capacity.return_value = False
        req = SimpleNamespace(
            to_finish=None, finished_reason=None, bootstrap_host="10.0.0.1"
        )
        with patch("sglang.srt.disaggregation.prefill.move") as move:
            PrefillBootstrapQueue.add(queue, req, num_kv_heads=1)
        queue.create_sender.assert_called_once_with(req, 1)
        move.assert_called_once_with([req], queue.queue)


if __name__ == "__main__":
    unittest.main()

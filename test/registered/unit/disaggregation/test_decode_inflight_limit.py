"""Check admission against live request capacity without a transfer engine."""

import unittest
from types import SimpleNamespace

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestDecodeInflightLimit(unittest.TestCase):
    def setUp(self):
        self.queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        self.queue.req_to_token_pool = SimpleNamespace(size=256)
        self.queue.scheduler = SimpleNamespace(
            get_max_running_requests=lambda: 256,
            running_batch=SimpleNamespace(reqs=range(24)),
            waiting_queue=range(8),
        )

    def test_unset_keeps_old_limit(self):
        self.assertEqual(self.queue._prealloc_inflight_limit(), 36)

    def test_parked_and_running_share_the_budget(self):
        self.queue._max_inflight_override = 256
        self.assertEqual(self.queue._prealloc_inflight_limit(), 224)
        self.queue.scheduler.get_max_running_requests = lambda: 64
        self.assertEqual(self.queue._prealloc_inflight_limit(), 32)
        self.queue.scheduler.get_max_running_requests = lambda: 16
        self.assertEqual(self.queue._prealloc_inflight_limit(), 0)

    def test_explicit_cap_and_physical_slots(self):
        self.queue._max_inflight_override = 72
        self.assertEqual(self.queue._prealloc_inflight_limit(), 72)
        self.queue.req_to_token_pool.size = 48
        self.assertEqual(self.queue._prealloc_inflight_limit(), 16)


if __name__ == "__main__":
    unittest.main()

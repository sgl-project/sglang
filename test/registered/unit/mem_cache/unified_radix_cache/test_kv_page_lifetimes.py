"""Device-residency contract on both GPU TreeCore implementations."""

import unittest

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.page_lifetimes import PageScenarios
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class GPUPageScenarios(PageScenarios):
    device = "cuda"

    def test_event_queue_does_not_drive_page_metrics(self):
        for events in (False, True):
            with self.subTest(events=events):
                self.build(events=events)
                self.cache.take_events()
                tokens = self._make_seq(100, 2)
                node = self.insert(tokens)
                self.expected.adopt(self.now, 0, 1)
                self.assertEqual(bool(self.cache.take_events()), events)
                for _ in range(2):
                    self.now += 3
                    self.cache.record_page_reuse(node, 8)
                    self.expected.reuse(self.now, 0, 1)
                    self.check()
                self.evict(self.now + 5, tokens)

    def test_hybrid_counts_only_full_pages(self):
        self.build(hybrid=True)
        tokens = self._make_seq(200, 3)
        self.insert(tokens)
        self.expected.adopt(0, 0, 1, 2)
        self.evict(13, tokens)

    def test_demotion_failed_load_and_new_admitted_residency(self):
        self.build(hicache=True, rate=0.5, draws=[0.1, 0.9, 0.2, 0.3])
        tokens = self._make_seq(100, 2)
        node = self.insert(tokens)
        self.expected.adopt(0, 0)
        self._backup_node(self.cache, node)
        self.evict(5, tokens)
        self.now = 7
        self.assertFalse(self.cache.load_back(node, mem_quota=0))
        self.assertEqual(fixtures.match_prefix(self.cache, tokens).device_prefix_len, 0)
        self.check()
        self.now = 10
        req = self.request("restore", tokens)
        self.assertEqual(req.host_hit_length, 8)
        self.admit(req)
        self.assertEqual(req.prefix_len, 8)
        self._finish_pending_loads(self.cache)
        self.cache.unlock(req.lock)
        self.expected.adopt(10, 0, 1)
        self.expected.reuse(10, 0, 1)
        self.check()
        self.now = 14
        second = self.request("resident", tokens)
        self.admit(second)
        self.cache.unlock(second.lock)
        self.expected.reuse(14, 0, 1)
        self.check()
        self.evict(21, tokens)
        self.now = 25
        self.assertEqual(self.cache.evict_host(8), 8)
        self.check()


class TestPythonPageLifetimes(GPUPageScenarios, CustomTestCase):
    backend = "python"


class TestRustPageLifetimes(GPUPageScenarios, CustomTestCase):
    backend = "rust"


if __name__ == "__main__":
    unittest.main()

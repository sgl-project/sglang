import time
import unittest
from unittest.mock import Mock, patch

import torch
import torch.distributed as dist

from sglang.srt.elastic_ep.live_prepare import LiveScalePreparation
from sglang.srt.elastic_ep.live_scale import LiveScaleCoordinator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLiveScale(unittest.TestCase):
    def setUp(self):
        self.store = dist.TCPStore("127.0.0.1", 0, 1, True)
        self.coordinator = LiveScaleCoordinator(Mock())
        self.coordinator.runner._elastic_global_rank.return_value = 0

    def preparations(self, operation):
        return [
            LiveScalePreparation(self.store, rank, 1, 2, 5, operation, "layout")
            for rank in range(2)
        ]

    def test_repeated_grow_retires_discovery_before_metadata(self):
        initial_keys = self.store.num_keys()
        key = "elastic_ep/live_operation/1/2"
        for operation in ("first", "second"):
            self.store.set(key, operation)
            survivor, joiner = self.preparations(operation)
            for peer in (survivor, joiner):
                peer.start(lambda: None)
            joiner.wait_connected()
            joiner.mark_ready()
            for peer in (survivor, joiner):
                self.assertTrue(peer.done.wait(5))
                self.assertEqual(peer.poll(), 1, peer.error)

            self.coordinator.preparation = survivor
            with (
                patch(
                    "sglang.srt.distributed.utils.get_global_tcp_store",
                    return_value=self.store,
                ),
                patch(
                    "sglang.srt.elastic_ep.elastic_ep.ElasticEPStateManager.instance"
                ) as state,
                patch("sglang.srt.runtime_context.get_exec") as config,
                patch.object(dist, "all_reduce"),  # Only one surviving rank.
            ):
                state.return_value.pending_since = time.monotonic()
                state.return_value.active_ranks = torch.tensor([1])
                config.return_value.moe.elastic_ep_scale_timeout = 5
                self.assertTrue(self.coordinator.prepare(1, 2))
            self.assertFalse(self.store.check([key]))
            self.assertTrue(survivor.store.check(["manifest/0", "manifest/1"]))
            self.coordinator.complete_preparation()
            joiner.store.clear()
            self.assertEqual(self.store.num_keys(), initial_keys)

    def test_joiner_connection_error_reaches_survivor(self):
        survivor, joiner = self.preparations("failed")
        survivor.start(lambda: None)
        joiner.start(Mock(side_effect=RuntimeError("joiner connection failed")))
        for peer in (survivor, joiner):
            self.assertTrue(peer.done.wait(5))
            self.assertEqual(peer.poll(), -1)
            self.assertIn("joiner connection failed", peer.error)

    def test_control_target_requires_consensus(self):
        for votes, target in (([6, 0], 0), ([6, 6], 6), ([0, -2], -2)):
            self.coordinator.observe_control_targets(votes)
            self.assertEqual(self.coordinator.agreed_target, target)
        with self.assertRaisesRegex(RuntimeError, "restart required"):
            self.coordinator.observe_control_targets([6, -1])
        with self.assertRaisesRegex(RuntimeError, "Conflicting"):
            self.coordinator.observe_control_targets([6, 8])


if __name__ == "__main__":
    unittest.main()

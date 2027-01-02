"""A joiner leaves its ready barrier on the post-scale rebalance path, as survivors do.

Survivors set ``has_scaled`` when they commit the grow, which switches the next EPLB
rebalance to a flat topology, global ranks and a layout shared from rank 0. A joiner
left on the legacy path plans its P2P moves as local rank 0 against a layout of its
own, which no peer's plan matches, so the rebalance hangs."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor import model_runner as model_runner_module
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

WIDTH = 4


class TestJoinerPostScaleRebalance(unittest.TestCase):
    def setUp(self):
        self.state = SimpleNamespace(has_scaled=False)
        self.seen_at_rearm = []
        self.manager = mock.Mock(spec=["instance", "mark_warming_up"])
        self.manager.instance.return_value = self.state

    def _finish_ready(self, barrier_error=None):
        runner = ModelRunner.__new__(ModelRunner)

        def barrier(*, target_size, log_tag):
            if barrier_error is not None:
                raise barrier_error

        runner._elastic_scale_ready_barrier = barrier
        runner._rearm_eplb_after_elastic_scale = lambda: self.seen_at_rearm.append(
            self.state.has_scaled
        )
        with mock.patch.object(
            model_runner_module, "ElasticEPStateManager", self.manager
        ):
            runner._finish_joiner_ready(WIDTH)

    def test_recover_joiner_takes_the_post_scale_path(self):
        self._finish_ready()
        self.assertTrue(self.state.has_scaled)
        # rebalance() reads has_scaled the first time it runs after the re-arm.
        self.assertEqual(self.seen_at_rearm, [True])
        self.manager.mark_warming_up.assert_called_once_with()

    def test_a_failed_barrier_leaves_the_state_alone(self):
        """Survivors commit nothing when the barrier fails, so neither may we."""
        with self.assertRaises(RuntimeError):
            self._finish_ready(barrier_error=TimeoutError("barrier"))
        self.assertFalse(self.state.has_scaled)
        self.assertEqual(self.seen_at_rearm, [])


if __name__ == "__main__":
    unittest.main()

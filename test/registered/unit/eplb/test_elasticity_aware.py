"""Unit tests for elasticity-aware EPLB rebalancing."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.eplb.eplb_algorithms.elasticity_aware import rebalance_experts
from sglang.test.test_utils import CustomTestCase


def _rebalance(active_ranks, num_gpus=2):
    weight = torch.tensor([[1.0, 2.0]])
    return rebalance_experts(
        weight,
        num_replicas=4,
        num_groups=1,
        num_nodes=1,
        num_gpus=num_gpus,
        enable_hierarchical=False,
        active_ranks=active_ranks,
    )


class TestElasticityAwareEPLB(CustomTestCase):
    def test_active_ranks_slice_beyond_num_gpus(self):
        """Trailing active_ranks entries beyond num_gpus must be ignored.

        Counting them as active skips inactive-rank padding and changes the layout.
        """
        active_ranks = torch.tensor([1, 0, 1, 1])

        phy2log, log2phy, logcnt = _rebalance(active_ranks)
        expected = _rebalance(active_ranks[:2])

        self.assertTrue(torch.equal(phy2log, expected[0]))
        self.assertTrue(torch.equal(log2phy, expected[1]))
        self.assertTrue(torch.equal(logcnt, expected[2]))
        self.assertTrue(torch.equal(phy2log, torch.tensor([[1, 0, 0, 0]])))
        self.assertTrue(torch.equal(log2phy, torch.tensor([[[1], [0]]])))
        self.assertTrue(torch.equal(logcnt, torch.tensor([[1, 1]])))

    def test_active_ranks_shorter_than_num_gpus(self):
        """active_ranks shorter than num_gpus must raise ValueError."""
        with self.assertRaisesRegex(ValueError, "active_ranks must cover num_gpus"):
            _rebalance(torch.tensor([1, 0, 1]), num_gpus=4)


if __name__ == "__main__":
    unittest.main()

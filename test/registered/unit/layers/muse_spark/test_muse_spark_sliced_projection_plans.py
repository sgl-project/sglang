"""The construction-time vote of Muse Spark's sliced projections: a (shape, rows)
plan is used only if every rank validated it, and no plan means no slicing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.communication import muse_spark_sliced_projection as sliced
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Group:
    rank_in_group = 0

    def __init__(self, other_votes):
        self.other_votes = other_votes
        self.calls = 0

    def all_gather_object(self, mine):
        self.calls += 1
        return [mine, *self.other_votes]


class TestMuseSparkSlicedProjectionPlans(CustomTestCase):
    def setUp(self):
        patcher = patch.object(sliced, "_AGREED", None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _agree(self, mine, others):
        group = _Group(others)
        with patch.object(sliced, "_local_plans", return_value=mine):
            count = sliced.agree_slice_plans(group, lease=None)
        return count, group

    def test_intersection_of_all_ranks(self):
        a, b, c = (4096, 8192, 16), (4096, 8192, 17), (8192, 4096, 32)
        count, _ = self._agree([a, b, c], [[a, c], [c, a, b]])
        self.assertEqual(count, 2)
        self.assertEqual(sliced._AGREED, frozenset({a, c}))

    def test_one_empty_vote_turns_every_plan_off(self):
        count, _ = self._agree([(4096, 8192, 16)], [[], [(4096, 8192, 16)]])
        self.assertEqual(count, 0)
        x = torch.zeros((16, 8192), dtype=torch.bfloat16)
        weight = torch.zeros((4096, 8192), dtype=torch.bfloat16)
        lease = SimpleNamespace(rank=0, world_size=8)
        self.assertIsNone(sliced.sliced_projection(lease, x, weight))

    def test_the_vote_runs_once(self):
        _, group = self._agree([(4096, 8192, 16)], [[(4096, 8192, 16)]])
        with patch.object(sliced, "_local_plans", return_value=[]):
            self.assertEqual(sliced.agree_slice_plans(group, lease=None), 1)
        self.assertEqual(group.calls, 1)

    def test_rows_and_shapes_outside_the_agreed_plans_decline(self):
        self._agree([(4096, 8192, 16)], [[(4096, 8192, 16)]])
        lease = SimpleNamespace(rank=0, world_size=8)
        weight = torch.zeros((4096, 8192), dtype=torch.bfloat16)
        other_rows = torch.zeros((17, 8192), dtype=torch.bfloat16)
        self.assertIsNone(sliced.sliced_projection(lease, other_rows, weight))
        other_dtype = torch.zeros((16, 8192), dtype=torch.float16)
        self.assertIsNone(sliced.sliced_projection(lease, other_dtype, weight))
        self.assertIsNone(sliced.sliced_projection(None, other_rows, weight))

    def test_switch_off_votes_the_empty_set(self):
        # The opt-in switch is off by default, so this rank offers no plan.
        lease = SimpleNamespace(has_multicast=True, world_size=8)
        self.assertEqual(sliced._local_plans(lease), [])


if __name__ == "__main__":
    unittest.main()

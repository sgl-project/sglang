"""relabel_to_current_placement: keeps every per-rank expert set, so balance is the
proposal's, while moving as few weights as that allows."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.eplb.eplb_algorithms import deepseek
from sglang.srt.eplb.eplb_algorithms.relabel import relabel_to_current_placement
from sglang.test.test_utils import CustomTestCase


def _rank_sets(p2l, num_local):
    """Per layer, the sorted multiset of each rank's slots, in rank order."""
    layers, physical = p2l.shape
    view = p2l.view(layers, physical // num_local, num_local)
    return [
        [sorted(view[l, r].tolist()) for r in range(view.shape[1])]
        for l in range(layers)
    ]


class TestRelabelToCurrentPlacement(CustomTestCase):
    def test_a_permuted_copy_of_the_current_layout_moves_nothing(self):
        old = torch.tensor([[0, 1, 2, 3, 4, 5], [5, 4, 3, 2, 1, 0]])
        # Same rank sets, rotated across ranks and reordered within them.
        new = torch.tensor([[5, 4, 1, 0, 3, 2], [0, 1, 4, 5, 3, 2]])
        out = relabel_to_current_placement(new, old, num_local_physical_experts=2)
        self.assertTrue(torch.equal(out, old))

    def test_keeps_every_rank_set_of_the_proposal(self):
        """Packs move between ranks whole, so per-rank loads are the proposal's."""
        torch.manual_seed(0)
        num_logical, num_ranks, num_local, layers = 16, 4, 6, 5

        def layout(weight):
            return deepseek.rebalance_experts(
                weight,
                num_ranks * num_local,
                1,
                1,
                num_ranks,
                enable_hierarchical=False,
            )[0]

        old = layout(torch.rand(layers, num_logical) ** 4)
        new = layout(torch.rand(layers, num_logical) ** 4)
        out = relabel_to_current_placement(new, old, num_local)
        for got, want in zip(_rank_sets(out, num_local), _rank_sets(new, num_local)):
            self.assertEqual(sorted(got), sorted(want))
        self.assertLessEqual(int((out != old).sum()), int((new != old).sum()))

    def test_ranks_outside_movable_stay_put(self):
        old = torch.tensor([[0, 1, 2, 3, 4, 5]])
        new = torch.tensor([[4, 5, 0, 0, 0, 1]])
        out = relabel_to_current_placement(
            new, old, num_local_physical_experts=2, movable_ranks=[0, 2]
        )
        # Rank 1's reserved slice is untouched; ranks 0 and 2 swap to match old.
        self.assertEqual(out[0, 2:4].tolist(), [0, 0])
        self.assertEqual(out.tolist(), [[0, 1, 0, 0, 4, 5]])

    def test_unfilled_slots_are_not_counted_as_logical_zero(self):
        old = torch.tensor([[0, -1, 2, 3]])
        new = torch.tensor([[2, 3, 0, -1]])
        out = relabel_to_current_placement(new, old, num_local_physical_experts=2)
        self.assertTrue(torch.equal(out, old))


if __name__ == "__main__":
    unittest.main()

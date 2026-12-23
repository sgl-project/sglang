"""The int_exact sampler's per-row contract: a row's token does not depend on the other
rows of its batch, every row returns an in-vocabulary id, and top-p is measured against
the whole distribution as the default sampler measures it."""

import unittest

import torch

from sglang.kernels.ops.sampling.int_exact_sampling import (
    int_exact_argmax,
    int_exact_sample,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _sample(logits, temps, top_ks, top_ps=None, positions=None):
    B = logits.shape[0]
    return int_exact_sample(
        logits,
        torch.tensor(temps),
        torch.tensor(top_ks),
        torch.tensor(top_ps or [1.0] * B),
        torch.zeros(B),
        torch.full((B,), 42),
        torch.tensor(positions or [7] * B),
    )


class TestIntExactSample(CustomTestCase):
    def test_top_k_one_row_is_greedy_next_to_sampled_rows(self):
        # Both logits scale by 1.25 to the same fp32 value: only the unscaled
        # argmax, which an all-greedy batch takes, separates them.
        row = [1.5, 1.5000001192092896, 0.0]
        alone = int_exact_argmax(torch.tensor([row]))
        mixed = _sample(torch.tensor([row, [0.3, 0.2, 0.1]]), [1.25, 0.7], [1, 3])
        self.assertEqual(mixed[0].item(), alone.item())

    def test_row_without_support_returns_an_in_vocabulary_id(self):
        logits = torch.full((2, 5), -float("inf"))
        logits[1, 0] = float("nan")
        ids = _sample(logits, [1.0, 1.0], [5, 5])
        self.assertTrue(((ids >= 0) & (ids < 5)).all(), ids)

    def test_top_p_is_measured_on_the_whole_distribution(self):
        # Weights 4:3:2:1, top_k=2, top_p=0.5: the mass before token 1 is 0.4 of the
        # whole distribution, so token 1 stays in the support.
        logits = torch.log(torch.tensor([[4.0, 3.0, 2.0, 1.0]]))
        seen = {
            _sample(logits, [1.0], [2], [0.5], [pos]).item() for pos in range(200)
        }
        self.assertEqual(seen, {0, 1})


if __name__ == "__main__":
    unittest.main()

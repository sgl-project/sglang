"""DFLASH sampled accept on CPU, which has no Triton device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dflash_utils import (
    compute_dflash_sampling_correct_drafts_and_bonus,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")

VOCAB = 32


class TestDFlashSampledAccept(CustomTestCase):
    def _accept(self, candidates, target_logits):
        bs = candidates.shape[0]
        return compute_dflash_sampling_correct_drafts_and_bonus(
            candidates=candidates,
            next_token_logits=target_logits,
            sampling_info=SimpleNamespace(
                temperatures=torch.ones(bs, 1),
                top_ps=None,
                top_ks=None,
                min_ps=None,
                sampling_seeds=None,
                facts=SamplingFacts(),
            ),
            threshold_single=1.0,
            threshold_acc=1.0,
        )

    def test_accepts_until_the_target_disagrees(self):
        candidates = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        # The target puts all its mass on one token per row.
        predicted = torch.tensor([[2, 3, 4, 9], [6, 10, 11, 12]])
        target_logits = torch.nn.functional.one_hot(predicted, VOCAB) * 1000.0

        correct_len, bonus = self._accept(candidates, target_logits.view(-1, VOCAB))

        self.assertEqual(correct_len.tolist(), [3, 1])
        self.assertEqual(bonus.tolist(), [9, 10])

    def test_committed_token_follows_the_target_distribution(self):
        torch.manual_seed(0)
        bs, probs = 20000, torch.tensor([0.1, 0.2, 0.3, 0.4])
        candidates = torch.tensor([[0, 1]]).expand(bs, 2)
        target_logits = probs.log().expand(bs * 2, 4)

        correct_len, bonus = self._accept(candidates, target_logits)

        first = torch.where(correct_len > 0, candidates[:, 1], bonus)
        freq = torch.bincount(first, minlength=4) / bs
        torch.testing.assert_close(freq, probs, atol=0.02, rtol=0)


if __name__ == "__main__":
    unittest.main()

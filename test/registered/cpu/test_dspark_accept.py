"""DSPARK sampled accept on CPU, which has no Triton device."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptSampling
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")

VOCAB = 32


class TestDSparkSampledAccept(CustomTestCase):
    def test_accepts_until_the_target_disagrees(self):
        candidates = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]])
        # The target puts all its mass on one token per row.
        predicted = torch.tensor([[2, 3, 4, 9], [6, 10, 11, 12]])
        bs, rows = candidates.shape
        target_logits = torch.nn.functional.one_hot(predicted, VOCAB) * 1000.0
        draft_probs = torch.nn.functional.one_hot(candidates[:, 1:], VOCAB).float()

        correct_len, bonus, cap_trim_lens = AcceptSampling.execute(
            candidates=candidates,
            target_logits=target_logits.view(bs * rows, VOCAB),
            draft_probs=draft_probs,
            sampling_info=SimpleNamespace(
                temperatures=torch.ones(bs, 1),
                top_ps=None,
                top_ks=None,
                min_ps=None,
                sampling_seeds=None,
                facts=SamplingFacts(),
            ),
            draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
            gamma=rows - 1,
            verify_num_draft_tokens=rows,
        )

        self.assertEqual(correct_len.tolist(), [3, 1])
        self.assertEqual(bonus.tolist(), [9, 10])
        self.assertEqual(cap_trim_lens.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()

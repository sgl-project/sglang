"""SpeculativeSamplingMaskCapture reports logprobs normalized over the recorded support."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSpecSamplingMaskLogprobs(CustomTestCase):
    def test_logprobs_are_normalized_when_the_kept_mass_is_above_one(self):
        """Top-p renormalization multiplies by a rounded reciprocal, so it can leave more than 1."""
        above_one = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0)).item()
        target_probs = torch.tensor(
            [[[0.0, above_one, 0.0, 0.0], [0.75, 0.0, 0.2501, 0.0]]]
        )
        capture = SpeculativeSamplingMaskCapture(
            target_probs=target_probs,
            batch_indices=torch.tensor([0]),
            max_top_k=3,
            support_capture_indices=torch.tensor([0]),
        )

        output = capture.build_output(
            accept_tokens=torch.tensor([[1, 2]]), accept_lens=torch.tensor([2])
        )

        self.assertTrue((output.statuses == int(SamplingMaskStatus.OK)).all())
        self.assertEqual(output.lengths.tolist(), [[1, 2]])
        self.assertEqual(output.selected_logprobs[0, 0].item(), 0.0)
        self.assertEqual(output.support_logprobs[0, 0, 0].item(), 0.0)
        self.assertEqual(
            output.selected_logprobs[0, 1], output.support_logprobs[0, 1, 1]
        )
        torch.testing.assert_close(
            output.support_logprobs.exp().sum(-1), torch.ones(1, 2)
        )


if __name__ == "__main__":
    unittest.main()

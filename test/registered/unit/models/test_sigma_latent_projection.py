import math
import unittest

import torch

from sglang.srt.models.nemotron_labs_sigma import (
    SigmaLatentInputProjection,
    SigmaLatentOutputProjection,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSigmaLatentProjection(CustomTestCase):
    def test_noise_limits_and_midpoint_under_autocast(self):
        layer = SigmaLatentInputProjection(16, 2)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(2, 16))
        z = torch.arange(32, dtype=torch.float64).reshape(1, 2, 16)
        # At the clean limit normalization undoes the 1/sqrt(16) latent
        # scale. At pure noise the latent already has unit variance.
        for gamma, scale in [(-100.0, 4.0), (0.0, math.sqrt(32 / 17)), (100.0, 1.0)]:
            with self.subTest(gamma=gamma), torch.autocast("cpu", dtype=torch.bfloat16):
                actual = layer(z, torch.tensor(gamma))
                torch.testing.assert_close(actual, (z[..., :2] * scale).float())

    def test_output_prior_and_posterior_mean(self):
        head = torch.nn.Linear(1, 2, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            head.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        hidden = torch.ones(1, 1, 1, dtype=torch.bfloat16)
        # Unequal row norms must not bias the posterior toward either token.
        matrix = torch.tensor([[3.0, 0.0], [0.0, 5.0]])
        z = torch.tensor([[[0.0, math.sqrt(2.0)]]])
        for use_prior, expected in [(True, [1.0, 1.0]), (False, [1.0, -1.0])]:
            layer = SigmaLatentOutputProjection(
                head, matrix, use_output_prior=use_prior
            )
            with (
                self.subTest(use_prior=use_prior),
                torch.autocast("cpu", dtype=torch.bfloat16),
            ):
                logits, mean = layer(hidden, z, torch.tensor(0.0))
            target = torch.tensor([[expected]])
            torch.testing.assert_close(logits, target)
            torch.testing.assert_close(mean, target.softmax(-1))


if __name__ == "__main__":
    unittest.main()

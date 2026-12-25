# SPDX-License-Identifier: Apache-2.0
"""Row ownership must not perturb DSpark's rejection probabilities."""

import unittest

import torch

from sglang.kernels.ops.sampling.softmax_triton import temperature_softmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import softmax_temp_triton
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.version.hip, "requires ROCm")
class TestVerifySplitSoftmax(CustomTestCase):
    def test_target_with_masked_splits(self):
        generator = torch.Generator(device="cuda").manual_seed(3913)
        temps = torch.linspace(0.2, 1.5, 32, device="cuda")[:, None]
        for vocab in (65537, 200064):
            with self.subTest(vocab=vocab):
                logits = torch.randn(
                    (32, vocab + 8), device="cuda", generator=generator
                )[:, :vocab]
                logits[:, 4096:12288] = -torch.inf
                logits[0, :-1] = -torch.inf
                full = temperature_softmax(logits, temps, batch_invariant=True)
                torch.testing.assert_close(
                    full, torch.softmax(logits / temps, dim=-1), rtol=1e-5, atol=1e-6
                )
                self.assertEqual(full[0, -1].item(), 1.0)
                row = temperature_softmax(logits[1:2], temps[1:2], batch_invariant=True)
                self.assertTrue(torch.equal(row, full[1:2]))

    def test_draft_uneven_shards(self):
        # The input spans multiple vocabulary blocks per CTA for the full batch,
        # but fewer blocks for each rank if it picks its own reduction geometry.
        bs, gamma, vocab = 17, 7, 200064
        gen = torch.Generator(device="cuda").manual_seed(2055)
        logits = torch.randn(
            (bs, gamma, vocab), device="cuda", dtype=torch.bfloat16, generator=gen
        )
        temps = torch.linspace(0.25, 1.5, bs, device="cuda")
        full = softmax_temp_triton(
            logits=logits.flatten(0, 1), temperatures=temps, rows_per_request=gamma
        ).view(bs, gamma, vocab)
        for rank in range(4):
            local = softmax_temp_triton(
                logits=logits[rank::4].flatten(0, 1),
                temperatures=temps[rank::4],
                rows_per_request=gamma,
                reduction_rows=bs * gamma,
            )
            self.assertTrue(torch.equal(local.view(-1, gamma, vocab), full[rank::4]))


if __name__ == "__main__":
    unittest.main()

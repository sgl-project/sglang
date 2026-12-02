"""CPU shape checks for DSA head-gate width matching."""

import torch

from sglang.srt.layers.attention.dsa.head_gate import _match_head_gate_q_scale
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestMatchHeadGateQScale(CustomTestCase):
    def test_small_head_count_broadcasts_to_q_scale(self):
        weights = torch.arange(32, dtype=torch.float32).view(2, 16)
        q_scale = torch.ones(2, 32, 1)

        out = _match_head_gate_q_scale(weights, q_scale)

        self.assertEqual(tuple(out.shape), (2, 32))
        self.assertEqual(out[0, 0].item(), weights[0, 0].item())
        self.assertEqual(out[0, 1].item(), weights[0, 0].item())
        self.assertEqual(out[0, 2].item(), weights[0, 1].item())

    def test_matching_width_is_unchanged(self):
        weights = torch.arange(64, dtype=torch.float32).view(2, 32)
        q_scale = torch.ones(2, 32, 1)

        out = _match_head_gate_q_scale(weights, q_scale)

        self.assertIs(out, weights)

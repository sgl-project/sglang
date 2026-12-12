"""CPU boundary checks for EAGLE graph top-k clamping."""

import torch

from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    _clamp_topk_for_graph,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEagleTopkClamp(CustomTestCase):
    def test_clamps_probabilities_and_indices(self):
        topk_p = torch.tensor([-0.5, 0.25, 1.5], dtype=torch.float32)
        topk_index = torch.tensor([-1, 3, 99], dtype=torch.int64)

        clamped_p, clamped_index = _clamp_topk_for_graph(topk_p, topk_index, 10)

        self.assertEqual(clamped_p.tolist(), [0.0, 0.25, 1.0])
        self.assertEqual(clamped_index.tolist(), [0, 3, 9])

    def test_leaves_in_range_values_unchanged(self):
        topk_p = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
        topk_index = torch.tensor([0, 2, 9], dtype=torch.int64)

        clamped_p, clamped_index = _clamp_topk_for_graph(topk_p, topk_index, 10)

        self.assertTrue(torch.equal(clamped_p, topk_p))
        self.assertTrue(torch.equal(clamped_index, topk_index))

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.models.unlimited_ocr_v2_support.greedy_graph import UocrGreedyGraph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestUocrGreedyGraphRecordedIds(CustomTestCase):
    def test_captured_rows_take_the_sampler(self):
        """Recorded ids skip the sampler, so a batch with captured rows must not use them."""
        graph = UocrGreedyGraph(max_bs=2, device="cpu")
        graph.ids.copy_(torch.tensor([3, 5]))
        logits_output = SimpleNamespace(next_token_logits=torch.zeros(2, 8))
        for capture_rows, expected in ((None, [3, 5]), (torch.tensor([1]), None)):
            with self.subTest(capture_rows=capture_rows):
                forward_batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(is_decode=lambda: True),
                    return_logprob=False,
                    sampling_info=SimpleNamespace(
                        facts=SimpleNamespace(all_greedy=True, edits_logits=False),
                        sampling_mask_batch_indices=capture_rows,
                    ),
                )
                graph._replayed_batch = forward_batch
                ids = graph.recorded_ids(logits_output, forward_batch)
                self.assertEqual(None if ids is None else ids.tolist(), expected)


if __name__ == "__main__":
    unittest.main()

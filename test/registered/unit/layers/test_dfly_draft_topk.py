import unittest

import torch

from sglang.srt.speculative.dfly_utils import _build_draft_topk_torch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDFlyDraftTopk(unittest.TestCase):
    def test_packs_ragged_rows_and_appends_only_the_causal_block(self):
        history = torch.tensor(
            [
                [[10, -1, 20, -1], [-1, -1, -1, -1]],
                [[-1, -1, -1, -1], [30, 31, 32, 33]],
            ],
            dtype=torch.int32,
        )
        slots = torch.tensor([[100, 101, 102], [200, 201, 202]])
        rows = torch.full((2, 7, 7), -2, dtype=torch.int32)
        counts = torch.full((7,), -2, dtype=torch.int32)

        _build_draft_topk_torch(history, torch.tensor([1, 0]), slots, rows, counts)

        for layer, requested in enumerate(([[], [10, 20]], [[30, 31, 32, 33], []])):
            expected = []
            for past, block in zip(requested, slots.tolist()):
                for length in range(1, 4):
                    valid = past + block[:length]
                    expected.append(valid + [-1] * (7 - len(valid)))
            self.assertEqual(rows[layer, :6].tolist(), expected)
        self.assertEqual(counts.tolist(), [5, 6, 7, 3, 4, 5, -2])
        self.assertTrue(torch.all(rows[:, 6] == -2))


if __name__ == "__main__":
    unittest.main()

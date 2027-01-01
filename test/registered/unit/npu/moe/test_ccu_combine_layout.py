import unittest

import torch

from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    _fullmesh_to_ccu_indices,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")


class TestFullmeshToCcuIndices(CustomTestCase):
    @staticmethod
    def _reference(topk_ids, active_mask, local_expert_num, ep_world_size):
        rows, top_k = topk_ids.shape
        pairs = []
        for row in range(rows):
            for k in range(top_k):
                if active_mask is None or bool(active_mask[row]):
                    pairs.append((int(topk_ids[row, k]), row * top_k + k))
        pairs.sort(key=lambda item: (item[0], item[1]))
        rank_start = [0] * ep_world_size
        for rank in range(1, ep_world_size):
            rank_start[rank] = sum(
                expert // local_expert_num < rank for expert, _ in pairs
            )
        result = torch.zeros(rows * top_k, dtype=torch.int32)
        for sorted_pos, (expert, original_index) in enumerate(pairs):
            result[original_index] = sorted_pos - rank_start[expert // local_expert_num]
        return result

    def test_matches_independent_reference(self):
        for rows, active_rows in [(64, 64), (64, 1), (64, 4), (4, 4)]:
            with self.subTest(rows=rows, active_rows=active_rows):
                positions = torch.arange(rows)
                offsets = torch.arange(10)
                topk_ids = ((positions[:, None] * 10 + offsets[None, :]) % 512).to(
                    torch.int32
                )
                active_mask = (
                    None if active_rows == rows else torch.arange(rows) < active_rows
                )
                original_ids = topk_ids.clone()
                original_mask = None if active_mask is None else active_mask.clone()
                actual = _fullmesh_to_ccu_indices(
                    topk_ids, active_mask, local_expert_num=64, ep_world_size=8
                )
                expected = self._reference(topk_ids, active_mask, 64, 8)
                self.assertEqual(actual.ndim, 1)
                self.assertEqual(actual.dtype, torch.int32)
                self.assertTrue(torch.equal(actual, expected))
                self.assertTrue(torch.equal(topk_ids, original_ids))
                if active_mask is not None:
                    self.assertTrue(torch.equal(active_mask, original_mask))
                    self.assertTrue(
                        torch.equal(
                            actual[active_rows * 10 :],
                            torch.zeros_like(actual[active_rows * 10 :]),
                        )
                    )


if __name__ == "__main__":
    unittest.main()

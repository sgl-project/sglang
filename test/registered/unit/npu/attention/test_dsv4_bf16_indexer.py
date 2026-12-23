"""CPU checks for Ascend's BF16 C4 indexer, including paged and padded rows."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.attention import dsv4_bf16_indexer as indexer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestBF16C4Indexer(CustomTestCase):
    def setUp(self):
        # Q selects the two coordinates independently. With head weights
        # [1, -1], the page scores after ReLU are [3, 0], [5, -5], [-3, 6].
        self.cache = torch.tensor(
            [[[3, -2], [4, 4]], [[5, 0], [-8, 5]], [[0, 3], [7, 1]]],
            dtype=torch.bfloat16,
        ).unsqueeze(2)

    def _select(self, cu_q, lengths, table, *, topk=3, pad=0):
        rows = cu_q[-1] + pad
        q = torch.eye(2, dtype=torch.bfloat16).repeat(rows, 1, 1)
        weights = torch.tensor([[1, -1]], dtype=q.dtype).repeat(rows, 1)
        result = indexer.bf16_c4_topk(
            q,
            self.cache,
            weights,
            torch.tensor(cu_q, dtype=torch.int32),
            torch.tensor(lengths, dtype=torch.int32),
            torch.tensor(table, dtype=torch.int32),
            topk,
        )
        self.assertEqual(result.dtype, torch.int32)
        self.assertEqual(tuple(result.shape), (rows, topk))
        return result.tolist()

    def test_chunked_prefill_with_prefix_empty_request_and_padding(self):
        # Query rows start at absolute offsets 6 and 8 in the two live requests.
        actual = self._select(
            [0, 3, 3, 8], [9, 0, 13], [[2, 0], [-1, -1], [1, 2]], pad=2
        )
        self.assertEqual(
            actual,
            [[0, -1, -1]]
            + [[1, 0, -1]] * 2
            + [[0, 1, -1]] * 3
            + [[0, 2, 1]] * 2
            + [[-1, -1, -1]] * 2,
        )

    def test_decode_masks_missing_pages_and_incomplete_groups(self):
        actual = self._select(
            [0, 1, 2, 3, 4],
            [3, 4, 8, 16],
            [[0, -1], [1, -1], [2, -1], [0, -1]],
        )
        self.assertEqual(actual, [[-1, -1, -1], [0, -1, -1], [1, 0, -1], [0, 1, -1]])

    def test_merge_across_page_and_query_tiles(self):
        with (
            patch.object(indexer, "_KEY_TILE", 3),
            patch.object(indexer, "_QUERY_TILE", 2),
        ):
            actual = self._select([0, 5], [24], [[0, 1, 2]], topk=2)
        self.assertEqual(actual, [[2, 0]] * 4 + [[5, 2]])

    def test_short_capacity_and_empty_inputs(self):
        self.assertEqual(self._select([0, 1], [8], [[0]]), [[0, 1, -1]])
        self.assertEqual(self._select([0, 1], [3], [[]]), [[-1, -1, -1]])
        self.assertEqual(self._select([0, 0], [0], [[0]]), [])

    def test_rejects_quantized_storage(self):
        self.cache = self.cache.to(torch.int8)
        with self.assertRaisesRegex(ValueError, "BF16"):
            self._select([0, 1], [4], [[0]])


if __name__ == "__main__":
    unittest.main()

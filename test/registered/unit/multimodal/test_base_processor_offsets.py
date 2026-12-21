"""Unit tests for ``BaseMultimodalProcessor.get_mm_items_offset``."""

import unittest

import torch

from sglang.srt.multimodal.processors.base_processor import BaseMultimodalProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestGetMMItemsOffset(CustomTestCase):
    def test_standard_interior_and_trailing_spans(self):
        input_ids = torch.tensor([1, 2, 3, 3, 3, 4, 3, 3])
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(input_ids, 3),
            [(2, 4), (6, 7)],
        )

    def test_leading_and_trailing_mm_tokens_do_not_wrap(self):
        """Leading and trailing placeholder runs must not merge or invert via
        circular shift wraparound."""
        input_ids = torch.tensor([3, 3, 1, 1, 3, 3])
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(input_ids, 3),
            [(0, 1), (4, 5)],
        )

    def test_all_mm_tokens(self):
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(torch.tensor([3, 3, 3]), 3),
            [(0, 2)],
        )
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(torch.tensor([3]), 3),
            [(0, 0)],
        )

    def test_empty_and_no_match(self):
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(
                torch.tensor([], dtype=torch.long), 3
            ),
            [],
        )
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(torch.tensor([1, 2, 4]), 3),
            [],
        )

    def test_single_token_runs_at_boundaries(self):
        input_ids = torch.tensor([3, 1, 3, 2, 3])
        self.assertEqual(
            BaseMultimodalProcessor.get_mm_items_offset(input_ids, 3),
            [(0, 0), (2, 2), (4, 4)],
        )


if __name__ == "__main__":
    unittest.main()

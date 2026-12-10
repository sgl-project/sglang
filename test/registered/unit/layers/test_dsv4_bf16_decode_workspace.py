import unittest

import torch

from sglang.srt.layers.attention.dsv4.bf16_decode import (
    BF16DecodeWorkspace,
    bf16_decode_workspace_bytes,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBF16DecodeWorkspace(CustomTestCase):
    def test_reserved_buffers_keep_their_address(self):
        """CUDA graphs bind the reserved addresses, so a request over the
        reservation must get scratch instead of replacing them."""
        workspace = BF16DecodeWorkspace(torch.device("cpu"))
        workspace.reserve(max_num_queries=4, max_index_width=8)
        kv, indices, lengths = workspace.get(num_queries=4, index_width=8)
        pinned = (kv.data_ptr(), indices.data_ptr(), lengths.data_ptr())

        big_kv, big_indices, big_lengths = workspace.get(num_queries=6, index_width=8)
        self.assertEqual(big_kv.shape[0], 48)
        self.assertEqual(big_indices.shape, (6, 8))
        self.assertEqual(big_lengths.shape, (6,))
        self.assertNotEqual(big_kv.data_ptr(), pinned[0])

        kv, indices, lengths = workspace.get(num_queries=2, index_width=8)
        self.assertEqual(
            (kv.data_ptr(), indices.data_ptr(), lengths.data_ptr()), pinned
        )

    def test_pool_budget_formula_matches_the_reservation(self):
        """The KV pool configurator sets bf16_decode_workspace_bytes aside for the
        workspace, so it must stay equal to what reserve() really holds."""
        workspace = BF16DecodeWorkspace(torch.device("cpu"))
        held = workspace.reserve(max_num_queries=3, max_index_width=64)
        self.assertEqual(
            held, bf16_decode_workspace_bytes(max_num_queries=3, max_index_width=64)
        )

    def test_unreserved_buffers_grow_and_are_reused(self):
        workspace = BF16DecodeWorkspace(torch.device("cpu"))
        # More rows first, then more queries: both extents are kept.
        workspace.get(num_queries=2, index_width=16)
        kv, _, lengths = workspace.get(num_queries=5, index_width=4)
        grown = (kv.data_ptr(), lengths.data_ptr())
        for num_queries, index_width in ((2, 16), (5, 4)):
            kv, indices, lengths = workspace.get(
                num_queries=num_queries, index_width=index_width
            )
            self.assertEqual((kv.data_ptr(), lengths.data_ptr()), grown)
            self.assertEqual(indices.shape, (num_queries, index_width))


if __name__ == "__main__":
    unittest.main()

"""Check the host FP4 key offsets against the block-cyclic DCP query order."""

import unittest

import torch

from sglang.kernels.ops.attention.dsa.dcp_prefill_gather_hip import (
    dcp_cyclic_slice_cpu_tensor,
    dcp_cyclic_split_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDcpCyclicHostSlice(CustomTestCase):
    def check_layout(self, t, live, size, tile):
        owner = (torch.arange(live) // tile) % size
        for rank in range(size):
            actual = dcp_cyclic_slice_cpu_tensor(t, live, size, rank, tile)
            expected = t[:live][owner == rank]
            _, _, count = dcp_cyclic_split_plan(live, size, rank, tile)
            self.assertEqual(actual.numel(), count)
            self.assertTrue(actual.is_contiguous())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_tile_boundaries_and_padding(self):
        for size, tile in [(1, 32), (3, 7), (8, 32)]:
            stride = size * tile
            for n in [0, tile, stride, stride + tile, 3 * stride]:
                for live in [max(0, n - 1), n, n + 1]:
                    with self.subTest(size=size, tile=tile, live=live):
                        # Strided input with extra storage beyond the live rows.
                        t = torch.arange(2 * live + 50, dtype=torch.int32)[1::2]
                        self.check_layout(t, live, size, tile)

    def test_mixed_prefill_offsets(self):
        # Long extensions, short cache hits and nine one-token decode tails.
        lengths = [4097, 1, 8, 63, 1, 64, 12096] + [1] * 9
        prefixes = [4096, 16576, 2048, 2048, 64, 0, 0] + [
            4109, 1050, 1052, 1052, 1050, 1052, 1052, 269, 269
        ]
        ends = torch.tensor(lengths) + torch.tensor(prefixes)
        starts = ends.cumsum(0) - ends
        keys = torch.repeat_interleave(starts, torch.tensor(lengths))
        self.check_layout(keys.to(torch.int32), 16339, 8, 32)


if __name__ == "__main__":
    unittest.main()

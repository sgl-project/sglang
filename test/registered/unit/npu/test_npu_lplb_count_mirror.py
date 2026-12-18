"""Parity of the torch-composed NPU count mirror against the shared oracle.

The mirror duplicates the CUDA kernel's contract (shared oracle in
``sglang.test.kernels.lplb``) in pure torch, so this runs on CPU. The
-1 sentinel, the device-resident padding bound, and empty input must all
funnel the same way into the tail slot. Out-of-range ids are out of
contract for the torch paths (both raise) and only the CUDA kernel
defends them; that case lives in the CUDA kernel test.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest

import torch

from sglang.srt.hardware_backend.npu.lplb.npu_solver import (
    count_local_logical_experts as npu_count,
)
from sglang.test.kernels.lplb import count_local_logical_experts_reference
from sglang.test.test_utils import CustomTestCase

NUM_LOGICAL = 6
TOPK = 3


class TestNpuCountMirrorParity(CustomTestCase):
    def _check(self, topk_ids, bound):
        ref = count_local_logical_experts_reference(topk_ids, NUM_LOGICAL, bound)
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32)
        npu_count(counts, topk_ids, bound)
        self.assertTrue(torch.equal(counts[:NUM_LOGICAL], ref))
        return counts

    def test_parity_no_bound_sentinel_only(self):
        topk_ids = torch.tensor(
            [[0, 1, 2], [3, 0, 2], [5, 5, 1], [-1, -1, -1], [2, 2, 2]],
            dtype=torch.int32,
        )
        counts = self._check(topk_ids, None)
        self.assertEqual(int(counts[NUM_LOGICAL]), 3)  # one fully padded row

    def test_parity_zero_dim_bound(self):
        # The runtime bound is a 0-dim int32 scalar; masked rows may hold
        # stale in-range ids that must not enter the counts.
        topk_ids = torch.tensor(
            [[0, 1, 2], [3, 3, 3], [1, 1, 5], [2, 2, 2], [2, 2, 2]],
            dtype=torch.int32,
        )
        bound = torch.tensor(2, dtype=torch.int32)
        counts = self._check(topk_ids, bound)
        self.assertEqual(int(counts[NUM_LOGICAL]), 9)  # 3 dropped rows x 3 ids

    def test_zero_bound_drops_every_row(self):
        topk_ids = torch.randint(0, NUM_LOGICAL, (8, TOPK), dtype=torch.int32)
        counts = self._check(topk_ids, torch.tensor(0, dtype=torch.int32))
        self.assertEqual(int(counts[:NUM_LOGICAL].sum()), 0)
        self.assertEqual(int(counts[NUM_LOGICAL]), 8 * TOPK)

    def test_empty_topk_ids_is_a_noop(self):
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32)
        npu_count(counts, torch.empty((0, TOPK), dtype=torch.int32), None)
        self.assertTrue(
            torch.equal(counts, torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32))
        )


if __name__ == "__main__":
    unittest.main()

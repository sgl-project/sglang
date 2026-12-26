"""Numerical parity of the fused lp_count kernel against the torch reference.

The count contract is shared by three implementations (the fused CUDA
kernel, the torch-composed reference `_count_local_logical_experts`, and
the NPU mirror); this file pins the CUDA one to the reference on the
shapes the runtime actually produces, including the 0-dim int32 padding
bound (forward_batch_info builds it via torch.tensor(...).to(device), not
a (1,) tensor) and the empty topk_ids of a DP-attention idle rank.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import unittest

import torch

from sglang.kernels.ops.lplb.cuda_solver import count_local_logical_experts
from sglang.test.kernels.lplb import count_local_logical_experts_reference as _count_local_logical_experts
from sglang.test.test_utils import CustomTestCase

NUM_LOGICAL = 6
TOPK = 3


class TestLpCountKernel(CustomTestCase):
    def _run_kernel(self, topk_ids, bound):
        counts = torch.zeros(
            NUM_LOGICAL + 1, dtype=torch.int32, device=topk_ids.device
        )
        count_local_logical_experts(counts, topk_ids, bound)
        torch.cuda.synchronize()
        return counts[:NUM_LOGICAL].cpu()

    def test_parity_with_reference_no_bound(self):
        # No bound: only the -1 sentinel separates real from padded rows.
        topk_ids = torch.tensor(
            [[0, 1, 2], [3, 0, 2], [5, 5, 1], [-1, -1, -1], [2, 2, 2]],
            dtype=torch.int32,
            device="cuda",
        )
        ref = _count_local_logical_experts(topk_ids, NUM_LOGICAL)
        self.assertTrue(
            torch.equal(self._run_kernel(topk_ids, None), ref.cpu())
        )

    def test_parity_with_reference_zero_dim_bound(self):
        # The runtime bound is a 0-dim int32 scalar, not a (1,) tensor; a
        # shape matcher on {1} would reject every production call.
        topk_ids = torch.tensor(
            [[0, 1, 2], [3, 3, 3], [1, 1, 5], [2, 2, 2], [2, 2, 2]],
            dtype=torch.int32,
            device="cuda",
        )
        bound = torch.tensor(2, dtype=torch.int32, device="cuda")
        ref = _count_local_logical_experts(topk_ids, NUM_LOGICAL, bound)
        self.assertTrue(
            torch.equal(self._run_kernel(topk_ids, bound), ref.cpu())
        )

    def test_stale_padded_ids_do_not_fabricate_hot_expert(self):
        # Rows past the bound may hold stale in-range ids; they must not
        # enter the counts even without any sentinel.
        topk_ids = torch.cat(
            [
                torch.tensor([[0, 1], [1, 2]], dtype=torch.int32, device="cuda"),
                torch.full((3, 2), 3, dtype=torch.int32, device="cuda"),
            ],
            dim=0,
        )
        bound = torch.tensor(2, dtype=torch.int32, device="cuda")
        got = self._run_kernel(topk_ids, bound)
        self.assertEqual(int(got[3]), 0)
        self.assertEqual(int(got[0]), 1)
        self.assertEqual(int(got[1]), 2)
        self.assertEqual(int(got[2]), 1)

    def test_empty_topk_ids_is_a_noop(self):
        # DP-attention idle rank: empty input must leave the counts zeroed
        # (the rank still participates in the all-reduce with zeros).
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32, device="cuda")
        count_local_logical_experts(
            counts,
            torch.empty((0, TOPK), dtype=torch.int32, device="cuda"),
            None,
        )
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(counts.cpu(), torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32))
        )

    def test_out_of_range_ids_go_to_tail(self):
        # Router contract is [0, num_logical), but a defensive kernel must not
        # OOB-write if that ever breaks: ids >= num_logical land in the tail.
        topk_ids = torch.tensor(
            [[0, NUM_LOGICAL], [NUM_LOGICAL + 3, 1]], dtype=torch.int32, device="cuda"
        )
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32, device="cuda")
        count_local_logical_experts(counts, topk_ids, None)
        torch.cuda.synchronize()
        self.assertEqual(int(counts[0]), 1)
        self.assertEqual(int(counts[1]), 1)
        self.assertEqual(int(counts[NUM_LOGICAL]), 2)
        self.assertTrue(
            torch.equal(
                counts[2:NUM_LOGICAL].cpu(),
                torch.zeros(NUM_LOGICAL - 2, dtype=torch.int32),
            )
        )

    def test_zero_bound_drops_every_row(self):
        # bound == 0 (all rows padded) must leave every count zero and the
        # whole batch in the tail; the rank still reaches the all-reduce.
        topk_ids = torch.randint(0, NUM_LOGICAL, (8, TOPK), dtype=torch.int32, device="cuda")
        bound = torch.tensor(0, dtype=torch.int32, device="cuda")
        got = self._run_kernel(topk_ids, bound)
        self.assertTrue(torch.equal(got.cpu(), torch.zeros(NUM_LOGICAL, dtype=torch.int32)))

    def test_non_contiguous_column_slice_input(self):
        # topk.py slices off the shared-expert columns before solving; the
        # sliced tensor is non-contiguous and reshape() materializes a copy
        # at the sliced width -- the row decode (idx // topk_width) must use
        # that width, not the parent's.
        parent = torch.randint(0, NUM_LOGICAL, (6, TOPK + 1), dtype=torch.int32, device="cuda")
        routed = parent[:, :TOPK]  # non-contiguous view
        ref = _count_local_logical_experts(routed, NUM_LOGICAL)
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32, device="cuda")
        count_local_logical_experts(counts, routed, None)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(counts[:NUM_LOGICAL].cpu(), ref.cpu()))

    def test_tail_slot_absorbs_all_dropped_ids(self):
        # Every dropped id lands in the tail slot; the [:num_logical]
        # slice stays exact no matter how much was dropped.
        topk_ids = torch.full((4, TOPK), -1, dtype=torch.int32, device="cuda")
        counts = torch.zeros(NUM_LOGICAL + 1, dtype=torch.int32, device="cuda")
        count_local_logical_experts(counts, topk_ids, None)
        torch.cuda.synchronize()
        self.assertEqual(int(counts[NUM_LOGICAL]), 4 * TOPK)
        self.assertTrue(
            torch.equal(
                counts[:NUM_LOGICAL].cpu(),
                torch.zeros(NUM_LOGICAL, dtype=torch.int32),
            )
        )


if __name__ == "__main__":
    unittest.main()

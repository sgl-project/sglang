"""CPU tests for the NPU ReduceScatter-as-AllReduce fallback.

``npu_reduce_scatter_as_all_reduce`` (``distributed/parallel_state.py``) replaces
one ReduceScatter by an AllReduce of a private copy followed by this rank's
slice. The fake group checks the slice each rank receives, that the caller's
input stays intact, and when the fallback leaves the collective alone.
"""

import unittest
from unittest import mock

import torch

import sglang.srt.distributed.parallel_state as parallel_state
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _partials(total_rows, width):
    """One partial summand per rank (4 ranks), and their sum."""
    partials = [
        torch.arange(total_rows * width, dtype=torch.float32).view(total_rows, width)
        + 1000 * rank
        for rank in range(4)
    ]
    return partials, torch.stack(partials).sum(0)


class _Group:
    """``all_reduce`` that sums every rank's partials in place, like HCCL."""

    def __init__(self, rank, partials):
        self.rank_in_group = rank
        self.world_size = len(partials)
        self.partials = partials
        self.device_group = None
        self.inputs = []

    def all_reduce(self, tensor):
        self.inputs.append(tensor)
        tensor.copy_(torch.stack(self.partials).sum(0))
        return tensor


def _fallback(group, output, tensor, sizes=None, *, enabled=True, is_npu=True):
    with (
        mock.patch.object(parallel_state, "_is_npu", is_npu),
        mock.patch.object(
            envs.SGLANG_NPU_REDUCESCATTER_ALLREDUCE_FALLBACK,
            "get",
            return_value=enabled,
        ),
        mock.patch.object(parallel_state, "print_info_once"),
    ):
        return parallel_state.npu_reduce_scatter_as_all_reduce(
            group, output, tensor, sizes
        )


class TestNpuReduceScatterAllReduceFallback(CustomTestCase):
    def test_equal_chunks_match_reduce_scatter(self):
        """Each rank gets its rows of the SUM, and the caller keeps its input.

        The attention output feeds the shared experts after this boundary.
        """
        rows, width = 5, 3
        partials, reference = _partials(4 * rows, width)
        strided = [p.t().contiguous().t() for p in partials]

        for layout, inputs in (("contiguous", partials), ("strided", strided)):
            saved = [p.clone() for p in inputs]
            for rank in range(4):
                with self.subTest(layout=layout, rank=rank):
                    output = torch.full((rows, width), -1.0)
                    group = _Group(rank, inputs)
                    self.assertTrue(_fallback(group, output, inputs[rank]))
                    # One AllReduce of a dense private copy, then this rank's rows.
                    self.assertEqual(
                        [tuple(t.shape) for t in group.inputs], [(4 * rows, width)]
                    )
                    self.assertTrue(
                        torch.equal(output, reference[rank * rows : (rank + 1) * rows])
                    )
                    self.assertTrue(torch.equal(inputs[rank], saved[rank]))
                    self.assertNotEqual(
                        group.inputs[0].untyped_storage().data_ptr(),
                        inputs[rank].untyped_storage().data_ptr(),
                    )

    def test_unequal_sizes_follow_prefix_offsets(self):
        sizes, width = [1, 3, 2, 4], 2
        partials, reference = _partials(sum(sizes), width)
        offset = 0

        for rank, rows in enumerate(sizes):
            output = torch.full((rows, width), -1.0)
            group = _Group(rank, partials)
            self.assertTrue(_fallback(group, output, partials[rank], sizes))
            self.assertTrue(torch.equal(output, reference[offset : offset + rows]))
            offset += rows

    def test_leaves_the_collective_alone_when_it_cannot_apply(self):
        """Off without the variable, off NPU, or for a shape it cannot split."""
        rows, width = 5, 3
        cases = (
            ("variable off", False, True, 0),
            ("not NPU", True, False, 0),
            ("not a multiple of the ranks", True, True, 1),
        )
        for name, enabled, is_npu, extra_rows in cases:
            with self.subTest(case=name):
                partials, _ = _partials(4 * rows + extra_rows, width)
                output = torch.full((rows, width), -1.0)
                group = _Group(1, partials)
                self.assertFalse(
                    _fallback(
                        group, output, partials[1], enabled=enabled, is_npu=is_npu
                    )
                )
                self.assertEqual(group.inputs, [])
                self.assertTrue(torch.equal(output, torch.full((rows, width), -1.0)))

    def test_group_methods_route_to_the_fallback(self):
        """Both ReduceScatter entries of ``GroupCoordinator`` take the fallback."""
        rows, width = 5, 3
        partials, reference = _partials(4 * rows, width)

        for rank in range(4):
            output = torch.full((rows, width), -1.0)
            group = _Group(rank, partials)
            with (
                mock.patch.object(parallel_state, "_is_npu", True),
                mock.patch.object(
                    envs.SGLANG_NPU_REDUCESCATTER_ALLREDUCE_FALLBACK,
                    "get",
                    return_value=True,
                ),
                mock.patch.object(parallel_state, "print_info_once"),
            ):
                returned = parallel_state.GroupCoordinator._reduce_scatter_tensor(
                    group, output, partials[rank]
                )
                self.assertIs(returned, output)
                output.fill_(-1.0)
                parallel_state.GroupCoordinator._reduce_scatterv(
                    group, output, partials[rank], None
                )
            self.assertTrue(
                torch.equal(output, reference[rank * rows : (rank + 1) * rows])
            )


if __name__ == "__main__":
    unittest.main()

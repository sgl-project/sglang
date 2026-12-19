"""Check that the HCCL workaround preserves SUM, layout and input ownership."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.distributed.parallel_state as parallel_state
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu import utils as npu_utils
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
        envs.SGLANG_NPU_REDUCESCATTER_ALLREDUCE_FALLBACK.override(enabled),
        mock.patch.object(parallel_state, "print_info_once"),
    ):
        return parallel_state.npu_reduce_scatter_as_all_reduce(
            group, output, tensor, sizes
        )


class TestNpuReduceScatterAllReduceFallback(CustomTestCase):
    def test_equal_chunks_match_reduce_scatter(self):
        rows, width = 5, 3
        partials, reference = _partials(4 * rows, width)
        layouts = (
            partials,
            [p.t().contiguous().t() for p in partials],
            [p.view(4, rows, width) for p in partials],
        )

        for inputs in layouts:
            for rank in range(4):
                with self.subTest(shape=inputs[rank].shape, rank=rank):
                    tensor = inputs[rank]
                    saved = tensor.clone()
                    output = torch.empty((rows, width))
                    group = _Group(rank, inputs)
                    self.assertTrue(_fallback(group, output, tensor))
                    self.assertEqual(len(group.inputs), 1)
                    self.assertTrue(group.inputs[0].is_contiguous())
                    torch.testing.assert_close(output, reference.split(rows)[rank])
                    torch.testing.assert_close(tensor, saved)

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

    def test_automatic_fallback_requires_arch35_ep_and_large_input(self):
        limit = 128 * 1024 * 1024
        for arch35, ep_size, size, expected in (
            (True, 8, limit, False),
            (True, 8, limit + 2, True),
            (True, 1, limit + 2, False),
            (False, 8, limit + 2, False),
        ):
            with (
                self.subTest(arch35=arch35, ep_size=ep_size, size=size),
                mock.patch.object(npu_utils, "is_npu_arch35", return_value=arch35),
                mock.patch.object(
                    parallel_state,
                    "get_parallel",
                    return_value=SimpleNamespace(moe_ep_size=ep_size),
                ),
            ):
                tensor = torch.empty(size, device="meta", dtype=torch.uint8)
                output = torch.empty_like(tensor[: size // 2])
                group = _Group(0, [tensor, tensor])
                self.assertEqual(_fallback(group, output, tensor, enabled=""), expected)

    def test_group_methods_route_to_the_fallback(self):
        """Both ReduceScatter entries of ``GroupCoordinator`` take the fallback."""
        rows, width = 5, 3
        partials, reference = _partials(4 * rows, width)

        for rank in range(4):
            output = torch.full((rows, width), -1.0)
            group = _Group(rank, partials)
            with (
                mock.patch.object(parallel_state, "_is_npu", True),
                envs.SGLANG_NPU_REDUCESCATTER_ALLREDUCE_FALLBACK.override(True),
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

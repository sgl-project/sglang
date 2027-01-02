import unittest
from itertools import accumulate
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.kernels.ops.attention.fla.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_chunk_tables_from_lens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _NoScalarReads(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._local_scalar_dense.default:
            raise AssertionError("chunk planning read a tensor scalar")
        return func(*args, **(kwargs or {}))


class _NoHostData(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        aten = torch.ops.aten
        if func in (aten.lift_fresh.default, aten._local_scalar_dense.default):
            raise AssertionError(f"Unexpected host data in chunk offsets: {func}")
        if (
            func == aten._to_copy.default
            and kwargs.get("device", args[0].device) != args[0].device
        ):
            raise AssertionError("Chunk offsets crossed devices")
        return func(*args, **kwargs)


class TestFlaChunkIndices(CustomTestCase):
    def test_chunk_offsets_without_host_data(self):
        """Offsets stay on device and include a leading zero even for an empty batch."""
        for dtype in (torch.int32, torch.int64):
            for starts, expected in (
                ([], [0]),
                ([0], [0]),
                ([0, 0, 1, 65, 130], [0, 0, 1, 2, 4]),
            ):
                with self.subTest(dtype=dtype, starts=starts):
                    cu_seqlens = torch.tensor(starts, dtype=dtype)
                    with _NoHostData():
                        offsets = prepare_chunk_offsets(cu_seqlens, chunk_size=64)
                    torch.testing.assert_close(offsets, torch.tensor(expected))

    def test_host_tables_match_both_chunk_grids_without_tensor_reads(self):
        cases = [
            [],
            [0, 0],
            [0, 5],
            [1],
            [15, 15],
            [20, 10],
            [31, 2],
            [0, 63, 64, 0, 65, 129, 0],
            [4097] + [1] * 190,
        ]
        for lens in cases:
            with self.subTest(lens=lens):
                cu = torch.tensor(list(accumulate(lens, initial=0)), dtype=torch.int32)
                # Tensor.tolist bypasses TorchDispatchMode.
                with (
                    _NoScalarReads(),
                    patch.object(
                        torch.Tensor,
                        "tolist",
                        side_effect=AssertionError("tensor readback"),
                    ),
                ):
                    indices, offsets = prepare_chunk_tables_from_lens(
                        lens, chunk_size=64, cu_seqlens=cu, pin_memory=False
                    )
                bt = min(64, max(16, 1 << (sum(lens) - 1).bit_length()))
                for size in {64, bt}:
                    torch.testing.assert_close(indices, prepare_chunk_indices(cu, size))
                torch.testing.assert_close(offsets, prepare_chunk_offsets(cu, 64).int())

    def test_empty_sequences_keep_their_ids(self):
        # Lengths 0, 5, 0, 0, 70, 0.
        cu_seqlens = torch.tensor([0, 0, 5, 5, 5, 75, 75], dtype=torch.int32)
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size=64)
        self.assertEqual(chunk_indices.dtype, cu_seqlens.dtype)
        self.assertEqual(chunk_indices.tolist(), [[1, 0], [4, 0], [4, 1]])

    def test_empty_batch_has_no_chunks(self):
        chunk_indices = prepare_chunk_indices(torch.tensor([0]), chunk_size=64)
        self.assertEqual(chunk_indices.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()

"""CPU tests for the chunked NPU attention-TP AllGather and TP ReduceScatter.

``attn_tp_all_gather_into_tensor`` and ``_reduce_scatter_into_tensor`` split a
collective whose aggregate size exceeds ``SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES``
/ ``SGLANG_NPU_TP_REDUCESCATTER_MAX_BYTES`` into row chunks. The fake groups
here check every chunk's size and that the chunks add up to one collective.

Usage:
    python -m pytest test_npu_attn_tp_allgather_chunked.py -v
"""

import types
import unittest
from unittest import mock

import torch

import sglang.srt.layers.dp_attention as dp_attention
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNpuAttentionTpChunkedAllGather(CustomTestCase):
    def test_chunked_gather_preserves_rank_major_order(self):
        tp_size = 4
        rows = 5
        width = 3
        max_bytes = 96

        peers = [
            torch.arange(rows * width, dtype=torch.int32).view(rows, width)
            + rank * 10000
            for rank in range(tp_size)
        ]

        calls = []
        offset = 0

        def fake_all_gather(output, local):
            nonlocal offset

            n = local.shape[0]
            expected = torch.cat(
                [peer[offset : offset + n] for peer in peers],
                dim=0,
            )

            self.assertEqual(tuple(output.shape), tuple(expected.shape))
            self.assertLessEqual(
                output.numel() * output.element_size(),
                max_bytes,
            )

            output.copy_(expected)
            calls.append(n)
            offset += n

        group = types.SimpleNamespace(
            world_size=tp_size,
            all_gather_into_tensor=fake_all_gather,
        )
        parallel = types.SimpleNamespace(
            attn_tp_group=group,
            attn_tp_size=tp_size,
        )

        output = torch.empty(
            (tp_size * rows, width),
            dtype=torch.int32,
        )

        with (
            mock.patch.object(dp_attention, "get_parallel", return_value=parallel),
            mock.patch.object(dp_attention, "is_npu", return_value=True),
            mock.patch.object(
                dp_attention,
                "push_all_gather_into_tensor",
                return_value=False,
            ),
            mock.patch.object(
                envs.SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES,
                "get",
                return_value=max_bytes,
            ),
        ):
            dp_attention.attn_tp_all_gather_into_tensor(output, peers[2])

        self.assertEqual(calls, [2, 2, 1])
        self.assertEqual(offset, rows)
        self.assertTrue(torch.equal(output, torch.cat(peers, dim=0)))

    def test_gather_within_budget_is_one_collective(self):
        """An unbounded or small-enough gather keeps the single collective."""
        tp_size, rows, width = 2, 3, 4
        peer = torch.arange(rows * width, dtype=torch.int32).view(rows, width)
        output = torch.empty((tp_size * rows, width), dtype=torch.int32)
        calls = []

        def fake_all_gather(out, local):
            calls.append(local.shape[0])
            out.copy_(torch.cat([local, local + 100], dim=0))

        group = types.SimpleNamespace(all_gather_into_tensor=fake_all_gather)
        parallel = types.SimpleNamespace(attn_tp_group=group, attn_tp_size=tp_size)

        for max_bytes in (0, 1 << 30):
            calls.clear()
            with (
                mock.patch.object(dp_attention, "get_parallel", return_value=parallel),
                mock.patch.object(dp_attention, "is_npu", return_value=True),
                mock.patch.object(
                    dp_attention, "push_all_gather_into_tensor", return_value=False
                ),
                mock.patch.object(
                    envs.SGLANG_NPU_ATTN_TP_ALLGATHER_MAX_BYTES,
                    "get",
                    return_value=max_bytes,
                ),
            ):
                dp_attention.attn_tp_all_gather_into_tensor(output, peer)
            self.assertEqual(calls, [rows])
            self.assertTrue(torch.equal(output, torch.cat([peer, peer + 100], dim=0)))


class TestNpuTpChunkedReduceScatter(CustomTestCase):
    def _reduce(self, output, full, rank, tp_size, max_bytes, is_npu=True):
        """Run one rank's reduce-scatter against every rank's input ``full``."""
        rows = output.shape[0]
        calls = []
        offset = 0

        def fake_reduce_scatter(out, local):
            nonlocal offset

            n_rows = out.shape[0]
            self.assertEqual(local.shape[0], n_rows * tp_size)
            if max_bytes > 0:
                self.assertLessEqual(local.numel() * local.element_size(), max_bytes)

            # This rank stages its own rows for every destination rank, in
            # destination order, exactly as one collective would slice them.
            staged = [
                full[rank][q * rows + offset : q * rows + offset + n_rows]
                for q in range(tp_size)
            ]
            self.assertTrue(torch.equal(local, torch.cat(staged, dim=0)))
            # A rank receives its own rows from every rank, summed.
            parts = [
                full[q][rank * rows + offset : rank * rows + offset + n_rows]
                for q in range(tp_size)
            ]
            out.copy_(torch.stack(parts).sum(0))
            calls.append(n_rows)
            offset += n_rows

        group = types.SimpleNamespace(reduce_scatter_tensor=fake_reduce_scatter)
        with (
            mock.patch.object(dp_attention, "is_npu", return_value=is_npu),
            mock.patch.object(
                envs.SGLANG_NPU_TP_REDUCESCATTER_MAX_BYTES,
                "get",
                return_value=max_bytes,
            ),
        ):
            dp_attention._reduce_scatter_into_tensor(group, output, full[rank], tp_size)
        self.assertEqual(offset, rows)
        return calls

    def test_chunked_reduce_scatter_matches_one_collective(self):
        tp_size, rows, width = 4, 5, 3
        max_bytes = 96  # a 12-byte row over 4 ranks leaves 2 rows per chunk
        full = [
            torch.arange(tp_size * rows * width, dtype=torch.float32).view(
                tp_size * rows, width
            )
            + 1000 * rank
            for rank in range(tp_size)
        ]
        reference = torch.stack(full).sum(0)

        for rank in range(tp_size):
            output = torch.empty((rows, width), dtype=torch.float32)
            calls = self._reduce(output, full, rank, tp_size, max_bytes)
            self.assertEqual(calls, [2, 2, 1])
            self.assertTrue(
                torch.equal(output, reference[rank * rows : (rank + 1) * rows])
            )

    def test_strided_output_slice_is_filled(self):
        """A non-contiguous output view still receives exactly its rows."""
        tp_size, rows, width = 4, 3, 2
        full = [
            torch.arange(tp_size * rows * width, dtype=torch.float32).view(
                tp_size * rows, width
            )
            + 1000 * rank
            for rank in range(tp_size)
        ]
        reference = torch.stack(full).sum(0)

        for rank in range(tp_size):
            padded = torch.full((rows, 2 * width), -1.0, dtype=torch.float32)
            output = padded[:, ::2]
            self.assertFalse(output.is_contiguous())
            # One row per chunk: an 8-byte row over 4 ranks is 32 aggregate bytes.
            self._reduce(output, full, rank, tp_size, 32)
            self.assertTrue(
                torch.equal(output, reference[rank * rows : (rank + 1) * rows])
            )

    def test_unbounded_or_non_npu_is_one_collective(self):
        tp_size, rows, width = 2, 4, 3
        full = [
            torch.ones((tp_size * rows, width), dtype=torch.float32) * (rank + 1)
            for rank in range(tp_size)
        ]
        reference = torch.stack(full).sum(0)

        for max_bytes, is_npu in ((0, True), (1 << 30, True), (96, False)):
            # 96 bytes would chunk (4 rows x 12 bytes x 2 ranks), off-NPU keeps 1.
            output = torch.empty((rows, width), dtype=torch.float32)
            calls = self._reduce(output, full, 1, tp_size, max_bytes, is_npu=is_npu)
            self.assertEqual(calls, [rows], f"max_bytes={max_bytes} is_npu={is_npu}")
            self.assertTrue(torch.equal(output, reference[rows : 2 * rows]))


if __name__ == "__main__":
    unittest.main()

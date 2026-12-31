"""CPU unit tests for the DCP packed read layout.

``remap_topk_to_packed`` (the tensor form the indexer remap runs) must be
element-identical to ``packed_row_of`` (the per-position reference) for every
prefix length / dcp size / chunk count combination probed, including the -1 pad
sentinels and the extend tail.

Usage:
    python -m pytest test_dcp_packed_read.py -v
    python test_dcp_packed_read.py
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.dcp import layout
from sglang.srt.layers.dcp.layout import (
    DcpPackedReadPlan,
    plan_dcp_packed_read,
    remap_topk_to_packed,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def packed_row_of(pos: int, plan: DcpPackedReadPlan) -> int:
    """Independent scalar oracle for the packed row remapping."""
    if pos < 0:
        return pos
    if pos < plan.prefix_len:
        c = plan.dcp_size
        b = plan.interleave_size
        block, offset = divmod(pos, b)
        i = block // c * b + offset
        r = block % c
        if plan.chunks == 1:
            return r * plan.send_rows + i
        q, rem = divmod(plan.send_rows, plan.chunks)
        n = plan.chunks
        if i < (n - 1) * q:
            k = i // q
            j = i - k * q
            sk = q
        else:
            k = n - 1
            j = i - (n - 1) * q
            sk = q + rem
        return c * (k * q) + r * sk + j
    return plan.gathered_rows + (pos - plan.prefix_len)


class TestPackedRowOf(unittest.TestCase):
    def test_remap_reads_page_interleaved_collective_output(self):
        for prefix_len, dcp_size, interleave in (
            (65, 2, 1),
            (300, 4, 4),
            (2048, 16, 128),
            (2049, 16, 128),
            (2175, 16, 128),
            (6007, 16, 128),
        ):
            extend_len = 11
            plan = plan_dcp_packed_read(prefix_len, extend_len, dcp_size, interleave)
            # Build each rank's actual send rows by streaming each page run
            # to its owner. Distinct position tags catch wrong reads or padding.
            sends = [[] for _ in range(dcp_size)]
            for page, start in enumerate(range(0, prefix_len, interleave)):
                sends[page % dcp_size].extend(
                    range(start, min(start + interleave, prefix_len))
                )
            self.assertEqual(plan.local_lens, tuple(map(len, sends)))
            self.assertEqual(plan.send_rows, max(map(len, sends)))
            for send in sends:
                send.extend([-99] * (plan.send_rows - len(send)))
            for chunks in {1, plan.chunks}:
                with self.subTest(
                    prefix_len=prefix_len, chunks=chunks, interleave=interleave
                ):
                    plan = plan._replace(chunks=chunks)
                    chunk_size, remainder = divmod(plan.send_rows, chunks)
                    packed = []
                    for chunk in range(chunks):
                        start = chunk * chunk_size
                        end = start + chunk_size
                        if chunk == chunks - 1:
                            end += remainder
                        for send in sends:
                            packed.extend(send[start:end])
                    expected = torch.arange(prefix_len + extend_len, dtype=torch.int32)
                    packed.extend(range(prefix_len, prefix_len + extend_len))
                    packed = torch.tensor(packed, dtype=expected.dtype)
                    rows = remap_topk_to_packed(expected.unsqueeze(0), plan).flatten()
                    self.assertTrue(torch.equal(packed[rows.long()], expected))
                    self.assertEqual(
                        rows.tolist(),
                        [packed_row_of(p, plan) for p in expected.tolist()],
                    )


class TestRemapTopkToPacked(unittest.TestCase):
    def test_tensor_matches_scalar(self):
        gen = torch.Generator().manual_seed(0)
        for prefix_len, extend_len, dcp_size in [(64, 16, 2), (67, 5, 8), (300, 40, 4)]:
            plan = plan_dcp_packed_read(prefix_len, extend_len, dcp_size)
            for chunks in {1, plan.chunks}:
                mine = plan._replace(chunks=chunks)
                tokens, k = 7, 5
                # Random positions in [-1, prefix+extend): -1 pads stay -1.
                pos = torch.randint(
                    -1, prefix_len + extend_len, (tokens, k), generator=gen
                )
                remapped = remap_topk_to_packed(pos, mine)
                ref = torch.tensor(
                    [[packed_row_of(int(p), mine) for p in row] for row in pos.tolist()]
                )
                self.assertTrue(torch.equal(remapped, ref))

    def test_negative_sentinels_pass_through(self):
        plan = plan_dcp_packed_read(64, 16, 4)
        pos = torch.tensor([[-1, -1, 0, 65, 79]])
        out = remap_topk_to_packed(pos, plan)
        self.assertEqual(out[0, :2].tolist(), [-1, -1])
        self.assertEqual(int(out[0, 2]), packed_row_of(0, plan))
        self.assertEqual(int(out[0, 3]), packed_row_of(65, plan))
        self.assertEqual(int(out[0, 4]), packed_row_of(79, plan))


class TestChunkCountSeam(unittest.TestCase):
    def test_chunk_constant_reaches_the_plan(self):
        # layout.py holds the chunk count in a module constant so tests can
        # probe other layouts; if the plan stopped reading it, every layout
        # probe above would silently exercise the shipped constant only. The
        # per-position layout itself is pinned by TestPackedRowOf.
        with patch.object(layout, "_DCP_GATHER_CHUNKS", 1):
            plan = plan_dcp_packed_read(64, 16, 4)
        self.assertEqual(plan.chunks, 1)


class TestPlanSizes(unittest.TestCase):
    def test_sizes(self):
        plan = plan_dcp_packed_read(100, 10, 4)
        self.assertEqual(plan.send_rows, 25)
        self.assertEqual(plan.gathered_rows, 100)
        self.assertEqual(plan.rows, 110)
        plan = plan_dcp_packed_read(101, 10, 4)
        self.assertEqual(plan.send_rows, 26)
        self.assertEqual(plan.gathered_rows, 104)
        self.assertEqual(plan.rows, 114)

    def test_chunks_clamped_to_send_rows(self):
        plan = plan_dcp_packed_read(2, 1, 4)  # send_rows=1 < any chunk count
        self.assertEqual(plan.chunks, 1)


if __name__ == "__main__":
    unittest.main()

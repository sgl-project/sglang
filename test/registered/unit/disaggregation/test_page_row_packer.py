# SPDX-License-Identifier: Apache-2.0
"""Byte checks for page rows packed on a TP1 prefill for four TP4 decode ranks."""

import ctypes
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.head_slice_layout import (
    HeadSliceSegment,
    page_row_head_segments,
    paged_segment_addresses,
)
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.page_row_packer import PageRowPacker
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

LAYERS, PAGES, HEADS, INDEX_ROW = 3, 40, 4, 9216


def copy_ranges(src, dst, lengths) -> int:
    for s, d, n in zip(src, dst, lengths):
        ctypes.memmove(int(d), int(s), int(n))
    return 0


class _Scratch:
    """One host buffer behind the GatherScratchPool calls the packer makes."""

    device = "cpu"

    def __init__(self):
        self.buffer = torch.empty(0, dtype=torch.uint8)

    def get(self, nbytes):
        if self.buffer.numel() < nbytes:
            self.buffer = torch.empty(nbytes, dtype=torch.uint8)
        return self

    def get_ptr(self):
        return self.buffer.data_ptr()

    def get_gather_stream(self):
        return Mock()

    def send(self, session_id, scratch, writes, write):
        return write(session_id, writes)


class TestPageRowPacker(unittest.TestCase):
    def setUp(self):
        for name in ("stream", "device"):
            self.enterContext(patch.object(torch.cuda, name, nullcontext))
        _, self.src_row, self.dst_row = self.segments(0)
        rng = np.random.default_rng(7)
        self.slab = torch.from_numpy(
            rng.integers(0, 256, (LAYERS, PAGES, self.src_row), dtype=np.uint8)
        )
        self.index_slab = torch.from_numpy(
            rng.integers(0, 256, (LAYERS, PAGES, INDEX_ROW), dtype=np.uint8)
        )
        self.src_pages = rng.permutation(PAGES)[:23].astype(np.int32)
        # Two runs once sorted, 3-14 and 20-30, in an order no sender would merge.
        self.dst_pages = rng.permutation(
            np.concatenate((np.arange(3, 15), np.arange(20, 31)))
        ).astype(np.int32)

    @staticmethod
    def segments(rank, src_tp=1, dst_tp=HEADS):
        return page_row_head_segments(
            total_kv_heads=HEADS,
            head_dim=128,
            page_size=128,
            src_attn_tp_size=src_tp,
            dst_attn_tp_size=dst_tp,
            src_tp_rank=0,
            dst_tp_rank=rank,
        )

    def jobs(self, rank, dst):
        return [
            dict(
                src_base_ptr=self.slab[i].data_ptr(),
                dst_base_ptr=dst[i].data_ptr(),
                src_page_bytes=self.src_row,
                dst_page_bytes=self.dst_row,
                segments=self.segments(rank)[0],
            )
            for i in range(LAYERS)
        ]

    def index_jobs(self, dst):
        return [
            dict(
                src_base_ptr=self.index_slab[i].data_ptr(),
                dst_base_ptr=dst[i].data_ptr(),
                src_page_bytes=INDEX_ROW,
                dst_page_bytes=INDEX_ROW,
                segments=[HeadSliceSegment(0, 0, INDEX_ROW)],
            )
            for i in range(LAYERS)
        ]

    def packer(self, **kwargs):
        return PageRowPacker(
            scratch=_Scratch(), slabs=(self.slab, self.index_slab), **kwargs
        )

    def pool(self, row=None):
        return torch.zeros((LAYERS, PAGES, row or self.dst_row), dtype=torch.uint8)

    def direct(self, rank):
        """What the four-cut path leaves in the decode pool."""
        dst = self.pool()
        for job in self.jobs(rank, dst):
            copy_ranges(
                *paged_segment_addresses(
                    src_page_indices=self.src_pages,
                    dst_page_indices=self.dst_pages,
                    **job,
                )
            )
        return dst

    def send(self, packer, groups, write):
        return packer.send(
            "peer",
            groups=groups,
            src_page_indices=self.src_pages,
            dst_page_indices=self.dst_pages,
            write=lambda session_id, writes: write(*writes),
        )

    def test_every_rank_matches_the_four_cut_path(self):
        per_page = LAYERS * self.dst_row
        for pages, writes in ((PAGES, [6]), (5, [3, 3, 6, 3, 3])):
            packer = self.packer(batch_bytes=pages * per_page)
            for rank in range(HEADS):
                with self.subTest(pages=pages, rank=rank):
                    dst, counts = self.pool(), []

                    def write(src, to, lengths):
                        counts.append(len(lengths))
                        self.assertEqual(
                            [a.dtype for a in (src, to, lengths)], [np.uint64] * 3
                        )
                        return copy_ranges(src, to, lengths)

                    jobs = self.jobs(rank, dst)
                    self.assertTrue(packer.accepts([jobs]))
                    self.assertEqual(self.send(packer, [jobs], write), 0)
                    self.assertTrue(torch.equal(dst, self.direct(rank)))
                    self.assertEqual(counts, writes)

    def test_index_rows_travel_beside_the_kv(self):
        per_page = LAYERS * (self.dst_row + INDEX_ROW)
        for pages in (PAGES, 5):
            with self.subTest(pages=pages):
                packer = self.packer(batch_bytes=pages * per_page)
                dst, dst_index = self.pool(), self.pool(INDEX_ROW)
                groups = [self.jobs(3, dst), self.index_jobs(dst_index)]
                self.assertTrue(packer.accepts(groups))
                self.assertEqual(self.send(packer, groups, copy_ranges), 0)
                self.assertTrue(torch.equal(dst, self.direct(3)))
                want = self.pool(INDEX_ROW)
                want[:, self.dst_pages.tolist()] = self.index_slab[
                    :, self.src_pages.tolist()
                ]
                self.assertTrue(torch.equal(dst_index, want))
        small = self.packer(batch_bytes=per_page - 8)
        self.assertFalse(small.accepts(groups))
        self.assertTrue(small.accepts(groups[:1]))

    def test_accepts_only_whole_rows_of_every_layer(self):
        packer = self.packer()
        jobs = self.jobs(0, self.pool())
        self.assertFalse(packer.accepts([jobs[:-1]]))
        self.assertFalse(packer.accepts([jobs[::-1]]))
        partial = [dict(j, segments=j["segments"][:-1]) for j in jobs]
        self.assertFalse(packer.accepts([partial]))
        small = self.packer(batch_bytes=LAYERS * self.dst_row - 8)
        self.assertFalse(small.accepts([jobs]))

    def test_a_failed_write_ends_the_send(self):
        packer = self.packer(batch_bytes=5 * LAYERS * self.dst_row)
        write = Mock(side_effect=[0, -1])
        self.assertEqual(self.send(packer, [self.jobs(1, self.pool())], write), -1)
        self.assertEqual(write.call_count, 2)

    def manager(self):
        manager = object.__new__(MooncakeKVManager)
        manager._tp_up_scratch = _Scratch()
        manager.set_page_row_slabs(self.slab, self.index_slab)
        manager.engine = SimpleNamespace(
            batch_transfer_sync_arrays=Mock(
                side_effect=lambda _, src, dst, n, intent: copy_ranges(src, dst, n)
            ),
        )
        return manager

    def test_manager_packs_unless_switched_off(self):
        dst = self.pool()
        jobs = self.jobs(2, dst)
        args = ("peer", [jobs], self.src_pages, self.dst_pages)
        with envs.SGLANG_MOONCAKE_PACK_PAGE_ROWS.override(False):
            self.assertIsNone(self.manager()._send_packed_page_rows(*args))
        manager = self.manager()
        self.assertIsNone(manager._send_packed_page_rows("peer", [jobs[:1]], *args[2:]))
        manager.engine.batch_transfer_sync_arrays.assert_not_called()
        self.assertEqual(manager._send_packed_page_rows(*args), 0)
        manager.engine.batch_transfer_sync_arrays.assert_called_once()
        self.assertTrue(torch.equal(dst, self.direct(2)))

    def test_index_follows_the_kv_only_at_the_same_pages(self):
        manager = self.manager()
        manager.kv_args = SimpleNamespace(
            state_types=[StateType.DRAFT_RING, StateType.MINIMAX_INDEX_K],
        )
        peer = SimpleNamespace(
            dst_state_data_ptrs=[[], [10, 20, 30]],
            dst_state_item_lens=[[], [INDEX_ROW] * 3],
        )
        pages = self.dst_pages

        def rows(states):
            req = SimpleNamespace(dst_kv_indices=pages, dst_state_indices=states)
            return manager._peer_index_rows(req, peer)

        self.assertEqual(rows([None, pages.copy()]), ([10, 20, 30], [INDEX_ROW] * 3))
        self.assertIsNone(rows([None, pages[::-1]]))
        self.assertIsNone(rows([None, pages[1:]]))
        self.assertIsNone(rows([None, None]))
        self.assertIsNone(rows([]))
        # Nothing packs them here, so they follow the last chunk.
        manager.page_row_packer = None
        self.assertIsNone(rows([None, pages]))


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""Byte checks for page rows packed on a TP1 prefill for four TP4 decode ranks."""

import ctypes
import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.common.head_slice_layout import (
    page_row_head_segments,
    paged_segment_addresses,
)
from sglang.srt.disaggregation.mooncake import registered_buffers
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.mooncake.page_row_packer import PageRowPacker
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

LAYERS, PAGES, HEADS = 3, 40, 4


def copy_ranges(src, dst, lengths) -> int:
    for s, d, n in zip(src, dst, lengths):
        ctypes.memmove(int(d), int(s), int(n))
    return 0


class TestPageRowPacker(unittest.TestCase):
    def setUp(self):
        for name, factory in (
            ("Stream", Mock),
            ("stream", nullcontext),
            ("device", nullcontext),
        ):
            patched = patch.object(torch.cuda, name, factory)
            patched.start()
            self.addCleanup(patched.stop)
        self.retired = []
        retired = patch.object(registered_buffers, "_QUARANTINED", self.retired)
        retired.start()
        self.addCleanup(retired.stop)
        self.register, self.deregister = Mock(), Mock(return_value=0)
        _, self.src_row, self.dst_row = self.segments(0)
        rng = np.random.default_rng(7)
        self.slab = torch.from_numpy(
            rng.integers(0, 256, (LAYERS, PAGES, self.src_row), dtype=np.uint8)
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

    def packer(self, **kwargs):
        packer = PageRowPacker(
            slab=self.slab,
            count=kwargs.pop("count", 2),
            register=self.register,
            deregister=self.deregister,
            **kwargs,
        )
        self.addCleanup(packer.close)
        return packer

    def pool(self):
        return torch.zeros((LAYERS, PAGES, self.dst_row), dtype=torch.uint8)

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

    def send(self, packer, jobs, write):
        return packer.send(
            jobs=jobs,
            src_page_indices=self.src_pages,
            dst_page_indices=self.dst_pages,
            write=write,
        )

    def test_every_rank_matches_the_four_cut_path(self):
        per_page = LAYERS * self.dst_row
        for pages, writes in ((PAGES, [6]), (5, [3, 3, 6, 3, 3])):
            packer = self.packer(buffer_bytes=pages * per_page)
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
                    self.assertTrue(packer.accepts(jobs))
                    self.assertEqual(self.send(packer, jobs, write), 0)
                    self.assertTrue(torch.equal(dst, self.direct(rank)))
                    self.assertEqual(counts, writes)

    def test_accepts_only_whole_rows_of_every_layer(self):
        packer = self.packer()
        jobs = self.jobs(0, self.pool())
        self.assertFalse(packer.accepts(jobs[:-1]))
        self.assertFalse(packer.accepts(jobs[::-1]))
        partial = [dict(j, segments=j["segments"][:-1]) for j in jobs]
        self.assertFalse(packer.accepts(partial))
        small = self.packer(buffer_bytes=LAYERS * self.dst_row - 8)
        self.assertFalse(small.accepts(jobs))

    def test_failed_write_retires_its_buffer(self):
        packer = self.packer(count=2)
        jobs = self.jobs(1, self.pool())
        write = Mock(return_value=-1)
        self.assertEqual(self.send(packer, jobs, write), -1)
        self.assertEqual(self.send(packer, jobs, Mock(return_value=0)), 0)
        self.assertEqual(self.send(packer, jobs, write), -1)
        self.assertEqual(len(self.retired), 2)
        # Nothing is left to send from; the caller takes the direct path.
        self.assertIsNone(self.send(packer, jobs, write))
        self.assertEqual(write.call_count, 2)
        packer.close()
        self.deregister.assert_not_called()

    def manager(self):
        manager = object.__new__(MooncakeKVManager)
        manager.main_kv_slab = self.slab
        manager._page_row_packer = None
        manager._page_row_packer_lock = threading.Lock()
        manager._stopped = False
        manager.transfer_queues = [None]
        manager.engine = SimpleNamespace(
            batch_register=self.register,
            batch_deregister=self.deregister,
            supports_array_writes=False,
            batch_transfer_sync=Mock(
                side_effect=lambda _, src, dst, n, intent: copy_ranges(src, dst, n)
            ),
        )
        return manager

    def test_manager_packs_unless_switched_off(self):
        manager = self.manager()
        dst = self.pool()
        jobs = self.jobs(2, dst)
        args = ("peer", jobs, self.src_pages, self.dst_pages)
        with envs.SGLANG_M31_PD_PACK_ROWS.override(False):
            self.assertIsNone(manager._send_packed_page_rows(*args))
        self.assertIsNone(manager._send_packed_page_rows("peer", jobs[:1], *args[2:]))
        manager.engine.batch_transfer_sync.assert_not_called()
        self.assertEqual(manager._send_packed_page_rows(*args), 0)
        self.addCleanup(manager._page_row_packer.close)
        manager.engine.batch_transfer_sync.assert_called_once()
        self.assertTrue(torch.equal(dst, self.direct(2)))


if __name__ == "__main__":
    unittest.main()

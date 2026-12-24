# SPDX-License-Identifier: Apache-2.0
"""Byte checks for PP3 to four TP4 draft destinations using real CPU tensors."""

import ctypes
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.mooncake import registered_buffers
from sglang.srt.disaggregation.mooncake.draft_head_packer import (
    DraftEntryJob,
    DraftHeadPacker,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestDraftHeadPacker(unittest.TestCase):
    def setUp(self):
        for name, factory in (
            ("Stream", Mock),
            ("stream", nullcontext),
            ("device", nullcontext),
        ):
            patched = patch.object(torch.cuda, name, factory)
            patched.start()
            self.addCleanup(patched.stop)
        self.reg = Mock()
        self.dereg = Mock(return_value=0)
        self.retired = []
        retired = patch.object(registered_buffers, "_QUARANTINED", self.retired)
        retired.start()
        self.addCleanup(retired.stop)

    def packer(self, tensors, page_size=128, window_pages=33):
        return DraftHeadPacker(
            tensors=tensors,
            page_size=page_size,
            window_pages=window_pages,
            register=self.reg,
            deregister=self.dereg,
        )

    @staticmethod
    def job(i, rank):
        return DraftEntryJob(
            entry=i, dst_base_ptr=(i + 1) << 30, head_start=rank, num_heads=1
        )

    def test_ring_all_four_ranks_exact_fp8(self):
        # All K then all V planes. Slot zero in the producer moves to slot
        # one in the receiver. Include arbitrary FP8 bits, even signed zero.
        rng = np.random.default_rng(442)
        planes = [
            torch.from_numpy(
                rng.integers(0, 256, (34 * 128, 4, 128), dtype=np.uint8)
            ).view(torch.float8_e4m3fn)
            for _ in range(10)
        ]
        packer = self.packer(planes)
        self.addCleanup(packer.close)
        src_pages = np.arange(1, 34, dtype=np.int64)
        dst_pages = src_pages + 33
        page_bytes = 128 * 128
        for rank in range(4):
            with self.subTest(rank=rank):
                jobs = [self.job(i, rank) for i in range(10)]

                def verify(src, dst, lengths):
                    self.assertEqual(len(src), 10)
                    self.assertEqual(lengths, [33 * page_bytes] * 10)
                    for i in range(10):
                        self.assertEqual(dst[i], jobs[i].dst_base_ptr + 34 * page_bytes)
                        ref = planes[i][128:, rank, :].view(torch.uint8).numpy()
                        self.assertTrue(
                            ctypes.string_at(src[i], lengths[i]) == ref.tobytes()
                        )
                    return 0

                self.assertEqual(
                    packer.send(
                        src_page_indices=src_pages,
                        dst_page_indices=dst_pages,
                        jobs=jobs,
                        transfer=verify,
                        contiguous_slot=True,
                    ),
                    0,
                )

    def test_reject_incompatible_layout_or_nonconsecutive_pages(self):
        invalid = [
            (torch.zeros((3, 4, 1, 2, 1), dtype=torch.uint8), [1, 2], [1, 2]),
            (torch.zeros((8, 4, 8), dtype=torch.uint8), [1, 3], [1, 2]),
            (torch.zeros((8, 4, 8), dtype=torch.uint8), [1, 2], [1, 3]),
            (torch.zeros((4, 4, 8), dtype=torch.uint8), [1, 2], [1, 2]),
        ]
        for plane, src, dst in invalid:
            packer = self.packer([plane], 2, 2)
            self.addCleanup(packer.close)
            transfer = Mock()
            with self.assertRaises(ValueError):
                packer.send(
                    src_page_indices=np.array(src),
                    dst_page_indices=np.array(dst),
                    jobs=[self.job(0, 1)],
                    transfer=transfer,
                    contiguous_slot=True,
                )
            transfer.assert_not_called()

    def test_generic_gather_and_teardown_drain(self):
        # Preserve the existing arbitrary-page path. Hold its synchronous
        # transfer open while two teardown callers race to close the packer.
        plane = torch.arange(8 * 4 * 8).to(torch.uint8).reshape(8, 4, 8)
        packer = self.packer([plane], 2, 2)
        ptrs, lengths = self.reg.call_args.args
        self.assertEqual(len(set(ptrs)), 4)
        self.assertEqual(lengths, [2 * 2 * 4 * 8] * 4)
        received, release = Event(), Event()

        def transfer(src, dst, lengths):
            self.assertEqual(lengths, [16, 16])
            for address, page in zip(src, (3, 1)):
                expected = plane[page * 2 : page * 2 + 2, 1].numpy().tobytes()
                self.assertEqual(ctypes.string_at(address, 16), expected)
            received.set()
            self.assertTrue(release.wait(5))
            return 0

        def send():
            return packer.send(
                src_page_indices=np.array([3, 1]),
                dst_page_indices=np.array([0, 4]),
                jobs=[self.job(0, 1)],
                transfer=transfer,
            )

        with ThreadPoolExecutor(max_workers=3) as workers:
            sent = workers.submit(send)
            self.assertTrue(received.wait(5))
            closers = [workers.submit(packer.close) for _ in range(2)]
            try:
                with packer._condition:
                    self.assertTrue(
                        packer._condition.wait_for(lambda: packer._closed, 5)
                    )
                self.dereg.assert_not_called()
                self.assertEqual(send(), -1)
            finally:
                release.set()
            self.assertEqual(sent.result(timeout=5), 0)
            for future in closers:
                future.result(timeout=5)
        packer.close()
        self.dereg.assert_called_once_with(ptrs)

    def test_deregister_failure_retains_buffers(self):
        packer = self.packer([torch.zeros((4, 4, 8), dtype=torch.uint8)], 2, 2)
        self.dereg.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "deregistration failed"):
            packer.close()
        self.assertEqual(len(self.retired), 4)
        packer.close()
        self.dereg.assert_called_once()

    def _send_ring(self, packer, transfer):
        return packer.send(
            src_page_indices=np.array([1, 2]),
            dst_page_indices=np.array([1, 2]),
            jobs=[self.job(0, 3)],
            transfer=transfer,
            contiguous_slot=True,
        )

    def test_negative_returns_never_reuse_or_deregister_failed_buffers(self):
        packer = self.packer([torch.zeros((6, 4, 8), dtype=torch.uint8)], 2, 2)
        transfer = Mock(return_value=-1)
        for _ in range(5):
            self.assertEqual(self._send_ring(packer, transfer), -1)
        self.assertEqual(transfer.call_count, 4)
        self.assertEqual(len({c.args[0][0] for c in transfer.call_args_list}), 4)
        self.assertEqual(len(self.retired), 4)
        packer.close()
        self.dereg.assert_not_called()

    def test_raising_transfer_keeps_failed_registration_only(self):
        packer = self.packer([torch.zeros((6, 4, 8), dtype=torch.uint8)], 2, 2)
        with self.assertRaises(RuntimeError):
            self._send_ring(packer, Mock(side_effect=RuntimeError("write failed")))
        self.assertEqual(self._send_ring(packer, Mock(return_value=0)), 0)
        packer.close()
        self.assertEqual(len(self.retired), 1)
        retired_ptr = self.retired[0].data.data_ptr()
        expected = [p for p in self.reg.call_args.args[0] if p != retired_ptr]
        self.dereg.assert_called_once_with(expected)

    def test_late_send_cannot_block_teardown_or_release_its_mr(self):
        packer = self.packer([torch.zeros((6, 4, 8), dtype=torch.uint8)], 2, 2)
        active = []

        def delayed(src, dst, lengths):
            active.extend(src)
            packer.close(timeout=0)
            self.assertNotIn(src[0], self.dereg.call_args.args[0])
            return 0

        self.assertEqual(self._send_ring(packer, delayed), 0)
        self.assertEqual([b.data.data_ptr() for b in self.retired], active)
        self.assertEqual(len(self.dereg.call_args.args[0]), 3)


if __name__ == "__main__":
    unittest.main()

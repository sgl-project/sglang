"""Exercise real head-slice gather/packing with a local-copy transport boundary."""

import concurrent.futures
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.mooncake import conn
from sglang.srt.distributed.device_communicators.kv_transfer_engine import (
    TransferIntent,
)
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
# backend-specific: PPU Triton gather and SAIL stream/allocation ordering.
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestMooncakeHeadSlicePacking(CustomTestCase):
    def _case(self, *, fail=False, barrier=None):
        sources = [
            (torch.arange(24 * 32, device="cuda").reshape(24, 32) + n * 37).to(
                torch.uint8
            )
            for n in range(3)
        ]
        targets = [
            torch.full((40, 8), 0xA5, device="cuda", dtype=torch.uint8) for _ in sources
        ]
        owner = self

        class CopyEngine:
            def __init__(self):
                self.calls = []
                self.deregistered = []

            def register(self, ptr, length):
                owner.assertEqual(length, 192)

            def deregister(self, ptr):
                self.deregistered.append(ptr)

            def batch_transfer_sync(self, session, srcs, dsts, lengths, intent):
                owner.assertIs(intent, TransferIntent.FOREGROUND)
                self.calls.append((srcs, dsts, lengths))
                if barrier is not None:
                    barrier.wait(timeout=30)
                for src, dst, n in zip(srcs, dsts, lengths):
                    buffers = [
                        w.buffer.buffer for w in packer.workers if w.buffer is not None
                    ]
                    source = next(
                        t for t in buffers if 0 <= src - t.data_ptr() < t.numel()
                    )
                    target = next(
                        t for t in targets if 0 <= dst - t.data_ptr() < t.numel()
                    )
                    a, b = src - source.data_ptr(), dst - target.data_ptr()
                    owner.assertLessEqual(a + n, source.numel())
                    owner.assertLessEqual(b + n, target.numel())
                    target.view(-1)[b : b + n].copy_(source.view(-1)[a : a + n])
                # Model the synchronous transport contract before reusing a chunk.
                torch.cuda.synchronize()
                return 17 if fail else 0

        engine = CopyEngine()
        packer = conn._KVHeadSlicePacker(engine, 0)
        args = (
            "session",
            [(a.data_ptr(), b.data_ptr()) for a, b in zip(sources, targets)],
            np.array([1, 3, 0, 5, 2], dtype=np.int32),
            np.array([4, 5, 1, 8, 2], dtype=np.int32),
            4,
            32,
            8,
            24,
        )
        return packer, engine, args, sources, targets

    def test_multiple_layers_noncontiguous_pages_and_multiple_chunks(self):
        with patch.object(conn, "_PACK_BUFFER_BYTES", 192):
            packer, engine, args, sources, targets = self._case()
            self.addCleanup(packer.close)
            self.assertEqual(packer.send(*args), 0)
            # Capacity is two pages x three layers, so five pages need three chunks.
            self.assertEqual(len(engine.calls), 9)
            self.assertEqual([sum(c[2]) for c in engine.calls], [64] * 6 + [32] * 3)
            src_rows = (
                (
                    torch.as_tensor(args[2], device="cuda")[:, None] * 4
                    + torch.arange(4, device="cuda")
                )
                .flatten()
                .long()
            )
            dst_rows = (
                (
                    torch.as_tensor(args[3], device="cuda")[:, None] * 4
                    + torch.arange(4, device="cuda")
                )
                .flatten()
                .long()
            )
            for source, target in zip(sources, targets):
                expected = torch.full_like(target, 0xA5)
                expected[dst_rows] = source[src_rows, 24:32]
                torch.testing.assert_close(target, expected, rtol=0, atol=0)
            packer.close()
            self.assertEqual(len(engine.deregistered), 1)

    def test_failed_send_retains_buffer_and_later_calls_fall_back(self):
        with patch.object(conn, "_PACK_BUFFER_BYTES", 192):
            packer, engine, args, sources, targets = self._case(fail=True)
            retained_before = len(conn._unsettled_buffers)
            self.assertEqual(packer.send(*args), 17)
            self.assertEqual(len(conn._unsettled_buffers), retained_before + 1)
            self.assertIsNone(packer.send(*args))
            self.assertEqual(len(engine.calls), 1)
            packer.close()
            self.assertFalse(engine.deregistered)
            # No asynchronous remote reads exist in this substitute; safe test cleanup.
            del conn._unsettled_buffers[retained_before:]

    def test_worker_sends_overlap_with_distinct_buffers(self):
        with patch.object(conn, "_PACK_BUFFER_BYTES", 192):
            # Warm the real gather first; only the blocking transport is substituted.
            warm, _, args, sources, targets = self._case()
            self.assertEqual(warm.send(*args), 0)
            warm.close()
            barrier = threading.Barrier(2)
            packer, engine, args, sources, targets = self._case(barrier=barrier)
            self.addCleanup(packer.close)
            # Use one page/layer; each worker must reach the transport simultaneously.
            args = (args[0], args[1][:1], args[2][:1], args[3][:1], *args[4:])
            # Different destinations avoid overlapping writes by the local substitute.
            second = (
                args[0],
                args[1],
                args[2],
                np.array([9], dtype=np.int32),
                *args[4:],
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(packer.send, *a) for a in (args, second)]
                self.assertEqual([f.result(timeout=60) for f in futures], [0, 0])
            self.assertEqual(len(packer.workers), 2)
            self.assertEqual(len({w.buffer.get_ptr() for w in packer.workers}), 2)


if __name__ == "__main__":
    unittest.main()

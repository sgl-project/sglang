"""Bitwise expert-weight packing and installation on CUDA."""

import unittest

import torch

from sglang.kernels.ops.moe.eplb_copy_rows import eplb_copy_rows, packed_row_width
from sglang.srt.eplb import flash_rebalance
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=12, stage="base-a-jit-kernel-unit", runner_config="amd")


class TestEplbCopyRows(CustomTestCase):
    def test_repeated_sources_and_idle_ranks(self):
        for n in (1, 2, 6, 10):
            with self.subTest(components=n):
                tensors = [
                    torch.randint(
                        -(2**31),
                        2**31,
                        (5, 1024 * (i + 1)),
                        dtype=torch.int32,
                        device="cuda",
                    )
                    for i in range(n)
                ]
                expected = torch.cat(tensors, dim=1)
                send = torch.empty(
                    (3, packed_row_width(tensors)), dtype=torch.int32, device="cuda"
                )
                slots = torch.tensor([3, 0, 3], device="cuda")
                eplb_copy_rows(tensors, send, slots, slots, install=False)
                self.assertTrue(torch.equal(send, expected[slots]))
                dst = torch.tensor([4, 0, 2], device="cuda")
                src = torch.tensor([0, 1, 0], device="cuda")
                expected[dst] = send[src]
                eplb_copy_rows(tensors, send, dst, src, install=True)
                eplb_copy_rows(tensors, send, dst[:0], src[:0], install=True)
                self.assertTrue(torch.equal(torch.cat(tensors, dim=1), expected))

    def test_non_4kib_and_localized_components(self):
        # Mix 4 KiB-aligned domain-localized weights (with padded inter-bank
        # stride), MN-major scales, non-4KiB scales, and 1D scalars.
        cap = 5
        row_u8 = 4096 * 2
        pad_u8 = 4096 * 3
        backing = torch.randint(
            0, 256, (2 * (cap * row_u8 + pad_u8),), dtype=torch.uint8, device="cuda"
        )
        backing_ref = backing.clone()
        w_loc = backing.as_strided(
            (cap, 2, 64, row_u8 // 64), (row_u8, cap * row_u8 + pad_u8, row_u8 // 64, 1)
        )
        mn_scale = torch.randint(
            -(2**31), 2**31, (cap, 16, 64), dtype=torch.int32, device="cuda"
        ).mT
        tail_scale = torch.randn((cap, 12, 16), dtype=torch.float32, device="cuda")
        scalar = torch.arange(cap, dtype=torch.int64, device="cuda")

        originals = [w_loc, mn_scale, tail_scale, scalar]
        expected = [t.clone() for t in originals]
        rows = flash_rebalance._storage_rows(originals)
        self.assertEqual(len(rows), 5)

        send = torch.empty(
            (3, packed_row_width(rows)), dtype=torch.int32, device="cuda"
        )
        slots = torch.tensor([3, 1, 3], dtype=torch.int64, device="cuda")
        eplb_copy_rows(rows, send, slots, slots, install=False)

        dst = torch.tensor([4, 0, 2], dtype=torch.int64, device="cuda")
        src = torch.tensor([0, 1, 0], dtype=torch.int64, device="cuda")
        eplb_copy_rows(rows, send, dst, src, install=True)

        for orig, exp in zip(originals, expected, strict=True):
            gathered = exp[slots]
            exp[dst] = gathered[src]
            self.assertTrue(torch.equal(orig, exp))
        # Inter-bank VMM padding bytes must remain untouched.
        gap_lo = cap * row_u8
        gap_hi = cap * row_u8 + pad_u8
        self.assertTrue(torch.equal(backing[gap_lo:gap_hi], backing_ref[gap_lo:gap_hi]))


if __name__ == "__main__":
    unittest.main()

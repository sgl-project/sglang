"""Bitwise expert-weight packing and installation on CUDA."""

import unittest

import torch

from sglang.kernels.ops.moe.eplb_copy_rows import eplb_copy_rows
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestEplbCopyRows(CustomTestCase):
    def test_repeated_sources_and_idle_ranks(self):
        for n in (1, 2, 6):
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
                    (3, expected.shape[1]), dtype=torch.int32, device="cuda"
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


if __name__ == "__main__":
    unittest.main()

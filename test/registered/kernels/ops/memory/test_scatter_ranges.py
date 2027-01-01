import unittest

import torch

from sglang.kernels.ops.memory.scatter_ranges import scatter_ranges
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestScatterRanges(CustomTestCase):
    def test_copies_each_range_and_nothing_else(self):
        sizes = [8, 8192, 8200, 40960, 24, 65536 + 8]
        src = torch.randint(0, 256, (sum(sizes),), dtype=torch.uint8, device="cuda")
        dst = torch.zeros(2 * sum(sizes) + 64, dtype=torch.uint8, device="cuda")
        src_offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        dst_offsets = [2 * o + 16 for o in src_offsets]
        expected = torch.zeros_like(dst)
        for s, d, n in zip(src_offsets, dst_offsets, sizes):
            expected[d : d + n] = src[s : s + n]

        def table(base, offsets):
            return torch.tensor(
                [base + o for o in offsets], dtype=torch.int64, device="cuda"
            )

        scatter_ranges(
            table(src.data_ptr(), src_offsets),
            table(dst.data_ptr(), dst_offsets),
            torch.tensor(sizes, dtype=torch.int64, device="cuda"),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(dst, expected))


if __name__ == "__main__":
    unittest.main()

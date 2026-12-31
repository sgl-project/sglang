# SPDX-License-Identifier: Apache-2.0
import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.ring_merge import ring_merge
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestRingMerge(CustomTestCase):
    def test_partial_and_final_rounding(self):
        rng = torch.Generator(device="cuda").manual_seed(17)
        blocks = torch.randn(
            4, 1, 35, 40, 128, device="cuda", dtype=torch.bfloat16, generator=rng
        )
        stats = torch.randn(4, 1, 40, 35, device="cuda", generator=rng)
        out, lse = blocks[0], stats[0]
        ref, logsum = out.float(), lse
        for i in range(1, 4):
            final = i == 3
            out, lse = ring_merge(out, lse, blocks[i], stats[i], final=final)
            weight = (stats[i] - logsum).sigmoid().transpose(1, 2).unsqueeze(-1)
            ref = ref - weight * (ref - blocks[i].float())
            logsum = logsum - F.logsigmoid(logsum - stats[i])
            expected = ref.bfloat16() if final else ref
            self.assertTrue(
                torch.equal(out.view(torch.uint8), expected.view(torch.uint8))
            )
            self.assertTrue(
                torch.equal(lse.view(torch.uint8), logsum.view(torch.uint8))
            )


if __name__ == "__main__":
    unittest.main()

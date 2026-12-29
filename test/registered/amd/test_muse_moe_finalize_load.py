"""The Muse Spark finalize kernel counting this rank's routed rows per expert."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

EXPERTS, LOCAL, HIDDEN, INTER, TOPK = 16, 4, 256, 256, 4


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestMuseMoeFinalizeLoad(CustomTestCase):
    def test_counts_and_output(self):
        from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

        torch.manual_seed(0)
        w13 = torch.randn(LOCAL, 2 * INTER, HIDDEN, dtype=torch.bfloat16, device="cuda")
        w2 = torch.randn(LOCAL, HIDDEN, INTER, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(HIDDEN, dtype=torch.bfloat16, device="cuda")
        for rows in (1, 9, 64, 300):
            for start in (0, 8):
                x = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, device="cuda")
                ids = torch.rand(rows, EXPERTS, device="cuda").topk(TOPK).indices.int()
                scores = torch.rand(rows, TOPK, device="cuda")
                args = (x, scores, ids, w13, w2, start, gamma)
                load = torch.zeros(EXPERTS, dtype=torch.int32, device="cuda")
                want = muse_moe_triton(*args)
                for _ in range(2):
                    self.assertTrue(
                        torch.equal(muse_moe_triton(*args, load=load), want)
                    )
                counts = 2 * torch.bincount(ids.reshape(-1), minlength=EXPERTS).int()
                counts[:start] = 0
                counts[start + LOCAL :] = 0
                self.assertTrue(torch.equal(load, counts), (rows, start))


if __name__ == "__main__":
    unittest.main()

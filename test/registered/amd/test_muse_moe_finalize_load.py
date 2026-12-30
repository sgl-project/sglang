"""The Muse Spark finalize kernel counting this rank's routed rows per expert."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-a", runner_config="1-gpu-small-amd")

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

    def test_a_strided_counter_is_rejected(self):
        """The kernel adds at load_ptr + expert, so a column of a table would count into its neighbor."""
        from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

        w13 = torch.zeros(LOCAL, 2 * INTER, HIDDEN, dtype=torch.bfloat16, device="cuda")
        w2 = torch.zeros(LOCAL, HIDDEN, INTER, dtype=torch.bfloat16, device="cuda")
        gamma = torch.ones(HIDDEN, dtype=torch.bfloat16, device="cuda")
        x = torch.zeros(16, HIDDEN, dtype=torch.bfloat16, device="cuda")
        ids = torch.arange(8, 8 + TOPK, device="cuda").int().repeat(16, 1)
        scores = torch.ones(16, TOPK, device="cuda")
        stats = torch.zeros(EXPERTS, 2, dtype=torch.int32, device="cuda")
        args = (x, scores, ids, w13, w2, 8, gamma)
        for load in (stats[:, 0], stats, stats[:, 0].cpu().contiguous()):
            with self.assertRaisesRegex(AssertionError, "contiguous int32 vector"):
                muse_moe_triton(*args, load=load)
        self.assertFalse(stats.any())
        row = torch.zeros(2, EXPERTS, dtype=torch.int32, device="cuda")
        muse_moe_triton(*args, load=row[0])
        self.assertEqual(row[0, 8 : 8 + TOPK].tolist(), [16] * TOPK)
        self.assertEqual(int(row.sum()), 16 * TOPK)

    def test_captured_graph_counts_each_replay(self):
        from sglang.srt.rocm_muse_spark.muse_moe_triton import muse_moe_triton

        torch.manual_seed(0)
        w13 = torch.randn(LOCAL, 2 * INTER, HIDDEN, dtype=torch.bfloat16, device="cuda")
        w2 = torch.randn(LOCAL, HIDDEN, INTER, dtype=torch.bfloat16, device="cuda")
        gamma = torch.randn(HIDDEN, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(16, HIDDEN, dtype=torch.bfloat16, device="cuda")
        ids = torch.rand(16, EXPERTS, device="cuda").topk(TOPK).indices.int()
        scores = torch.rand(16, TOPK, device="cuda")
        load = torch.zeros(EXPERTS, dtype=torch.int32, device="cuda")
        args = (x, scores, ids, w13, w2, LOCAL, gamma)
        want = muse_moe_triton(*args, load=load)  # compiles before the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = muse_moe_triton(*args, load=load)
        load.zero_()
        for _ in range(2):
            graph.replay()
        self.assertTrue(torch.equal(out, want))
        counts = 2 * torch.bincount(ids.reshape(-1), minlength=EXPERTS).int()
        counts[:LOCAL] = 0
        counts[2 * LOCAL :] = 0
        self.assertTrue(torch.equal(load, counts))


if __name__ == "__main__":
    unittest.main()

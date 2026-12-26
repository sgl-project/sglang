"""Check strided CSA TopK and candidate overflow against explicit token sets."""

import unittest

import torch

from sglang.kernels.ops.attention.ling import csa_select
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestCandidateSelect(CustomTestCase):
    def test_strided_topk_with_causal_tail(self):
        blocks = 529
        positions = torch.tensor([-1, 5, 2114, 2115], dtype=torch.int32, device="cuda")
        logits = torch.arange(blocks, device="cuda", dtype=torch.float32).repeat(4, 1)
        logits[-1].zero_()
        dst = torch.full((4, 2183), -23, device="cuda", dtype=torch.int32)
        csa_select.ling_csa_select_and_expand_topk_v2(
            logits, positions, 4, 2048, out=dst[:, :2176], sort_block_ids=True
        )
        self.assertTrue((dst[:, 2176:] == -23).all().item())
        for row, last in enumerate(positions.tolist()):
            complete, tail = divmod(last + 1, 4)
            count = min(complete, 512)
            # At the tied cutoff any 512 distinct complete blocks are valid.
            ids = dst[row, : 4 * count : 4].tolist()
            self.assertEqual(ids, sorted(set(ids)))
            self.assertTrue(all(i % 4 == 0 and 0 <= i < 4 * complete for i in ids))
            if row != 3:
                self.assertEqual(
                    ids, list(range(4 * (complete - count), 4 * complete, 4))
                )
            tokens = [i + j for i in ids for j in range(4)]
            tokens.extend(range(4 * complete, 4 * complete + tail))
            self.assertEqual(
                dst[row, :2176].tolist(), tokens + [-1] * (2176 - len(tokens))
            )

    def test_tied_candidates_overflow(self):
        # Every visible block qualifies, exceeding the candidate buffer.
        blocks = 32768
        logits = torch.zeros(1, blocks, device="cuda")
        positions = torch.tensor([blocks * 4 + 1], device="cuda", dtype=torch.int32)
        output = csa_select.ling_csa_select_and_expand_fused(logits, positions, 4, 2048)
        expected = list(range(2048)) + [blocks * 4, blocks * 4 + 1]
        self.assertEqual(output[0].tolist(), expected + [-1] * 126)


if __name__ == "__main__":
    unittest.main()

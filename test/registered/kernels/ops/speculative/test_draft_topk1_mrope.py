"""draft_topk1_postprocess(mrope_positions=...) must
advance the [3, bs] mrope positions exactly as the separate add_(1) and leave the
argmax / positions / draft-token outputs unchanged."""

import unittest

import torch

from sglang.kernels.ops.speculative.topk1 import (
    draft_topk1_commit_tokens,
    draft_topk1_postprocess,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
# backend-specific: the ROCm Triton build (wave64) is what GLM-5 MTP drafting runs on MI35x
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


class TestDraftTopk1Mrope(CustomTestCase):
    def test_matches_separate_add(self):
        torch.manual_seed(0)
        for bs in (1, 3, 8):
            logits = torch.randn(bs, 154880, device="cuda", dtype=torch.bfloat16)
            pos = torch.randint(0, 1000, (bs,), device="cuda")
            mrope_full = torch.randint(0, 1000, (3, bs + 2), device="cuda")
            outs = []
            for fused in (False, True):
                p, mr = pos.clone(), mrope_full.clone()[:, 1 : bs + 1]
                toks = torch.zeros(bs, 3, dtype=torch.long, device="cuda")
                tp, ti = draft_topk1_postprocess(
                    logits, p, toks, 1, mrope_positions=mr if fused else None
                )
                if not fused:
                    mr.add_(1)
                outs.append((tp, ti, p, mr, toks))
            for a, b in zip(*outs):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_commit_tokens_matches_postprocess(self):
        """draft_topk1_commit_tokens has draft_topk1_postprocess's outputs
        and side effects for the same selected tokens."""
        torch.manual_seed(1)
        for bs in (1, 4):
            logits = torch.randn(bs, 154880, device="cuda", dtype=torch.bfloat16)
            pos = torch.randint(0, 1000, (bs,), device="cuda")
            mrope = torch.randint(0, 1000, (3, bs), device="cuda")
            outs = []
            for fused in (False, True):
                p, mr = pos.clone(), mrope.clone()
                toks = torch.zeros(bs, 3, dtype=torch.long, device="cuda")
                if fused:
                    tokens = logits.float().argmax(-1)
                    tp, ti = draft_topk1_commit_tokens(tokens, p, toks, 2, mr)
                else:
                    tp, ti = draft_topk1_postprocess(
                        logits, p, toks, 2, mrope_positions=mr
                    )
                outs.append((tp, ti, p, mr, toks))
            for a, b in zip(*outs):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

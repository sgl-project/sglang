"""The fast selection of beam candidates from whole-vocabulary logits."""

import unittest

import torch

from sglang.srt.beam_search.coordinator import _rows_topk_logprobs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestFastVocabSelection(CustomTestCase):
    def test_same_candidates_as_the_default_path(self):
        """The row logsumexp kernel on CUDA, and its torch fallback elsewhere, plus
        the top-k in the stored dtype must give the default path's candidates and
        log-probabilities."""
        rng = torch.Generator().manual_seed(0)
        for device in ("cuda", "cpu"):
            for dtype in (torch.float32, torch.bfloat16):
                logits = (torch.randn(9, 5000, generator=rng) * 3.0).to(device, dtype)
                pieces = [logits[:1], logits[1:]]
                with self.subTest(device=device, dtype=dtype):
                    ref_logprobs, ref_tokens = _rows_topk_logprobs(
                        pieces, 16, use_row_logsumexp_kernel=False
                    )
                    logprobs, tokens = _rows_topk_logprobs(
                        pieces, 16, use_row_logsumexp_kernel=True
                    )
                    torch.testing.assert_close(
                        logprobs, ref_logprobs, rtol=0, atol=1e-5
                    )
                    # bfloat16 rows repeat values, and tied tokens may come in
                    # another order: compare the logits the chosen tokens point at.
                    chosen = logits.float().gather(1, tokens)
                    ref_chosen = logits.float().gather(1, ref_tokens)
                    self.assertTrue(torch.equal(chosen, ref_chosen))
                    self.assertTrue(all(len(set(row)) == 16 for row in tokens.tolist()))


if __name__ == "__main__":
    unittest.main()

"""Tests for fused draft position shift and spec draft glue helpers."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.speculative.cache_locs import (
    assign_draft_cache_locs_contiguous_func,
)
from sglang.kernels.ops.speculative.eagle import prepare_draft_extend_layout
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSpecDraftGluePosShift(unittest.TestCase):
    def test_assign_draft_cache_locs_position_shift_parity(self):
        device = torch.device("cuda")
        req_to_token = torch.arange(4 * 64, dtype=torch.int32, device=device).view(
            4, 64
        )
        req_pool_indices = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([5, 11, 20], dtype=torch.int64, device=device)
        bs, topk, num_cols = 3, 1, 4

        out_base = torch.empty(
            (bs * topk * num_cols,), dtype=torch.int64, device=device
        )
        pos_base = torch.empty_like(seq_lens)
        mrope_base = torch.empty((3, bs), dtype=torch.int64, device=device)
        assign_draft_cache_locs_contiguous_func(
            req_pool_indices,
            req_to_token,
            seq_lens,
            out_base,
            topk,
            num_cols,
            positions=pos_base,
            mrope=mrope_base,
            position_shift=0,
        )

        for shift in (0, 1, 2):
            out_s = torch.empty_like(out_base)
            pos_s = torch.empty_like(pos_base)
            mrope_s = torch.empty_like(mrope_base)
            assign_draft_cache_locs_contiguous_func(
                req_pool_indices,
                req_to_token,
                seq_lens,
                out_s,
                topk,
                num_cols,
                positions=pos_s,
                mrope=mrope_s,
                position_shift=shift,
            )
            self.assertTrue(torch.equal(out_s, out_base))
            self.assertTrue(torch.equal(pos_s, pos_base + shift))
            self.assertTrue(torch.equal(mrope_s, mrope_base + shift))

    def test_prepare_draft_extend_layout_position_shift_parity(self):
        device = torch.device("cuda")
        seq_lens = torch.tensor([7, 15, 31, 64], dtype=torch.int64, device=device)
        width = 4
        p0, e0, post0, (pos0, starts0, mrope0) = prepare_draft_extend_layout(
            seq_lens, width, with_mrope=True, position_shift=0
        )
        for shift in (0, 1, 2):
            ps, es, posts, (poss, startss, mropes) = prepare_draft_extend_layout(
                seq_lens, width, with_mrope=True, position_shift=shift
            )
            self.assertTrue(torch.equal(ps, p0))
            self.assertTrue(torch.equal(es, e0))
            self.assertTrue(torch.equal(posts, post0))
            self.assertTrue(torch.equal(startss, starts0))
            self.assertTrue(torch.equal(poss, pos0 + shift))
            self.assertTrue(torch.equal(mropes, mrope0 + shift))


if __name__ == "__main__":
    unittest.main()

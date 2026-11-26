import time
import unittest

import torch

from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="nightly-kernel-main-test-1-gpu-xpu", nightly=True)

# Measured 4.5x (14 vs 62 us per call) on Arc Pro B60; margin absorbs runner noise.
MIN_SPEEDUP_OVER_TORCH = 1.5


def _torch_greedy_verify(candidates, target_predict):
    """Per-op torch form of the greedy verify rule that the fused kernel replaces."""
    matches = candidates[:, 1:] == target_predict[:, :-1]
    correct_len = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    rows = torch.arange(candidates.shape[0], device=candidates.device)
    bonus = target_predict[rows, correct_len]
    return correct_len.to(torch.int32), bonus.to(torch.int64)


def _make_inputs(*, bs, block_size, seed):
    gen = torch.Generator().manual_seed(seed)
    target_predict = torch.randint(0, 50, (bs, block_size), generator=gen)
    candidates = torch.randint(0, 50, (bs, block_size), generator=gen)
    # Row r copies the target's first r predictions into its drafts, so leading
    # match counts sweep 0..block_size-1 across the batch.
    for r in range(bs):
        n = min(r, block_size - 1)
        candidates[r, 1 : 1 + n] = target_predict[r, :n]
    return candidates, target_predict


def _seconds_per_call(fn, *, iters=200, repeats=5):
    for _ in range(10):
        fn()
    torch.xpu.synchronize()
    best = float("inf")
    for _ in range(repeats):
        tic = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.xpu.synchronize()
        best = min(best, (time.perf_counter() - tic) / iters)
    return best


@unittest.skipUnless(is_xpu(), "Intel XPU not available")
class TestDFlashCorrectDraftsAndBonusXPU(CustomTestCase):
    def test_matches_torch_greedy_verify(self):
        """XPU accept lengths and bonus tokens equal the torch greedy rule, from rows
        that reject the first draft to rows that accept all."""
        for block_size in (1, 2, 6, 7, 8, 17):
            with self.subTest(block_size=block_size):
                candidates, target_predict = _make_inputs(
                    bs=9, block_size=block_size, seed=block_size
                )
                ref_len, ref_bonus = _torch_greedy_verify(candidates, target_predict)
                got_len, got_bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=candidates.to("xpu"),
                    target_predict=target_predict.to("xpu"),
                )
                self.assertEqual(got_len.dtype, torch.int32)
                self.assertEqual(got_bonus.dtype, torch.int64)
                self.assertTrue(torch.equal(got_len.cpu(), ref_len))
                self.assertTrue(torch.equal(got_bonus.cpu(), ref_bonus))

    def test_finishes_faster_than_torch_greedy_verify(self):
        """Greedy verify runs every decode step and must not fall back to the per-op
        torch rule on XPU, as it did while the fused kernel was gated to CUDA."""
        candidates, target_predict = _make_inputs(bs=16, block_size=8, seed=0)
        candidates, target_predict = candidates.to("xpu"), target_predict.to("xpu")

        fused = _seconds_per_call(
            lambda: compute_dflash_correct_drafts_and_bonus(
                candidates=candidates, target_predict=target_predict
            )
        )
        reference = _seconds_per_call(
            lambda: _torch_greedy_verify(candidates, target_predict)
        )

        self.assertGreaterEqual(
            reference / fused,
            MIN_SPEEDUP_OVER_TORCH,
            f"{fused * 1e6:.1f} us per call vs torch {reference * 1e6:.1f} us",
        )


if __name__ == "__main__":
    unittest.main()

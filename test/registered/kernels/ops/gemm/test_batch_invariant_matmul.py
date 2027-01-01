"""The batch-invariant matmul kernels must be bit-reproducible.

Deterministic inference swaps ``mm`` for the Triton kernels in
``batch_invariant_ops``.  The segmented split-K kernel picks its tiles, warps
and split from a launch table, so the bits must not depend on that choice, nor
on the batch shape: otherwise greedy requests stop being repeat- and
batch-invariant.  (The persistent and segmented kernels accumulate in a
different order and are deliberately not compared against each other.)
"""

import unittest
from unittest import mock

import torch

import sglang.srt.batch_invariant_ops.batch_invariant_ops as bio
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

# (M, N, K): decode-shaped GEMMs plus a K that is not a multiple of the 64-wide
# K block.
SHAPES = [
    (1, 6144, 4096),
    (7, 4096, 1100),
    (16, 2048, 2048),
    (64, 1536, 2048),
    # K < 1024: the MoE expert down_proj of Qwen3-30B-A3B and friends.
    (1, 2048, 768),
    (16, 1024, 768),
    (64, 4096, 768),
]

# (BLOCK_M, BLOCK_N, num_warps, num_stages, split) handed to the same kernel.
LAUNCHES = [
    (32, 128, 4, 3, False),
    (32, 128, 4, 3, True),
    (32, 64, 4, 2, False),
    (32, 64, 4, 3, False),
    (64, 64, 4, 3, False),
    (64, 128, 4, 3, False),
    (128, 128, 8, 3, False),
]


class TestBatchInvariantMatmul(CustomTestCase):
    def _inputs(self, m: int, n: int, k: int):
        generator = torch.Generator(device="cuda").manual_seed(0)
        a = torch.randn(
            (m, k), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        b = torch.randn(
            (k, n), device="cuda", dtype=torch.bfloat16, generator=generator
        )
        return a, b

    def _assert_same_bits(self, out: torch.Tensor, ref: torch.Tensor) -> None:
        self.assertEqual(out.shape, ref.shape)
        torch.testing.assert_close(
            out.view(torch.int16), ref.view(torch.int16), rtol=0, atol=0
        )

    def _segmented(self, a, b, launch):
        with mock.patch.object(bio, "_segmented_matmul_launch", lambda **_: launch):
            return bio._matmul_segmented_triton(a, b, torch.bfloat16)

    def test_launch_does_not_change_bits(self):
        for m, n, k in SHAPES:
            a, b = self._inputs(m, n, k)
            ref = self._segmented(a, b, LAUNCHES[0])
            for launch in LAUNCHES[1:]:
                with self.subTest(M=m, N=n, K=k, launch=launch):
                    self._assert_same_bits(self._segmented(a, b, launch), ref)

    def test_row_is_batch_invariant(self):
        n, k = 2048, 2048
        a, b = self._inputs(64, n, k)
        ref = self._segmented(a, b, LAUNCHES[0])
        for m in (1, 4, 16, 64):
            rows = [0] if m == 1 else [0, 1, m - 1]
            out = self._segmented(a[:m], b, LAUNCHES[0])
            for row in rows:
                with self.subTest(M=m, row=row):
                    self._assert_same_bits(out[row], ref[row])

    def test_small_k_dispatch_is_invariant_across_m_thresholds(self):
        # Regression: K < 1024 used segmented only at M <= 64 and switched the
        # same (K, N) cell to the persistent kernel at M >= 65. Those kernels
        # accumulate differently, so row 0 changed when the batch crossed 64.
        for n, k in ((2048, 768), (4096, 512)):
            a, b = self._inputs(512, n, k)
            with (
                mock.patch.object(bio, "_ENABLE_MM_DEEPGEMM", False),
                mock.patch.object(bio, "_ENABLE_MM_FALLBACK_VARIANT", False),
                mock.patch.object(
                    bio, "_can_use_flashinfer_mm_bf16", return_value=False
                ),
            ):
                ref = bio.matmul_persistent(a[:1], b)
                for m in (64, 65, 128, 129, 256, 257, 512):
                    out = bio.matmul_persistent(a[:m], b)
                    with self.subTest(N=n, K=k, M=m, row=0):
                        self._assert_same_bits(out[0:1], ref)

                    # Also check a non-zero row so tile changes and row position
                    # are covered, not just the first program's first row.
                    last = a[m - 1 : m]
                    last_ref = bio.matmul_persistent(last, b)
                    with self.subTest(N=n, K=k, M=m, row=m - 1):
                        self._assert_same_bits(out[m - 1 : m], last_ref)

    def test_small_k_qualification_does_not_change_with_m(self):
        """A qualifying K<1024 cell must never return to persistent above an M
        threshold; only its tile may change, otherwise row bits depend on batch."""
        for n, k in ((768, 640), (2048, 768), (4096, 512), (8192, 512)):
            launches = [
                bio._segmented_matmul_launch_cuda(M=m, N=n, K=k)
                for m in (1, 64, 65, 128, 129, 256, 257, 1024, 2048)
            ]
            with self.subTest(N=n, K=k):
                self.assertTrue(all(launch is not None for launch in launches))
                self.assertTrue(all(launch[-1] is False for launch in launches))

        for n, k in ((768, 512), (2048, 512)):
            for m in (1, 64, 257, 2048):
                with self.subTest(N=n, K=k, M=m):
                    self.assertIsNone(bio._segmented_matmul_launch_cuda(M=m, N=n, K=k))

    def test_repeatable(self):
        a, b = self._inputs(16, 2048, 2048)
        self._assert_same_bits(
            self._segmented(a, b, LAUNCHES[0]), self._segmented(a, b, LAUNCHES[0])
        )


if __name__ == "__main__":
    unittest.main()

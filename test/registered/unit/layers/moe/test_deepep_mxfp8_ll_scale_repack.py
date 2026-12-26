"""Derived-property tests for the DeepEP PR823 MXFP8 scale repack.

The repack's ground truth is DeepEP's kernel write formula: byte for
(token t, column block c) lands at physical index
``[expert, t // 128, c // 4, (t % 128) % 32, (t % 128) // 32, c % 4]`` in
``[E, rm, rk, 32, 4, 4]``, which DeepEP permutes to ``[32, 4, rm, 4, rk, E]``
before returning. DeepGEMM's masked grouped GEMM requires
``[E, m, rk]`` int32, MN-major, row stride a multiple of 4, pack byte order
little-endian (``c % 4`` selects the byte). Deleting these cases would let
any "looks equivalent" permute rewrite silently corrupt the byte order or the
within-tile token order.
"""

import unittest

import torch

from sglang.srt.layers.moe.moe_runner.deep_gemm_mxfp8_ll import (
    is_pr823_mxfp8_scale,
    repack_pr823_mxfp8_scale,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def make_kernel_written_scales(num_experts, rm, rk):
    """Scale tensor exactly as DeepEP's dispatch kernel would write it."""
    physical = torch.zeros(num_experts, rm, rk, 32, 4, 4, dtype=torch.uint8)
    for t in range(rm * 128):
        for c in range(rk * 4):
            value = (t * (rk * 4) + c) % 251 + 1
            physical[-1, t // 128, c // 4, (t % 128) % 32, (t % 128) // 32, c % 4] = (
                value
            )
    return physical.permute(3, 4, 1, 5, 2, 0)


class TestPr823Mxfp8ScaleRepack(CustomTestCase):
    def test_roundtrip_preserves_every_token_block_byte(self):
        num_experts, rm, rk = 2, 3, 5
        num_tokens = rm * 128 - 100
        scales = make_kernel_written_scales(num_experts, rm, rk)

        packed = repack_pr823_mxfp8_scale(scales, num_tokens=num_tokens)

        for t in range(num_tokens):
            for c in range(rk * 4):
                want = (t * (rk * 4) + c) % 251 + 1
                pack = packed[-1, t, c // 4].item()
                self.assertEqual((pack >> (8 * (c % 4))) & 0xFF, want)

    def test_output_is_mn_major_tma_aligned(self):
        num_experts, rm, rk = 2, 3, 5
        num_tokens = rm * 128 - 127  # not a multiple of 4
        scales = make_kernel_written_scales(num_experts, rm, rk)

        packed = repack_pr823_mxfp8_scale(scales, num_tokens=num_tokens)

        stride = packed.stride()
        self.assertEqual(stride[-2], 1)
        self.assertGreaterEqual(stride[-1], (num_tokens + 3) // 4 * 4)
        self.assertEqual(stride[-1] % 4, 0)
        self.assertEqual(stride[-3], stride[-1] * rk)
        # DeepGEMM requires the scale's M to equal the activation rows exactly;
        # the alignment lives in the stride, not in extra rows.
        self.assertEqual(packed.shape, (num_experts, num_tokens, rk))
        self.assertEqual(packed.dtype, torch.int32)

    def test_only_6d_uint8_takes_the_pr823_path(self):
        self.assertTrue(is_pr823_mxfp8_scale(torch.zeros(32, 4, 2, 4, 3, 2, dtype=torch.uint8)))
        self.assertFalse(is_pr823_mxfp8_scale(torch.zeros(2, 8, 3)))
        self.assertFalse(is_pr823_mxfp8_scale(torch.zeros(2, 8, 3, dtype=torch.uint8)))

    def test_rejects_wrong_tile_shape_and_over_capacity(self):
        scales = make_kernel_written_scales(2, 3, 5)
        with self.assertRaisesRegex(ValueError, "tile"):
            repack_pr823_mxfp8_scale(
                torch.zeros(16, 4, 3, 4, 5, 2, dtype=torch.uint8), num_tokens=8
            )
        with self.assertRaisesRegex(ValueError, "capacity"):
            repack_pr823_mxfp8_scale(scales, num_tokens=3 * 128 + 1)


if __name__ == "__main__":
    unittest.main()

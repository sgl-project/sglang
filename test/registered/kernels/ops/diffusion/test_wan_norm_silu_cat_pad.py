# SPDX-License-Identifier: Apache-2.0
"""Fused Wan RMSNorm+SiLU + causal conv input build (wan_rmsnorm_silu_cat_pad)."""

import unittest

import torch

from sglang.kernels.ops.diffusion import (
    can_use_wan_rmsnorm_silu_cat_pad,
    cat_pad_channels_last_3d,
    wan_rmsnorm_silu,
    wan_rmsnorm_silu_cat_pad,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestWanNormSiLUCatPad(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not torch.cuda.is_available() or torch.version.hip is not None:
            self.skipTest("NVIDIA CUDA required")
        torch.manual_seed(1729)

    @staticmethod
    def _cl3d(shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype).to(
            memory_format=torch.channels_last_3d
        )

    def assertBitEqual(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.stride(), expected.stride())
        bits = torch.int16 if actual.dtype == torch.bfloat16 else torch.int32
        self.assertTrue(torch.equal(actual.view(bits), expected.view(bits)))

    @torch.inference_mode()
    def test_matches_two_kernel_chain_bit_for_bit(self):
        padding = (1, 1, 1, 1, 2, 0)
        for dtype in (torch.bfloat16, torch.float32):
            for c, t, h, w in (
                (96, 1, 8, 12),
                (192, 2, 5, 7),
                (384, 1, 3, 4),
                (16, 3, 4, 4),
            ):
                with self.subTest(dtype=dtype, channels=c, t=t):
                    gamma = torch.randn(c, device="cuda", dtype=dtype)
                    bias = torch.randn(c, device="cuda", dtype=dtype)
                    conv_bias = torch.randn(c, device="cuda", dtype=dtype)
                    scale = c**0.5
                    x = self._cl3d((1, c, t, h, w), dtype)
                    for cache_t in (0, 2):
                        cache = (
                            self._cl3d((1, c, cache_t, h, w), dtype)
                            if cache_t
                            else None
                        )
                        for use_bias, use_conv_bias in (
                            (False, False),
                            (True, True),
                        ):
                            b = bias if use_bias else None
                            cb = conv_bias if use_conv_bias else None
                            self.assertTrue(
                                can_use_wan_rmsnorm_silu_cat_pad(
                                    x, gamma, b, cb, cache, padding, 2
                                )
                            )
                            fused = wan_rmsnorm_silu_cat_pad(
                                x,
                                gamma,
                                b,
                                scale,
                                conv_bias=cb,
                                cache=cache,
                                padding=padding,
                                keep_cache_t=2,
                            )
                            y = wan_rmsnorm_silu(x, gamma, b, scale, conv_bias=cb)
                            ref = cat_pad_channels_last_3d(y, cache, padding, 2)
                            self.assertBitEqual(fused[0], ref[0])
                            self.assertBitEqual(fused[1], ref[1])
                            self.assertEqual(
                                fused[0].is_contiguous(
                                    memory_format=torch.channels_last_3d
                                ),
                                True,
                            )

    @torch.inference_mode()
    def test_predicate_rejects_unsupported_requests(self):
        gamma = torch.randn(96, device="cuda", dtype=torch.bfloat16)
        x = self._cl3d((1, 96, 1, 8, 12))
        padding = (1, 1, 1, 1, 2, 0)
        cache = self._cl3d((1, 96, 2, 8, 12))
        self.assertTrue(
            can_use_wan_rmsnorm_silu_cat_pad(x, gamma, None, None, None, padding, 2)
        )
        self.assertTrue(
            can_use_wan_rmsnorm_silu_cat_pad(x, gamma, None, None, cache, padding, 2)
        )
        # channel-first hidden state / cache
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x.contiguous(), gamma, None, None, None, padding, 2
            )
        )
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x, gamma, None, None, cache.contiguous(), padding, 2
            )
        )
        # temporal front padding smaller than the cache, asymmetric padding,
        # trailing temporal padding
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x, gamma, None, None, cache, (1, 1, 1, 1, 1, 0), 2
            )
        )
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x, gamma, None, None, None, (1, 0, 1, 1, 2, 0), 2
            )
        )
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x, gamma, None, None, None, (1, 1, 1, 1, 2, 1), 2
            )
        )
        # fp32 affine on bf16 x changes the output dtype (autocast promotion)
        self.assertFalse(
            can_use_wan_rmsnorm_silu_cat_pad(
                x, gamma.float(), None, None, None, padding, 2
            )
        )


if __name__ == "__main__":
    unittest.main()

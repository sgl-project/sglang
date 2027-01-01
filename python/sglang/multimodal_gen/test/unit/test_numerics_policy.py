# SPDX-License-Identifier: Apache-2.0
"""The worker states its approximate-numerics settings instead of inheriting them.

TF32 convolutions and bf16 reduced-precision reduction change what is computed,
so leaving them at whatever the installed PyTorch defaults to makes the exact
tier's contract depend on the build. The policy sets both explicitly.
"""

import sys
import unittest
from unittest.mock import patch

import pytest
import torch

from sglang.multimodal_gen.runtime.utils.numerics_policy import apply_numerics_policy


class TestNumericsPolicy(unittest.TestCase):
    def setUp(self):
        cuda_platform = patch(
            "sglang.multimodal_gen.runtime.utils.numerics_policy.current_platform.is_cuda",
            return_value=True,
        )
        cuda_platform.start()
        self.addCleanup(cuda_platform.stop)
        self._cudnn_tf32 = torch.backends.cudnn.allow_tf32
        self._bf16_reduction = (
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )

    def tearDown(self):
        torch.backends.cudnn.allow_tf32 = self._cudnn_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (
            self._bf16_reduction
        )

    def test_both_switches_follow_the_policy(self):
        for tf32, bf16 in ((False, False), (True, True), (False, True)):
            with self.subTest(tf32=tf32, bf16=bf16):
                apply_numerics_policy(
                    allow_cudnn_tf32=tf32,
                    allow_bf16_reduced_precision_reduction=bf16,
                )
                self.assertEqual(torch.backends.cudnn.allow_tf32, tf32)
                self.assertEqual(
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    bf16,
                )

    def test_the_strict_setting_is_reachable_from_any_starting_state(self):
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True

        apply_numerics_policy(
            allow_cudnn_tf32=False,
            allow_bf16_reduced_precision_reduction=False,
        )

        self.assertFalse(torch.backends.cudnn.allow_tf32)
        self.assertFalse(
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        )

    def test_rms_norm_stays_on_aten(self):
        registry = pytest.importorskip("torch._native.registry")
        with patch.object(registry, "deregister_op_overrides") as deregister:
            apply_numerics_policy(
                allow_cudnn_tf32=True,
                allow_bf16_reduced_precision_reduction=True,
            )
        deregister.assert_called_once_with(
            disable_op_symbols=["_fused_rms_norm", "_fused_rms_norm_backward"]
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

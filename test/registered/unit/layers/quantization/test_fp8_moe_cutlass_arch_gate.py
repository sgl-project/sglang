"""Unit tests for the GPU-architecture gate of the CUTLASS FP8 MoE backend.

`fp8_blockwise_scaled_grouped_mm` only has SM90 and SM100 kernels. On SM120
(RTX PRO 6000 / RTX 50-series) `--moe-runner-backend cutlass` with a block-FP8
checkpoint used to pass `Fp8MoEMethod.__init__` and then fail at the first
MoE forward (during CUDA graph capture) with
"No implemented fp8_blockwise_scaled_grouped_mm for current compute
capability: 120". The constructor must reject that configuration up front.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _platform(sm: int) -> SimpleNamespace:
    return SimpleNamespace(is_sm90=sm == 90, is_sm100=sm == 100, is_sm120=sm == 120)


class TestFp8MoECutlassArchGate(CustomTestCase):
    def setUp(self):
        moe = get_flags().moe
        saved = moe.runner_backend
        moe.runner_backend = MoeRunnerBackend.CUTLASS
        self.addCleanup(setattr, moe, "runner_backend", saved)
        patcher = patch.object(fp8_module, "cutlass_fp8_supported", lambda: True)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def _make_block_fp8_method(sm: int) -> Fp8MoEMethod:
        with patch.object(fp8_module, "get_platform", lambda: _platform(sm)):
            return Fp8MoEMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                )
            )

    def test_accepts_sm90_and_sm100(self):
        for sm in (90, 100):
            with self.subTest(sm=sm):
                self.assertIsInstance(self._make_block_fp8_method(sm), Fp8MoEMethod)

    def test_rejects_sm120(self):
        with self.assertRaisesRegex(AssertionError, "requires SM90 or SM100"):
            self._make_block_fp8_method(120)


if __name__ == "__main__":
    unittest.main()

"""CPU unit tests for MXFP8 activation-preparation dispatch."""

import importlib
import unittest
from unittest.mock import patch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4MoEMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

per_token_group_quant_module = importlib.import_module(
    "sglang.kernels.ops.quantization.per_token_group_quant"
)


class TestMxfp4FlashinferSituGuard(CustomTestCase):
    def _builds_runner(
        self,
        fi_kernel,
        activation="silu",
        *,
        backend=MoeRunnerBackend.FLASHINFER_MXFP4,
        no_combine=False,
    ):
        runner = object()
        method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
        method._fi_kernel = fi_kernel
        method.use_mega_moe = False
        with (
            patch(
                "sglang.srt.layers.quantization.mxfp4.get_moe_runner_backend",
                return_value=backend,
            ),
            patch(
                "sglang.srt.layers.quantization.mxfp4.MoeRunner",
                return_value=runner,
            ),
        ):
            method.create_moe_runner(
                object(),
                MoeRunnerConfig(activation=activation, no_combine=no_combine),
            )
        return method.runner is runner

    def test_cutlass_runners_reject_situ(self):
        """Kimi-K3 on SM90/SM120 loaded and served with GPT-OSS SwiGLU experts."""
        for fi_kernel in ("cutlass_sm90", "cutlass_sm120"):
            with self.subTest(fi_kernel=fi_kernel):
                with self.assertRaisesRegex(NotImplementedError, "SiTU"):
                    self._builds_runner(fi_kernel, "situ")

    def test_runner_built_when_kernel_has_the_activation(self):
        for fi_kernel, activation in (
            ("trtllm_sm100", "situ"),
            ("cutlass_sm90", "silu"),
            ("cutlass_sm120", "silu"),
        ):
            with self.subTest(fi_kernel=fi_kernel, activation=activation):
                self.assertTrue(self._builds_runner(fi_kernel, activation))

    def test_cutedsl_runner_rejects_no_combine(self):
        """Uncombined per-expert routes (no_combine=True) must not enter CuTe-DSL."""
        with self.assertRaisesRegex(NotImplementedError, "no_combine"):
            self._builds_runner(
                None,
                backend=MoeRunnerBackend.FLASHINFER_CUTEDSL,
                no_combine=True,
            )


if __name__ == "__main__":
    unittest.main()

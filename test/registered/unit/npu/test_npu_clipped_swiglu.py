"""Unit tests for AscendRunnerCore clipped SwiGLU routing in MoE."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sglang.srt.layers.quantization.unquant  # noqa: F401
from sglang.srt.hardware_backend.npu.moe.activation import (
    AllGatherActivationWrapper,
    NPUSwiglu,
    NPUSwigluWithLimit,
)
from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerCore
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=2, suite="extra-a-test-npu")


def _build_runner(
    kernel_cls,
    *,
    swiglu_limit=10.0,
    activation="silu",
    use_tp_all_gather=False,
    is_deepep=False,
    is_ascend_ops=False,
):
    kernel = kernel_cls()
    cfg = SimpleNamespace(
        layer=SimpleNamespace(w2_kernel=kernel, w13_kernel=kernel),
        activation=activation,
        is_gated=True,
        swiglu_limit=swiglu_limit,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        use_tp_all_gather_activation=use_tp_all_gather,
    )
    a2a = SimpleNamespace(
        is_deepep=lambda: is_deepep,
        is_ascend_ops=lambda: is_ascend_ops,
    )
    with (
        patch(
            "sglang.srt.layers.moe.moe_runner.ascend.get_moe_a2a_backend",
            return_value=a2a,
        ),
        patch(
            "sglang.srt.layers.moe.moe_runner.ascend.is_npu_arch35",
            return_value=True,
        ),
    ):
        return AscendRunnerCore(cfg)


class TestNPUClippedSwiGLURouting(unittest.TestCase):
    def test_ascend_runner_selects_clipped_swiglu_across_a2a_backends(self):
        from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
            _NPUBlockFp8MoEKernel,
        )
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        for backend_name, is_deepep, is_ascend_ops in (
            ("none", False, False),
            ("deepep", True, False),
            ("ascend_ops", False, True),
        ):
            with self.subTest(a2a_backend=backend_name):
                runner = _build_runner(
                    NPUUnquantMoEMethod,
                    swiglu_limit=10.0,
                    is_deepep=is_deepep,
                    is_ascend_ops=is_ascend_ops,
                )
                self.assertIsInstance(runner.activation, NPUSwigluWithLimit)
                self.assertEqual(runner.activation.limit, 10.0)

        runner_ag = _build_runner(
            NPUUnquantMoEMethod, swiglu_limit=10.0, use_tp_all_gather=True
        )
        self.assertIsInstance(runner_ag.activation, AllGatherActivationWrapper)
        self.assertIsInstance(runner_ag.activation.inner, NPUSwigluWithLimit)

        runner_fp8 = _build_runner(_NPUBlockFp8MoEKernel, swiglu_limit=7.0)
        self.assertIsInstance(runner_fp8.activation, NPUSwigluWithLimit)
        self.assertEqual(runner_fp8.activation.limit, 7.0)

    def test_w4a4_clips_before_down_projection_quantization(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUW4A4MXFP4MoEMethod,
        )

        def kernel():
            return NPUW4A4MXFP4MoEMethod("w13", use_fused_gmm1=True)

        runner = _build_runner(kernel, swiglu_limit=7.0)
        self.assertIsInstance(runner.activation, NPUSwigluWithLimit)
        self.assertEqual(runner.activation.limit, 7.0)
        with self.assertRaisesRegex(NotImplementedError, "swiglu_limit"):
            _build_runner(kernel, activation="situ", swiglu_limit=7.0)

    def test_ascend_runner_without_positive_swiglu_limit_keeps_default_path(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        for swiglu_limit in (None, 0.0):
            runner = _build_runner(NPUUnquantMoEMethod, swiglu_limit=swiglu_limit)
            self.assertIsInstance(runner.activation, NPUSwiglu)


if __name__ == "__main__":
    unittest.main()

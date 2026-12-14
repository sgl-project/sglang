"""Unit tests for NPU clipped SwiGLU fusion in MoE."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.layers.quantization.unquant  # noqa: F401
from sglang.srt.hardware_backend.npu.moe.activation import (
    AllGatherActivationWrapper,
    NPUSwiglu,
    NPUSwigluWithLimit,
)
from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerCore
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _build_runner(kernel_cls, *, swiglu_limit=10.0, use_tp_all_gather=False):
    kernel = object.__new__(kernel_cls)
    cfg = SimpleNamespace(
        layer=SimpleNamespace(w2_kernel=kernel, w13_kernel=kernel),
        activation="silu",
        is_gated=True,
        swiglu_limit=swiglu_limit,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        use_tp_all_gather_activation=use_tp_all_gather,
    )
    a2a = SimpleNamespace(is_deepep=lambda: False, is_ascend_ops=lambda: False)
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


class TestNPUClippedSwiGLU(unittest.TestCase):
    def test_npu_swiglu_with_limit_dispatches_to_fused_op(self):
        x = torch.randn((4, 16), dtype=torch.bfloat16)
        expected = torch.empty((4, 8), dtype=torch.bfloat16)
        mock_op = MagicMock(return_value=expected)

        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=mock_op), create=True
        ):
            out, scale = NPUSwigluWithLimit(limit=10.0)._apply_activation(x)

        self.assertIs(out, expected)
        self.assertIsNone(scale)
        mock_op.assert_called_once_with(
            x,
            alpha=1.0,
            limit=10.0,
            bias=0.0,
            interleaved=False,
        )

    def test_ascend_runner_selects_clipped_swiglu_for_unquant_and_block_fp8(self):
        from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
            _NPUBlockFp8MoEKernel,
        )
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        runner = _build_runner(NPUUnquantMoEMethod, swiglu_limit=10.0)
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

    def test_ascend_runner_without_positive_swiglu_limit_keeps_default_path(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        for swiglu_limit in (None, 0.0):
            runner = _build_runner(NPUUnquantMoEMethod, swiglu_limit=swiglu_limit)
            self.assertIsInstance(runner.activation, NPUSwiglu)


if __name__ == "__main__":
    unittest.main()

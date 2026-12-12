"""Unit tests for NPU clipped SwiGLU fusion in MoE."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant  # noqa: F401
from sglang.srt.hardware_backend.npu.moe.activation import (
    AllGatherActivationWrapper,
    NPUSwiglu,
    NPUSwigluDeepEPKernel,
    NPUSwigluStepAndMul,
    NPUSwigluWithLimit,
)
from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerCore
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _ref_clipped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (F.silu(gate) * up).to(x.dtype)


class _FakeNpuTensor(torch.Tensor):
    """Minimal CPU-backed tensor subclass reporting device.type == 'npu'."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):
        return SimpleNamespace(type="npu", index=0)


def _build_runner(
    kernel_cls,
    *,
    swiglu_limit=10.0,
    gemm1_alpha=None,
    gemm1_clamp_limit=None,
    use_tp_all_gather=False,
    is_deepep=False,
):
    kernel = object.__new__(kernel_cls)
    cfg = SimpleNamespace(
        layer=SimpleNamespace(w2_kernel=kernel, w13_kernel=kernel),
        activation="silu",
        is_gated=True,
        swiglu_limit=swiglu_limit,
        gemm1_alpha=gemm1_alpha,
        gemm1_clamp_limit=gemm1_clamp_limit,
        use_tp_all_gather_activation=use_tp_all_gather,
    )
    backend = SimpleNamespace(
        is_deepep=lambda: is_deepep, is_ascend_ops=lambda: False
    )
    fake_act_mod = SimpleNamespace(
        swiglu_oai_quant=lambda *a, **kw: None, swiglu_oai=lambda *a, **kw: None
    )
    with (
        patch(
            "sglang.srt.layers.moe.moe_runner.ascend._uses_fused_gmm1",
            return_value=False,
        ),
        patch(
            "sglang.srt.layers.moe.moe_runner.ascend.is_npu_arch35",
            return_value=True,
        ),
        patch(
            "sglang.srt.layers.moe.moe_runner.ascend.get_moe_a2a_backend",
            return_value=backend,
        ),
        patch.dict(
            "sys.modules", {"sgl_kernel_npu.operators.activation": fake_act_mod}
        ),
    ):
        return AscendRunnerCore(cfg)


class TestNPUClippedSwiGLU(unittest.TestCase):
    def test_fallback_matches_fp32_clip_before_silu(self):
        x = torch.tensor(
            [[15.0, -20.0, 12.0, -12.0], [1.5, -0.5, 2.0, -3.0]],
            dtype=torch.bfloat16,
        )
        out, scale = NPUSwigluWithLimit(limit=7.0)._apply_activation(x)
        self.assertIsNone(scale)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, _ref_clipped_swiglu(x, limit=7.0)))

    def test_npu_dispatches_to_fused_clipped_swiglu_kernel(self):
        captured = {}

        def fake_op(x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False):
            captured["args"] = (alpha, limit, bias, interleaved)
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=fake_op), create=True
        ):
            out, scale = NPUSwigluWithLimit(limit=10.0)._apply_activation(
                _FakeNpuTensor(raw)
            )
        self.assertIsNone(scale)
        self.assertEqual(captured["args"], (1.0, 10.0, 0.0, False))
        self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, limit=10.0)))

    def test_npu_fp32_or_missing_op_uses_fallback(self):
        called = 0

        def counting_op(*args, **kwargs):
            nonlocal called
            called += 1
            raise AssertionError("FP32 input should not dispatch to BF16/FP16 op")

        raw_fp32 = torch.randn((4, 16), dtype=torch.float32)
        with patch.object(
            torch.ops,
            "npu",
            SimpleNamespace(npu_clipped_swiglu=counting_op),
            create=True,
        ):
            out_fp32, _ = NPUSwigluWithLimit(limit=7.0)._apply_activation(
                _FakeNpuTensor(raw_fp32)
            )
        self.assertEqual(called, 0)
        self.assertTrue(torch.allclose(out_fp32, _ref_clipped_swiglu(raw_fp32, 7.0)))

        raw_bf16 = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        with patch.object(torch.ops, "npu", SimpleNamespace(), create=True):
            out_bf16, _ = NPUSwigluWithLimit(limit=7.0)._apply_activation(
                _FakeNpuTensor(raw_bf16)
            )
        self.assertTrue(torch.equal(out_bf16, _ref_clipped_swiglu(raw_bf16, 7.0)))

    def test_ascend_runner_selects_clipped_swiglu_for_unquant_moe(self):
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

    def test_ascend_runner_unquant_without_positive_limit_keeps_default_path(self):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        for swiglu_limit in (None, 0.0):
            runner = _build_runner(NPUUnquantMoEMethod, swiglu_limit=swiglu_limit)
            self.assertIsInstance(runner.activation, NPUSwiglu)

    def test_ascend_runner_special_activation_params_and_block_fp8(self):
        from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
            _NPUBlockFp8MoEKernel,
        )
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        runner_deepep = _build_runner(
            NPUUnquantMoEMethod,
            swiglu_limit=10.0,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            is_deepep=True,
        )
        self.assertIsInstance(runner_deepep.activation, NPUSwigluDeepEPKernel)
        self.assertEqual(runner_deepep.activation.alpha, 1.702)
        self.assertEqual(runner_deepep.activation.limit, 7.0)

        runner_no_a2a = _build_runner(
            NPUUnquantMoEMethod,
            swiglu_limit=10.0,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            is_deepep=False,
        )
        self.assertIsInstance(runner_no_a2a.activation, NPUSwigluStepAndMul)
        self.assertEqual(runner_no_a2a.activation._clamp_limit, 7.0)

        runner_fp8 = _build_runner(_NPUBlockFp8MoEKernel, swiglu_limit=7.0)
        self.assertIsInstance(runner_fp8.activation, NPUSwigluWithLimit)
        self.assertEqual(runner_fp8.activation.limit, 7.0)


if __name__ == "__main__":
    unittest.main()

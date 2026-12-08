"""Unit tests for NPU clipped SwiGLU fusion in MoE and GLM-5.3 ViT."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.moe.activation import (
    AllGatherActivationWrapper,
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
        return SimpleNamespace(type="npu")


class TestNPUClippedSwiGLU(unittest.TestCase):
    def test_fallback_matches_fp32_clip_before_silu(self):
        x = torch.tensor(
            [[15.0, -20.0, 12.0, -12.0], [1.5, -0.5, 2.0, -3.0]],
            dtype=torch.bfloat16,
        )
        act = NPUSwigluWithLimit(limit=7.0)
        out, scale = act._apply_activation(x)
        expected = _ref_clipped_swiglu(x, limit=7.0)
        self.assertIsNone(scale)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(out, expected))

    def test_npu_dispatches_to_fused_clipped_swiglu_kernel(self):
        captured = {}

        def fake_clipped_swiglu(
            x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False
        ):
            captured["args"] = (alpha, limit, bias, interleaved)
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        x_npu = _FakeNpuTensor(raw)
        fake_ops = SimpleNamespace(npu_clipped_swiglu=fake_clipped_swiglu)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            act = NPUSwigluWithLimit(limit=10.0)
            out, scale = act._apply_activation(x_npu)

        self.assertIsNone(scale)
        self.assertEqual(captured["args"], (1.0, 10.0, 0.0, False))
        self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, limit=10.0)))

    def test_npu_fp32_input_uses_fallback_not_fused_op(self):
        called = False

        def fake_clipped_swiglu(*args, **kwargs):
            nonlocal called
            called = True
            raise AssertionError("FP32 input should not dispatch to BF16/FP16 op")

        raw = torch.randn((4, 16), dtype=torch.float32)
        x_npu = _FakeNpuTensor(raw)
        fake_ops = SimpleNamespace(npu_clipped_swiglu=fake_clipped_swiglu)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            act = NPUSwigluWithLimit(limit=7.0)
            out, _ = act._apply_activation(x_npu)

        self.assertFalse(called)
        self.assertTrue(torch.allclose(out, _ref_clipped_swiglu(raw, limit=7.0)))

    def test_ascend_runner_selects_clipped_swiglu_for_unquant_moe(self):
        import sglang.srt.layers.quantization.unquant  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        unquant_kernel = object.__new__(NPUUnquantMoEMethod)
        layer = SimpleNamespace(w2_kernel=unquant_kernel, w13_kernel=unquant_kernel)

        for use_ag in (False, True):
            with self.subTest(use_tp_all_gather_activation=use_ag):
                cfg = SimpleNamespace(
                    layer=layer,
                    activation="silu",
                    swiglu_limit=10.0,
                    gemm1_alpha=None,
                    gemm1_clamp_limit=None,
                    use_tp_all_gather_activation=use_ag,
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
                ):
                    runner = AscendRunnerCore(cfg)

                if use_ag:
                    self.assertIsInstance(runner.activation, AllGatherActivationWrapper)
                    self.assertIsInstance(runner.activation.inner, NPUSwigluWithLimit)
                    self.assertEqual(runner.activation.inner.limit, 10.0)
                else:
                    self.assertIsInstance(runner.activation, NPUSwigluWithLimit)
                    self.assertEqual(runner.activation.limit, 10.0)

    def test_glm5_vit_swiglu_clamped_npu_dispatch(self):
        from sglang.srt.models.glm5_next import swiglu_clamped

        captured = {}

        def fake_clipped_swiglu(
            x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False
        ):
            captured["args"] = (alpha, limit, bias, interleaved)
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        x_npu = _FakeNpuTensor(raw)
        fake_ops = SimpleNamespace(npu_clipped_swiglu=fake_clipped_swiglu)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            out = swiglu_clamped(x_npu, 7.0)

        self.assertEqual(captured["args"], (1.0, 7.0, 0.0, False))
        self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, limit=7.0)))


if __name__ == "__main__":
    unittest.main()

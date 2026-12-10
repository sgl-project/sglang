"""Unit tests for NPU clipped SwiGLU fusion in MoE and GLM-5.3 ViT."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant  # noqa: F401
from sglang.srt.hardware_backend.npu.moe.activation import (
    _NPU_CLIPPED_SWIGLU_SUPPORT,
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
    def setUp(self):
        _NPU_CLIPPED_SWIGLU_SUPPORT.clear()

    def tearDown(self):
        _NPU_CLIPPED_SWIGLU_SUPPORT.clear()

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

    def test_unsupported_inputs_skip_fused_op_upfront(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped

        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)
        called = 0

        def counting_op(*args, **kwargs):
            nonlocal called
            called += 1
            raise AssertionError("Unsupported input should skip fused op upfront")

        raw_fp32 = torch.randn((4, 16), dtype=torch.float32)
        raw_nc = torch.randn((16, 4), dtype=torch.bfloat16).t()
        raw_bf16 = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0

        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=counting_op), create=True
        ):
            act = NPUSwigluWithLimit(limit=7.0)
            out_fp32, _ = act._apply_activation(_FakeNpuTensor(raw_fp32))
            out_nc, _ = act._apply_activation(_FakeNpuTensor(raw_nc))
            out_zero = swiglu_clamped(_FakeNpuTensor(raw_bf16), 0.0)

        self.assertEqual(called, 0)
        self.assertEqual(_NPU_CLIPPED_SWIGLU_SUPPORT, {})
        self.assertTrue(torch.allclose(out_fp32, _ref_clipped_swiglu(raw_fp32, 7.0)))
        self.assertTrue(torch.equal(out_nc, _ref_clipped_swiglu(raw_nc, 7.0)))
        self.assertTrue(
            torch.equal(out_zero.as_subclass(torch.Tensor), _ref_clipped_swiglu(raw_bf16, 0.0))
        )

    def test_unavailable_op_caches_and_falls_back(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped

        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)
        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        x_npu = _FakeNpuTensor(raw)

        for err, expected_calls in (
            (TypeError("unexpected keyword argument 'bias'"), 1),
            (NotImplementedError("npu_clipped_swiglu is not implemented"), 2),
            (RuntimeError("当前 CANN 版本不支持该算子"), 2),
        ):
            with self.subTest(err=repr(err)):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                calls = 0

                def failing_op(*args, **kwargs):
                    nonlocal calls
                    calls += 1
                    raise err

                with patch.object(
                    torch.ops,
                    "npu",
                    SimpleNamespace(npu_clipped_swiglu=failing_op),
                    create=True,
                ):
                    act = NPUSwigluWithLimit(limit=7.0)
                    out1, _ = act._apply_activation(x_npu)
                    out2, _ = act._apply_activation(x_npu)
                    vit_out = swiglu_clamped(x_npu, 7.0)

                self.assertEqual(calls, expected_calls)
                self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), False)
                expected = _ref_clipped_swiglu(raw, 7.0)
                self.assertTrue(torch.equal(out1, expected))
                self.assertTrue(torch.equal(out2, expected))
                self.assertTrue(torch.equal(vit_out.as_subclass(torch.Tensor), expected))

    def test_shape_specific_error_does_not_poison_cache_when_probe_succeeds(self):
        raw_bad = torch.randn((4, 32), dtype=torch.bfloat16) * 4.0
        raw_ok = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0

        for err in (
            RuntimeError("unsupported shape (4, 32)"),
            NotImplementedError("unsupported shape (4, 32)"),
        ):
            with self.subTest(err=repr(err)):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                shapes = []

                def shape_strict_op(x, *, limit=7.0, **kwargs):
                    shapes.append(tuple(x.shape))
                    if tuple(x.shape) == (4, 32):
                        raise err
                    return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

                with patch.object(
                    torch.ops,
                    "npu",
                    SimpleNamespace(npu_clipped_swiglu=shape_strict_op),
                    create=True,
                ):
                    act = NPUSwigluWithLimit(limit=7.0)
                    out_bad, _ = act._apply_activation(_FakeNpuTensor(raw_bad))
                    self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True)
                    out_ok, _ = act._apply_activation(_FakeNpuTensor(raw_ok))

                self.assertEqual(shapes, [(4, 32), (1, 2), (4, 16)])
                self.assertTrue(torch.equal(out_bad, _ref_clipped_swiglu(raw_bad, 7.0)))
                self.assertTrue(torch.equal(out_ok, _ref_clipped_swiglu(raw_ok, 7.0)))

    def test_runtime_and_device_errors_are_reraised(self):
        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0
        act = NPUSwigluWithLimit(limit=7.0)

        for err in (
            torch.OutOfMemoryError("NPU out of memory"),
            RuntimeError("AICore execution error: 507015"),
            RuntimeError("call aclnnGroupedMatmul failed, error code is 161002"),
        ):
            with self.subTest(err=repr(err)):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                calls = 0

                def fail_once(x, *, limit=7.0, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise err
                    return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

                with patch.object(
                    torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=fail_once), create=True
                ):
                    with self.assertRaises(type(err)) as ctx:
                        act._apply_activation(_FakeNpuTensor(raw))
                    self.assertIs(ctx.exception, err)
                    out, _ = act._apply_activation(_FakeNpuTensor(raw))
                self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True)
                self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, 7.0)))

        # OOM during the (1, 2) probe must also propagate verbatim.
        _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
        probe_oom = torch.OutOfMemoryError("NPU OOM during probe")

        def probe_oom_op(x, **kwargs):
            raise probe_oom if tuple(x.shape) == (1, 2) else RuntimeError("unsupported shape")

        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=probe_oom_op), create=True
        ):
            with self.assertRaises(torch.OutOfMemoryError) as ctx:
                act._apply_activation(_FakeNpuTensor(raw))
        self.assertIs(ctx.exception, probe_oom)
        self.assertNotIn((0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT)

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

    def test_ascend_runner_special_activation_params_take_priority(self):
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

    def test_ascend_runner_block_fp8_selects_clipped_swiglu_with_fallback(self):
        from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
            _NPUBlockFp8MoEKernel,
        )

        runner = _build_runner(_NPUBlockFp8MoEKernel, swiglu_limit=7.0)
        self.assertIsInstance(runner.activation, NPUSwigluWithLimit)

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        fake_ops = SimpleNamespace(
            npu_clipped_swiglu=lambda *a, **kw: (_ for _ in ()).throw(
                RuntimeError("aclnnClippedSwiGlu unsupported on this CANN/SoC")
            )
        )
        with patch.object(torch.ops, "npu", fake_ops, create=True):
            out, scale = runner.activation._apply_activation(_FakeNpuTensor(raw))
        self.assertIsNone(scale)
        self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, limit=7.0)))

    def test_glm5_vit_swiglu_clamped_npu_dispatch_and_fallback_parity(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped

        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)
        captured = {}

        def fake_op(x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False):
            captured["args"] = (alpha, limit, bias, interleaved)
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        # Fixed BF16 case (gate=-1, up=3.5, limit=7): FP32-intermediate gives -0.94140625.
        fixed = torch.tensor([[-1.0, 3.5]], dtype=torch.bfloat16)
        expected_fixed = torch.tensor([[-0.94140625]], dtype=torch.bfloat16)
        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0

        with patch.object(
            torch.ops, "npu", SimpleNamespace(npu_clipped_swiglu=fake_op), create=True
        ):
            out_fused = swiglu_clamped(_FakeNpuTensor(raw), 7.0)
            fixed_fused = swiglu_clamped(_FakeNpuTensor(fixed), 7.0)
        with patch.object(torch.ops, "npu", SimpleNamespace(), create=True):
            out_fallback = swiglu_clamped(_FakeNpuTensor(raw), 7.0)
            fixed_fallback = swiglu_clamped(_FakeNpuTensor(fixed), 7.0)

        self.assertEqual(captured["args"], (1.0, 7.0, 0.0, False))
        self.assertTrue(torch.equal(out_fused, _ref_clipped_swiglu(raw, limit=7.0)))
        self.assertTrue(torch.equal(out_fallback.as_subclass(torch.Tensor), out_fused))
        self.assertTrue(torch.equal(fixed_fused, expected_fixed))
        self.assertTrue(
            torch.equal(fixed_fallback.as_subclass(torch.Tensor), expected_fixed)
        )


if __name__ == "__main__":
    unittest.main()

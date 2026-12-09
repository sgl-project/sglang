"""Unit tests for NPU clipped SwiGLU fusion in MoE and GLM-5.3 ViT."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.moe.activation import (
    _NPU_CLIPPED_SWIGLU_SUPPORT,
    AllGatherActivationWrapper,
    NPUSwiglu,
    NPUSwigluDeepEPKernel,
    NPUSwigluStepAndMul,
    NPUSwigluWithLimit,
)
import sglang.srt.layers.quantization.unquant  # noqa: F401
from sglang.srt.layers.moe.moe_runner.ascend import AscendRunnerCore
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _ref_clipped_swiglu(x: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = x.float().chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (F.silu(gate) * up).to(x.dtype)


def _ref_vit_swiglu_clamped(y: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = torch.chunk(y, 2, dim=-1)
    gate = torch.clamp(gate, max=limit)
    up = torch.clamp(up, min=-limit, max=limit)
    return F.silu(gate) * up


class _FakeNpuTensor(torch.Tensor):
    """Minimal CPU-backed tensor subclass reporting device.type == 'npu'."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def device(self):
        return SimpleNamespace(type="npu", index=0)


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

    def test_registered_op_runtime_unsupported_caches_and_falls_back(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, '__wrapped__', _swiglu_clamped)

        call_count = 0

        def failing_clipped_swiglu(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("aclnnClippedSwiGlu unsupported on this CANN/SoC")

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        x_npu = _FakeNpuTensor(raw)
        fake_ops = SimpleNamespace(npu_clipped_swiglu=failing_clipped_swiglu)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            act = NPUSwigluWithLimit(limit=7.0)
            out1, scale1 = act._apply_activation(x_npu)
            # Second call (and ViT call) should hit cached False without re-invoking op.
            out2, scale2 = act._apply_activation(x_npu)
            vit_out = swiglu_clamped(x_npu, 7.0)

        # Op/SoC-level unavailability is cached immediately on the first call
        # without any extra probe tensor allocation.
        self.assertEqual(call_count, 1)
        self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), False)
        self.assertIsNone(scale1)
        self.assertIsNone(scale2)
        self.assertTrue(torch.equal(out1, _ref_clipped_swiglu(raw, limit=7.0)))
        self.assertTrue(torch.equal(out2, _ref_clipped_swiglu(raw, limit=7.0)))
        self.assertTrue(
            torch.equal(vit_out.as_subclass(torch.Tensor), _ref_vit_swiglu_clamped(raw, 7.0))
        )

    def test_missing_aclnn_symbol_in_old_cann_caches_and_falls_back(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        x_npu = _FakeNpuTensor(raw)

        for err_msg in (
            (
                "aclnnClippedSwiglu or aclnnClippedSwigluGetWorkspaceSize not in "
                "libopapi.so, or libopapi.so not found.\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:1234, Device:0, RankID:0)"
            ),
            (
                "aclnnClippedSwiglu or aclnnClippedSwigluGetWorkspaceSize not in "
                "libopapi.so, or libopapi.so not found.\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:161002, Device:0, RankID:0)"
            ),
            (
                "aclnnClippedSwiglu or aclnnClippedSwigluGetWorkspaceSize not in "
                "libopapi.so, or libopapi.so not found.\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:2161001, Device:0, RankID:0)"
            ),
            "aclnnClippedSwigluGetWorkspaceSize not in libopapi.so",
            "Get aclnnClippedSwigluGetWorkspaceSize failed",
            "aclnnClippedSwiglu function not found.",
        ):
            with self.subTest(err_msg=err_msg):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                call_count = 0

                def missing_symbol_op(*args, **kwargs):
                    nonlocal call_count
                    call_count += 1
                    raise RuntimeError(err_msg)

                fake_ops = SimpleNamespace(npu_clipped_swiglu=missing_symbol_op)
                with patch.object(torch.ops, "npu", fake_ops, create=True):
                    act = NPUSwigluWithLimit(limit=7.0)
                    out1, scale1 = act._apply_activation(x_npu)
                    out2, scale2 = act._apply_activation(x_npu)
                    vit_out = swiglu_clamped(x_npu, 7.0)

                self.assertEqual(call_count, 1)
                self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), False)
                self.assertIsNone(scale1)
                self.assertIsNone(scale2)
                self.assertTrue(torch.equal(out1, _ref_clipped_swiglu(raw, limit=7.0)))
                self.assertTrue(torch.equal(out2, _ref_clipped_swiglu(raw, limit=7.0)))
                self.assertTrue(
                    torch.equal(
                        vit_out.as_subclass(torch.Tensor),
                        _ref_vit_swiglu_clamped(raw, 7.0),
                    )
                )

    def test_oom_and_device_errors_are_reraised_not_swallowed(self):
        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0
        act = NPUSwigluWithLimit(limit=7.0)

        for err in (
            torch.OutOfMemoryError("NPU out of memory"),
            RuntimeError("NPU out of memory while allocating workspace"),
            RuntimeError("AICore execution error: 507015"),
            RuntimeError(
                "aclnnClippedSwiglu failed, error code 507015: AICore execution error\n"
                "No kernel name available"
            ),
            RuntimeError("stream not found"),
            RuntimeError("aclnnClippedSwiglu: stream not found"),
            RuntimeError("Could not run aclnnClippedSwiglu: stream not found"),
            RuntimeError(
                "call aclnnClippedSwiglu failed, error code is 507035\n"
                "No kernel found for task"
            ),
            RuntimeError("aclnnClippedSwiglu failed, error code 161001"),
            RuntimeError(
                "call aclnnGroupedMatmul failed, error code is 161002\n"
                "unsupported input shape"
            ),
            NotImplementedError(
                "Could not run 'aten::empty.memory_format' with arguments from the 'PrivateUse1' backend."
            ),
            RuntimeError(
                "NPU function error: device error type 0, error code is 161001\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:1234, Device:0, RankID:0)\n"
                "unsupported input shape (2, 4, 16)"
            ),
            RuntimeError(
                "NPU function error: device error type 0, error code is 161002\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:1234, Device:0, RankID:0)\n"
                "invalid parameter"
            ),
            RuntimeError(
                "NPU function error: device error type 1, error code is 161002\n"
                "unsupported input shape (2, 4, 16)"
            ),
            RuntimeError(
                "call aclnnClippedSwiglu failed, error code is 161001\n"
                "invalid shape pointer"
            ),
            RuntimeError(
                "aclnnClippedSwiglu failed, error code 161001: input shape is nullptr"
            ),
            RuntimeError("aclnnClippedSwiglu failed, error code 161002"),
            NotImplementedError("aclnnClippedSwiglu failed, error code 161002"),
            RuntimeError(
                "aclnnClippedSwiglu failed, error code 161002: "
                "invalid parameter; input shape=(4, 16)"
            ),
            RuntimeError(
                "call aclnnClippedSwiglu failed, error code is 161002: invalid parameter\n"
                "[ERROR] DeviceID:0, Rank ID: 0\n"
                "input shape=(4, 16)"
            ),
            RuntimeError(
                "aclnnClippedSwiglu failed, error code 161002\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:1234, Device:0, RankID:0) "
                "ERR01100 OPS call acl api failed"
            ),
            RuntimeError(
                "aclnnClippedSwiglu failed: invalid param, error code 161002\n"
                "[ERROR] DeviceID:0, Rank ID: 0"
            ),
        ):
            with self.subTest(err=repr(err)):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                calls = 0

                def fail_once_then_succeed(
                    x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False
                ):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise err
                    return _ref_clipped_swiglu(
                        x.as_subclass(torch.Tensor), limit=limit
                    )

                fake_ops = SimpleNamespace(npu_clipped_swiglu=fail_once_then_succeed)
                with patch.object(torch.ops, "npu", fake_ops, create=True):
                    with self.assertRaises(type(err)) as ctx:
                        act._apply_activation(_FakeNpuTensor(raw))
                    self.assertIs(ctx.exception, err)
                    self.assertNotIn((0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT)
                    # Next normal call must still invoke the fused op.
                    out, _ = act._apply_activation(_FakeNpuTensor(raw))
                self.assertEqual(calls, 2)
                self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True)
                self.assertTrue(torch.equal(out, _ref_clipped_swiglu(raw, limit=7.0)))

    def test_shape_specific_failure_does_not_disable_cached_device_support(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, '__wrapped__', _swiglu_clamped)

        invoked_shapes = []

        def shape_strict_op(x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False):
            invoked_shapes.append(tuple(x.shape))
            if tuple(x.shape) == (4, 32):
                raise RuntimeError("aclnnClippedSwiGlu unsupported shape (4, 32)")
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        raw_ok1 = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0
        raw_bad = torch.randn((4, 32), dtype=torch.bfloat16) * 4.0
        raw_ok2 = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0
        fake_ops = SimpleNamespace(npu_clipped_swiglu=shape_strict_op)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            act = NPUSwigluWithLimit(limit=7.0)
            # Step 1: (4, 16) succeeds and marks (device=0, bf16) supported.
            out1, _ = act._apply_activation(_FakeNpuTensor(raw_ok1))
            self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True)
            # Step 2: (4, 32) via ViT fails -> falls back for this call only.
            out2 = swiglu_clamped(_FakeNpuTensor(raw_bad), 7.0)
            self.assertIs(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True)
            # Step 3: (4, 16) still dispatches to fused op (not poisoned by step 2).
            out3, _ = act._apply_activation(_FakeNpuTensor(raw_ok2))

        self.assertEqual(invoked_shapes, [(4, 16), (4, 32), (4, 16)])
        self.assertTrue(torch.equal(out1, _ref_clipped_swiglu(raw_ok1, limit=7.0)))
        self.assertTrue(
            torch.equal(out2.as_subclass(torch.Tensor), _ref_vit_swiglu_clamped(raw_bad, 7.0))
        )
        self.assertTrue(torch.equal(out3, _ref_clipped_swiglu(raw_ok2, limit=7.0)))

    def test_cold_start_shape_failure_does_not_poison_subsequent_supported_shape(self):
        raw_bad = torch.randn((4, 32), dtype=torch.bfloat16) * 4.0
        raw_ok = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0

        for shape_err in (
            RuntimeError("aclnnClippedSwiGlu unsupported shape"),
            NotImplementedError("unsupported shape"),
            RuntimeError("aclnnClippedSwiGlu dim out of range, error code 161002"),
            RuntimeError(
                "aclnnClippedSwiGlu failed, error code 161002: unsupported rank 4\n"
                "[ERROR] PID:1234, Device:0, RankID:0"
            ),
            RuntimeError(
                "call aclnnClippedSwiGlu failed, error code is 161002: "
                "unsupported input shape (4, 32)"
            ),
            RuntimeError(
                "call aclnnClippedSwiGlu failed, error code is 161002: "
                "input shape (4, 32) is not supported"
            ),
            RuntimeError(
                "call aclnnClippedSwiglu failed, error code is 161002: "
                "input shape=(4, 32) is not supported"
            ),
            RuntimeError(
                "call aclnnClippedSwiglu failed, error code is 161002\n"
                "ACLNN_ERR_PARAM_INVALID: unsupported input shape"
            ),
            RuntimeError(
                "NPU function error: device error type 0, error code is 161002\n"
                "[ERROR] 2026-12-09-17:00:00 (PID:1234, Device:0, RankID:0)\n"
                "call aclnnClippedSwiglu failed: unsupported input shape (4, 32)"
            ),
        ):
            with self.subTest(shape_err=repr(shape_err)):
                _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                invoked_shapes = []

                def shape_strict_op(
                    x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False
                ):
                    invoked_shapes.append(tuple(x.shape))
                    if tuple(x.shape) in ((4, 32), (1, 2)):
                        raise shape_err
                    return _ref_clipped_swiglu(
                        x.as_subclass(torch.Tensor), limit=limit
                    )

                fake_ops = SimpleNamespace(npu_clipped_swiglu=shape_strict_op)
                with patch.object(torch.ops, "npu", fake_ops, create=True):
                    act = NPUSwigluWithLimit(limit=7.0)
                    out_bad, _ = act._apply_activation(_FakeNpuTensor(raw_bad))
                    self.assertNotIn((0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT)
                    out_ok, _ = act._apply_activation(_FakeNpuTensor(raw_ok))
                    self.assertIs(
                        _NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True
                    )

                self.assertEqual(invoked_shapes, [(4, 32), (4, 16)])
                self.assertTrue(
                    torch.equal(out_bad, _ref_clipped_swiglu(raw_bad, limit=7.0))
                )
                self.assertTrue(
                    torch.equal(out_ok, _ref_clipped_swiglu(raw_ok, limit=7.0))
                )

    def test_3d_not_implemented_error_falls_back_single_call_across_moe_and_vit(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)

        raw_3d = torch.randn((2, 4, 16), dtype=torch.bfloat16) * 4.0
        raw_2d = torch.randn((4, 16), dtype=torch.bfloat16) * 4.0

        for err_3d in (
            NotImplementedError("npu_clipped_swiglu is not implemented for 3D inputs"),
            NotImplementedError(
                "npu_clipped_swiglu is not implemented for NPU tensors with rank > 2"
            ),
            NotImplementedError("No kernel found for shape (2, 4, 16)"),
            NotImplementedError(),
        ):
            for order in (
                "moe_3d_then_vit_2d",
                "vit_3d_then_moe_2d",
                "moe_2d_then_3d_then_2d",
            ):
                with self.subTest(err_3d=repr(err_3d), order=order):
                    _NPU_CLIPPED_SWIGLU_SUPPORT.clear()
                    invoked_shapes = []

                    def only_2d_op(
                        x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False
                    ):
                        invoked_shapes.append(tuple(x.shape))
                        if x.ndim == 3:
                            raise err_3d
                        return _ref_clipped_swiglu(
                            x.as_subclass(torch.Tensor), limit=limit
                        )

                    fake_ops = SimpleNamespace(npu_clipped_swiglu=only_2d_op)
                    act = NPUSwigluWithLimit(limit=7.0)
                    with patch.object(torch.ops, "npu", fake_ops, create=True):
                        if order == "moe_3d_then_vit_2d":
                            out_3d, _ = act._apply_activation(_FakeNpuTensor(raw_3d))
                            self.assertNotIn(
                                (0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT
                            )
                            out_2d = swiglu_clamped(_FakeNpuTensor(raw_2d), 7.0)
                            self.assertEqual(invoked_shapes, [(2, 4, 16), (4, 16)])
                            self.assertTrue(
                                torch.equal(
                                    out_3d, _ref_clipped_swiglu(raw_3d, limit=7.0)
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    out_2d.as_subclass(torch.Tensor),
                                    _ref_clipped_swiglu(raw_2d, limit=7.0),
                                )
                            )
                        elif order == "vit_3d_then_moe_2d":
                            out_3d = swiglu_clamped(_FakeNpuTensor(raw_3d), 7.0)
                            self.assertNotIn(
                                (0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT
                            )
                            out_2d, _ = act._apply_activation(_FakeNpuTensor(raw_2d))
                            self.assertEqual(invoked_shapes, [(2, 4, 16), (4, 16)])
                            self.assertTrue(
                                torch.equal(
                                    out_3d.as_subclass(torch.Tensor),
                                    _ref_vit_swiglu_clamped(raw_3d, 7.0),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    out_2d, _ref_clipped_swiglu(raw_2d, limit=7.0)
                                )
                            )
                        else:
                            out_2d_a, _ = act._apply_activation(_FakeNpuTensor(raw_2d))
                            self.assertIs(
                                _NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)),
                                True,
                            )
                            out_3d = swiglu_clamped(_FakeNpuTensor(raw_3d), 7.0)
                            self.assertIs(
                                _NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)),
                                True,
                            )
                            out_2d_b, _ = act._apply_activation(_FakeNpuTensor(raw_2d))
                            self.assertEqual(
                                invoked_shapes, [(4, 16), (2, 4, 16), (4, 16)]
                            )
                            self.assertTrue(
                                torch.equal(
                                    out_2d_a, _ref_clipped_swiglu(raw_2d, limit=7.0)
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    out_3d.as_subclass(torch.Tensor),
                                    _ref_vit_swiglu_clamped(raw_3d, 7.0),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    out_2d_b, _ref_clipped_swiglu(raw_2d, limit=7.0)
                                )
                            )

                    self.assertIs(
                        _NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), True
                    )

    def test_noncontiguous_layout_error_falls_back_without_disabling_op(self):
        def layout_strict_op(x, *, alpha=1.0, limit=7.0, bias=0.0, interleaved=False):
            if not x.is_contiguous():
                raise RuntimeError("non-contiguous layout not supported")
            return _ref_clipped_swiglu(x.as_subclass(torch.Tensor), limit=limit)

        raw_noncontig = torch.randn((16, 4), dtype=torch.bfloat16).t()
        self.assertFalse(raw_noncontig.is_contiguous())
        raw_contig = raw_noncontig.contiguous()
        fake_ops = SimpleNamespace(npu_clipped_swiglu=layout_strict_op)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            act = NPUSwigluWithLimit(limit=7.0)
            out_nc, _ = act._apply_activation(_FakeNpuTensor(raw_noncontig))
            # Contiguous call should still use the fused op (not permanently disabled).
            self.assertNotEqual(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)), False)
            out_c, _ = act._apply_activation(_FakeNpuTensor(raw_contig))
            self.assertTrue(_NPU_CLIPPED_SWIGLU_SUPPORT.get((0, torch.bfloat16)))

        self.assertTrue(torch.equal(out_nc, _ref_clipped_swiglu(raw_noncontig, limit=7.0)))
        self.assertTrue(torch.equal(out_c, _ref_clipped_swiglu(raw_contig, limit=7.0)))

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
                    is_gated=True,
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

    def test_ascend_runner_unquant_without_positive_limit_keeps_default_path(self):
        import sglang.srt.layers.quantization.unquant  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        unquant_kernel = object.__new__(NPUUnquantMoEMethod)
        layer = SimpleNamespace(w2_kernel=unquant_kernel, w13_kernel=unquant_kernel)
        no_a2a = SimpleNamespace(is_deepep=lambda: False, is_ascend_ops=lambda: False)

        for swiglu_limit in (None, 0.0):
            with self.subTest(swiglu_limit=swiglu_limit):
                cfg = SimpleNamespace(
                    layer=layer,
                    activation="silu",
                    is_gated=True,
                    swiglu_limit=swiglu_limit,
                    gemm1_alpha=None,
                    gemm1_clamp_limit=None,
                    use_tp_all_gather_activation=False,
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
                        return_value=no_a2a,
                    ),
                ):
                    runner = AscendRunnerCore(cfg)

                self.assertIsInstance(runner.activation, NPUSwiglu)
                self.assertNotIsInstance(runner.activation, NPUSwigluWithLimit)

    def test_ascend_runner_special_activation_params_take_priority(self):
        import sglang.srt.layers.quantization.unquant  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUUnquantMoEMethod,
        )

        unquant_kernel = object.__new__(NPUUnquantMoEMethod)
        layer = SimpleNamespace(w2_kernel=unquant_kernel, w13_kernel=unquant_kernel)
        cfg = SimpleNamespace(
            layer=layer,
            activation="silu",
            is_gated=True,
            swiglu_limit=10.0,
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            use_tp_all_gather_activation=False,
        )
        deepep_backend = SimpleNamespace(
            is_deepep=lambda: True, is_ascend_ops=lambda: False
        )
        no_a2a_backend = SimpleNamespace(
            is_deepep=lambda: False, is_ascend_ops=lambda: False
        )
        fake_act_mod = SimpleNamespace(
            swiglu_oai_quant=lambda *a, **kw: None,
            swiglu_oai=lambda *a, **kw: None,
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
            patch.dict(
                "sys.modules",
                {"sgl_kernel_npu.operators.activation": fake_act_mod},
            ),
        ):
            with patch(
                "sglang.srt.layers.moe.moe_runner.ascend.get_moe_a2a_backend",
                return_value=deepep_backend,
            ):
                runner_deepep = AscendRunnerCore(cfg)
            self.assertIsInstance(runner_deepep.activation, NPUSwigluDeepEPKernel)
            self.assertEqual(runner_deepep.activation.alpha, 1.702)
            self.assertEqual(runner_deepep.activation.limit, 7.0)

            with patch(
                "sglang.srt.layers.moe.moe_runner.ascend.get_moe_a2a_backend",
                return_value=no_a2a_backend,
            ):
                runner_no_a2a = AscendRunnerCore(cfg)
            self.assertIsInstance(runner_no_a2a.activation, NPUSwigluStepAndMul)
            self.assertEqual(runner_no_a2a.activation._clamp_limit, 7.0)

    def test_ascend_runner_block_fp8_selects_clipped_swiglu_with_fallback(self):
        from sglang.srt.hardware_backend.npu.quantization.block_fp8_moe import (
            _NPUBlockFp8MoEKernel,
        )

        block_fp8_kernel = object.__new__(_NPUBlockFp8MoEKernel)
        layer = SimpleNamespace(w2_kernel=block_fp8_kernel, w13_kernel=block_fp8_kernel)
        cfg = SimpleNamespace(
            layer=layer,
            activation="silu",
            is_gated=True,
            swiglu_limit=7.0,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            use_tp_all_gather_activation=False,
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

        self.assertIsInstance(runner.activation, NPUSwigluWithLimit)
        self.assertEqual(runner.activation.limit, 7.0)

        # Verify Block-FP8 activation falls back cleanly if fused op is unsupported.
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

    def test_glm5_vit_swiglu_clamped_npu_dispatch(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, '__wrapped__', _swiglu_clamped)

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

    def test_glm5_vit_nonpositive_limit_skips_fused_op(self):
        from sglang.srt.models.glm5_next import swiglu_clamped as _swiglu_clamped
        swiglu_clamped = getattr(_swiglu_clamped, "__wrapped__", _swiglu_clamped)

        call_count = 0

        def counting_clipped_swiglu(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise AssertionError("Non-positive limit must not invoke fused op")

        raw = torch.randn((4, 16), dtype=torch.bfloat16) * 5.0
        fake_ops = SimpleNamespace(npu_clipped_swiglu=counting_clipped_swiglu)

        with patch.object(torch.ops, "npu", fake_ops, create=True):
            for bad_limit in (0.0, -1.0, float("nan"), float("inf")):
                out = swiglu_clamped(_FakeNpuTensor(raw), bad_limit)
                if bad_limit == 0.0:
                    self.assertTrue(
                        torch.equal(
                            out.as_subclass(torch.Tensor),
                            _ref_vit_swiglu_clamped(raw, 0.0),
                        )
                    )

        self.assertEqual(call_count, 0)
        self.assertNotIn((0, torch.bfloat16), _NPU_CLIPPED_SWIGLU_SUPPORT)


if __name__ == "__main__":
    unittest.main()

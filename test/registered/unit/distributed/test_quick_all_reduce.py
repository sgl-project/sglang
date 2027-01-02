"""Unit tests for srt/distributed/device_communicators/quick_all_reduce.py"""

import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce_ops as ops
from sglang.srt.distributed.device_communicators.quick_all_reduce import (
    MB,
    QuickAllReduce,
    QuickReduceRegime,
)
from sglang.srt.environ import envs
from sglang.srt.utils import print_warning_once, temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_QR_MODULE = "sglang.srt.distributed.device_communicators.quick_all_reduce"
_AITER_QR_MODULE = "aiter.dist.device_communicators.quick_all_reduce"
_AITER_ENV = (
    "AITER_QUICK_REDUCE_QUANTIZATION",
    "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16",
    "AITER_QUICK_REDUCE_MAX_SIZE_BYTES_MB",
    "AITER_FLY_AR",
)


class _FakeAiterQuickAllReduce:
    """Stands in for aiter's QuickAllReduce dispatcher."""

    disabled = False
    uses_fly_ar = True

    def __init__(self, group=None, device=None):
        self.env_at_init = {key: os.environ.get(key) for key in _AITER_ENV}
        self.qr_max_size = 1024 * MB
        self.accepts = True
        self.calls = 0
        self.closed = False

    def should_quick_allreduce(self, inp):
        return self.accepts

    def quick_all_reduce(self, inp, *, out=None):
        self.calls += 1
        if out is None:
            out = torch.empty_like(inp)
        out.copy_(inp)
        return out

    def close(self):
        self.closed = True


class _DisabledAiterQuickAllReduce(_FakeAiterQuickAllReduce):
    disabled = True


class _FusingAiterQuickAllReduce(_FakeAiterQuickAllReduce):
    """A dispatcher with aiter#5670's fused all-reduce + add + RMSNorm."""

    def __init__(self, group=None, device=None):
        super().__init__(group, device)
        self.fuses = True
        self.fused_calls = 0

    def should_fly_allreduce_rmsnorm(self, inp, residual, weight):
        return self.fuses

    def fly_allreduce_rmsnorm(self, inp, residual, weight, eps):
        self.fused_calls += 1
        added = inp + residual
        return added * weight, added


def _aiter_module(cls=None) -> types.ModuleType:
    module = types.ModuleType(_AITER_QR_MODULE)
    if cls is not None:
        module.QuickAllReduce = cls
    return module


def _new_quick_reduce() -> QuickAllReduce:
    # Without a supported ROCm arch the constructor returns before it reads the group.
    with patch(f"{_QR_MODULE}.qr_rocm_arch_available", return_value=False):
        return QuickAllReduce(group=None, device="cpu")


def _make_dispatcher_quick_reduce(
    dispatcher: _FakeAiterQuickAllReduce,
) -> QuickAllReduce:
    quick_reduce = _new_quick_reduce()
    quick_reduce.disabled = False
    quick_reduce._flydsl_int4 = dispatcher
    quick_reduce.world_size = 4
    quick_reduce.qr_quant_level = QuickReduceRegime.INT4
    quick_reduce.use_fp16_kernels = 1
    quick_reduce.qr_max_size = 2048 * MB
    return quick_reduce


def _make_uninitialized_quick_reduce() -> QuickAllReduce:
    quick_reduce = _new_quick_reduce()
    quick_reduce.disabled = True
    quick_reduce._flydsl_int4 = None
    quick_reduce.group = None
    quick_reduce.device = torch.device("cpu")
    quick_reduce.rank = 0
    quick_reduce.world_size = 4
    quick_reduce.qr_quant_level = QuickReduceRegime.INT4
    quick_reduce.use_fp16_kernels = 1
    return quick_reduce


_IMPORT_ONCE_AITER_QR_SOURCE = """
import os

# Like aiter, read the codec once at import and again when a dispatcher is built.
_CODEC_AT_IMPORT = os.environ.get("AITER_QUICK_REDUCE_QUANTIZATION")


class QuickAllReduce:
    def __init__(self, group=None, device=None):
        self.disabled = _CODEC_AT_IMPORT is None or (
            os.environ.get("AITER_QUICK_REDUCE_QUANTIZATION") is None
        )
        self.qr_max_size = 1024 * 1024 * 1024

    def close(self):
        pass
"""


class TestQuickAllReduceAiterDispatcher(CustomTestCase):
    def test_sglang_size_window_applies_before_the_dispatcher(self):
        """SGLang's INT4 size window still gates; aiter decides inside it."""
        numel = MB  # 2 MiB of 16-bit data, the INT4 minimum size at TP4
        dispatcher = _FakeAiterQuickAllReduce()
        quick_reduce = _make_dispatcher_quick_reduce(dispatcher)

        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                self.assertTrue(
                    quick_reduce.should_quick_allreduce(torch.empty(numel, dtype=dtype))
                )
        self.assertFalse(
            quick_reduce.should_quick_allreduce(
                torch.empty(numel // 2, dtype=torch.bfloat16)
            )
        )
        dispatcher.accepts = False
        self.assertFalse(
            quick_reduce.should_quick_allreduce(
                torch.empty(numel, dtype=torch.bfloat16)
            )
        )

    def test_quick_all_reduce_goes_through_the_dispatcher(self):
        dispatcher = _FakeAiterQuickAllReduce()
        quick_reduce = _make_dispatcher_quick_reduce(dispatcher)

        inp = torch.ones(MB, dtype=torch.bfloat16)
        out = quick_reduce.quick_all_reduce(inp)

        self.assertEqual(dispatcher.calls, 1)
        self.assertTrue(torch.equal(out, inp))

    def test_init_sets_aiter_env_only_while_building_the_dispatcher(self):
        """AITER_FLY_AR also switches aiter's custom all-reduce, so it must not leak."""
        quick_reduce = _make_uninitialized_quick_reduce()
        with (
            temp_set_env(**{key: None for key in _AITER_ENV}),
            patch.dict(
                sys.modules, {_AITER_QR_MODULE: _aiter_module(_FakeAiterQuickAllReduce)}
            ),
            self.assertLogs(level="INFO") as logs,
        ):
            self.assertTrue(quick_reduce._init_flydsl_int4(512 * MB))
            leaked = {key: os.environ.get(key) for key in _AITER_ENV}

        self.assertEqual(
            quick_reduce._flydsl_int4.env_at_init,
            {
                "AITER_QUICK_REDUCE_QUANTIZATION": "INT4",
                "AITER_QUICK_REDUCE_CAST_BF16_TO_FP16": "1",
                "AITER_QUICK_REDUCE_MAX_SIZE_BYTES_MB": "512",
                "AITER_FLY_AR": "1",
            },
        )
        self.assertEqual(leaked, {key: None for key in _AITER_ENV})
        self.assertEqual(quick_reduce.qr_max_size, 1024 * MB)
        self.assertFalse(quick_reduce.disabled)
        self.assertIn("QuickAllReduce dispatcher", "\n".join(logs.output))

    def test_init_logs_whether_flydsl_or_hip_serves(self):
        """The switch alone does not mean FlyDSL runs: aiter can build its HIP kernel only.
        The public flag decides; older aiter only has a private field."""
        for attrs, level, text in (
            ({"uses_fly_ar": True}, "INFO", "uses aiter's FlyDSL kernels"),
            ({"uses_fly_ar": False, "_fly_ar": object()}, "WARNING", "HIP INT4 kernel"),
            ({"uses_fly_ar": None, "_fly_ar": object()}, "INFO", "FlyDSL kernels"),
            ({"uses_fly_ar": None, "_fly_policy": object()}, "INFO", "FlyDSL kernels"),
            ({"uses_fly_ar": None}, "WARNING", "uses aiter's HIP INT4 kernel"),
        ):
            with self.subTest(attrs=attrs):
                dispatcher_cls = type("Dispatcher", (_FakeAiterQuickAllReduce,), attrs)
                quick_reduce = _make_uninitialized_quick_reduce()
                with (
                    patch.dict(
                        sys.modules, {_AITER_QR_MODULE: _aiter_module(dispatcher_cls)}
                    ),
                    self.assertLogs(level="INFO") as logs,
                ):
                    self.assertTrue(quick_reduce._init_flydsl_int4(0))
                lines = [r.getMessage() for r in logs.records if r.levelname == level]
                self.assertTrue(any(text in line for line in lines), logs.output)

    def test_missing_dispatcher_fails_at_init(self):
        """Opting in with an aiter that has no dispatcher fails loudly instead of using the HIP kernel."""
        quick_reduce = _make_uninitialized_quick_reduce()
        with (
            patch.dict(sys.modules, {_AITER_QR_MODULE: _aiter_module()}),
            envs.SGLANG_USE_AITER_FLYDSL_QUICK_REDUCE.override(True),
            temp_set_env(ROCM_QUICK_REDUCE_QUANTIZATION="INT4"),
            patch(f"{_QR_MODULE}.is_gfx95_supported", return_value=True),
            patch.object(ops, "init_custom_qr", create=True) as init_custom_qr,
        ):
            with self.assertRaises(ImportError):
                quick_reduce.init_quick_all_reduce()
            init_custom_qr.assert_not_called()
        self.assertIsNone(quick_reduce._flydsl_int4)
        self.assertTrue(quick_reduce.disabled)
        self.assertEqual(
            {key: os.environ.get(key) for key in _AITER_ENV},
            {key: None for key in _AITER_ENV},
        )

    def test_disabled_dispatcher_falls_back_to_hip(self):
        print_warning_once.cache_clear()
        quick_reduce = _make_uninitialized_quick_reduce()
        with (
            patch.dict(
                sys.modules,
                {_AITER_QR_MODULE: _aiter_module(_DisabledAiterQuickAllReduce)},
            ),
            self.assertLogs(level="WARNING") as logs,
        ):
            self.assertFalse(quick_reduce._init_flydsl_int4(0))
        self.assertIsNone(quick_reduce._flydsl_int4)
        self.assertIn("dispatcher is disabled", "\n".join(logs.output))

    def test_second_group_builds_its_dispatcher_after_aiter_is_imported(self):
        """aiter reads its codec at import, so a later group must still find it set."""
        with tempfile.TemporaryDirectory() as root:
            package_dir = os.path.join(root, *_AITER_QR_MODULE.split(".")[:-1])
            os.makedirs(package_dir)
            for depth in range(1, 4):
                package = os.path.join(root, *_AITER_QR_MODULE.split(".")[:depth])
                open(os.path.join(package, "__init__.py"), "w").close()
            with open(os.path.join(package_dir, "quick_all_reduce.py"), "w") as f:
                f.write(_IMPORT_ONCE_AITER_QR_SOURCE)

            with (
                temp_set_env(**{key: None for key in _AITER_ENV}),
                patch.dict(sys.modules),
                patch.object(sys, "path", [root, *sys.path]),
            ):
                for name in [n for n in sys.modules if n.split(".")[0] == "aiter"]:
                    del sys.modules[name]
                for group in ("tp", "attention_tp"):
                    with self.subTest(group=group):
                        quick_reduce = _make_uninitialized_quick_reduce()
                        self.assertTrue(quick_reduce._init_flydsl_int4(0))
                        self.assertEqual(
                            {key: os.environ.get(key) for key in _AITER_ENV},
                            {key: None for key in _AITER_ENV},
                        )

    def test_close_releases_the_dispatcher(self):
        dispatcher = _FakeAiterQuickAllReduce()
        quick_reduce = _make_dispatcher_quick_reduce(dispatcher)

        quick_reduce.close()

        self.assertTrue(dispatcher.closed)
        self.assertIsNone(quick_reduce._flydsl_int4)
        self.assertTrue(quick_reduce.disabled)


class TestQuickAllReduceHipFallback(CustomTestCase):
    def test_disabled_dispatcher_serves_int4_from_the_hip_kernel(self):
        """INT4 with no usable dispatcher still runs QuickReduce, on the HIP kernel."""
        quick_reduce = _make_uninitialized_quick_reduce()
        with (
            patch.dict(
                sys.modules,
                {_AITER_QR_MODULE: _aiter_module(_DisabledAiterQuickAllReduce)},
            ),
            envs.SGLANG_USE_AITER_FLYDSL_QUICK_REDUCE.override(True),
            temp_set_env(ROCM_QUICK_REDUCE_QUANTIZATION="INT4"),
            patch(f"{_QR_MODULE}.is_gfx95_supported", return_value=True),
            patch.object(ops, "init_custom_qr", create=True, return_value=1) as init,
            patch.object(ops, "qr_max_size", create=True, return_value=2048 * MB),
            patch.object(ops, "qr_supports", create=True, return_value=True),
            patch.object(QuickAllReduce, "create_shared_buffer"),
        ):
            quick_reduce.init_quick_all_reduce()

            init.assert_called_once()
            self.assertIsNone(quick_reduce._flydsl_int4)
            self.assertFalse(quick_reduce.disabled)
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(dtype=dtype):
                    self.assertTrue(
                        quick_reduce.should_quick_allreduce(
                            torch.empty(MB, dtype=dtype)
                        )
                    )
        quick_reduce._ptr = 0  # nothing to destroy

    def test_dtype_check_is_for_the_hip_kernel_only(self):
        """The JIT build reduces bf16 only; the dispatcher path does not ask it."""
        hip_quick_reduce = _make_dispatcher_quick_reduce(_FakeAiterQuickAllReduce())
        hip_quick_reduce._flydsl_int4 = None
        hip_quick_reduce._ptr = 1
        fp16 = torch.empty(MB, dtype=torch.float16)
        with patch.object(ops, "qr_supports", create=True, return_value=False):
            self.assertFalse(hip_quick_reduce.should_quick_allreduce(fp16))

            dispatcher_quick_reduce = _make_dispatcher_quick_reduce(
                _FakeAiterQuickAllReduce()
            )
            self.assertTrue(dispatcher_quick_reduce.should_quick_allreduce(fp16))
        hip_quick_reduce._ptr = 0  # nothing to destroy


class TestQuickAllReduceFusedRMSNorm(CustomTestCase):
    def test_fusion_needs_the_dispatchers_fused_kernel(self):
        inp = torch.empty(MB, dtype=torch.bfloat16)
        plain = _make_dispatcher_quick_reduce(_FakeAiterQuickAllReduce())
        self.assertEqual(plain.fused_rmsnorm_max_size(), 0)
        self.assertFalse(plain.should_fused_allreduce_rmsnorm(inp, inp, inp[:8]))

        fusing = _make_dispatcher_quick_reduce(_FusingAiterQuickAllReduce())
        self.assertEqual(fusing.fused_rmsnorm_max_size(), 2048 * MB)
        self.assertTrue(fusing.should_fused_allreduce_rmsnorm(inp, inp, inp[:8]))

    def test_fusion_stays_inside_the_quick_reduce_window(self):
        """Below the INT4 minimum, or when aiter declines, the call is not fused."""
        dispatcher = _FusingAiterQuickAllReduce()
        quick_reduce = _make_dispatcher_quick_reduce(dispatcher)
        small = torch.empty(MB // 2, dtype=torch.bfloat16)
        inp = torch.empty(MB, dtype=torch.bfloat16)

        self.assertFalse(
            quick_reduce.should_fused_allreduce_rmsnorm(small, small, small)
        )
        dispatcher.fuses = False
        self.assertFalse(quick_reduce.should_fused_allreduce_rmsnorm(inp, inp, inp))
        dispatcher.fuses = True
        dispatcher.accepts = False
        self.assertFalse(quick_reduce.should_fused_allreduce_rmsnorm(inp, inp, inp))

    def test_fused_call_goes_through_the_dispatcher(self):
        dispatcher = _FusingAiterQuickAllReduce()
        quick_reduce = _make_dispatcher_quick_reduce(dispatcher)
        inp = torch.ones(MB, dtype=torch.bfloat16)
        residual = torch.full_like(inp, 2.0)

        normed, added = quick_reduce.fused_allreduce_rmsnorm(
            inp, residual, torch.full_like(inp, 0.5), 1e-6
        )

        self.assertEqual(dispatcher.fused_calls, 1)
        self.assertTrue(torch.equal(added, torch.full_like(inp, 3.0)))
        self.assertTrue(torch.equal(normed, torch.full_like(inp, 1.5)))


if __name__ == "__main__":
    unittest.main()

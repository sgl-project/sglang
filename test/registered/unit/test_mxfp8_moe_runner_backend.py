"""Check the MoE backend quantization constraints and the SAIL A2A admission
boundary."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import contextlib
import sys
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.mega_moe_hook import check_mega_moe_compat
from sglang.srt.arg_groups.model_override_base import ResolvedView, resolved_view
from sglang.srt.arg_groups.overrides import (
    _a2a_backend_overrides,
    _moe_runner_backend_quant_constraints,
    declare_resolution,
)
from sglang.srt.arg_groups.platform_hook import handle_sail_backends
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.test.test_utils import CustomTestCase


@contextlib.contextmanager
def _platform(*, is_hip: bool, is_gfx95: bool = False):
    """gfx95 is read straight from utils.device, not through the platform
    probes, so it is patched where overrides.py imported it."""
    with override_platform(is_hip=is_hip, is_npu=False):
        with patch(
            "sglang.srt.arg_groups.overrides.is_gfx95_supported",
            return_value=is_gfx95,
        ):
            yield


def _resolve(backend: str, quantization: str = "mxfp8") -> str:
    """Run the pass and return the backend it resolves to. The pass declares
    only what it changes, so an empty declaration means the request survived.

    moe_a2a_backend is "none" throughout: the pass reads it to pick the default
    (flashinfer_megamoe a2a forces a matching runner), and that interaction is
    out of scope here.
    """
    view = ResolvedView(
        SimpleNamespace(
            moe_runner_backend=backend,
            quantization=quantization,
            moe_a2a_backend="none",
        )
    )
    declared = _moe_runner_backend_quant_constraints(view)
    return declared.get("moe_runner_backend", backend)


class TestMxfp8MoeRunnerBackend(CustomTestCase):
    def test_rocm_honors_explicit_triton(self):
        # triton is the only mxfp8 runner ROCm can use: every other entry in
        # MXFP8_MOE_RUNNER_BACKEND_CHOICES is CUDA-only, and flashinfer_trtllm's
        # MoE apply path imports flashinfer, which is absent on ROCm.
        for is_gfx95 in (True, False):
            with self.subTest(is_gfx95=is_gfx95):
                with _platform(is_hip=True, is_gfx95=is_gfx95):
                    self.assertEqual(_resolve("triton"), "triton")

    def test_cuda_still_rejects_triton(self):
        with _platform(is_hip=False):
            self.assertEqual(_resolve("triton"), "flashinfer_trtllm")

    def test_auto_default_is_unchanged(self):
        # The fix widens `allowed`, not the default: "auto" must resolve exactly
        # as it did before on every platform.
        cases = (
            (dict(is_hip=True, is_gfx95=True), "triton"),
            (dict(is_hip=True, is_gfx95=False), "flashinfer_trtllm"),
            (dict(is_hip=False, is_gfx95=False), "flashinfer_trtllm"),
        )
        for facts, expected in cases:
            with self.subTest(**facts):
                with _platform(**facts):
                    self.assertEqual(_resolve("auto"), expected)

    def test_unsupported_backend_is_still_overridden(self):
        # The widened `allowed` must not turn the gate into a pass-through: a
        # name outside MXFP8_MOE_RUNNER_BACKEND_CHOICES still falls to the
        # platform default.
        with _platform(is_hip=True, is_gfx95=False):
            self.assertEqual(_resolve("marlin"), "flashinfer_trtllm")

    def test_non_mxfp8_quantization_is_untouched(self):
        with _platform(is_hip=True, is_gfx95=False):
            self.assertEqual(_resolve("triton", quantization="fp8"), "triton")


class TestSailMoeA2aBackend(CustomTestCase):
    """Preserve MegaMoE in the platform hook; validate SAIL SM and precision APIs."""

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        # Isolate switches modified by the hook and MegaMoE precision opt-ins.
        stack.enter_context(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.override(2))
        for var in (
            envs.SGLANG_SAIL_DEEPGEMM_DENSE,
            envs.SGLANG_SAIL_DEEPGEMM_MOE,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16,
            envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA,
        ):
            stack.enter_context(var.override(False))

    @staticmethod
    def _run_hook(backend, waterfill=False):
        args = SimpleNamespace(
            moe_a2a_backend=backend,
            moe_runner_backend="auto",
            enable_waterfill=waterfill,
        )
        declared = _a2a_backend_overrides(ResolvedView(args))
        if declared:
            declare_resolution(args, "_a2a_backend_overrides", **declared)
        # The hook only reads MLA afterwards to tweak prefill CUDA graphs, which
        # needs a real checkpoint; that branch is not under test here.
        with patch(
            "sglang.srt.arg_groups.platform_hook.use_mla_backend",
            return_value=False,
        ):
            handle_sail_backends(args)
        return args

    def test_mega_moe_reserved_sms_default_and_explicit_override(self):
        """Only SAIL startup supplies an unset reserve; explicit budgets win."""
        reserved_sms = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS
        for is_sail in (False, True):
            for explicit in (None, 0, 8):
                with (
                    self.subTest(is_sail=is_sail, explicit=explicit),
                    override_platform(is_sail=is_sail),
                    reserved_sms.override(2 if explicit is None else explicit),
                ):
                    if explicit is None:
                        reserved_sms.clear()
                        self.assertEqual(reserved_sms.get(), 2)
                    expected = (
                        explicit if explicit is not None else (0 if is_sail else 2)
                    )
                    for _ in range(2):
                        self._run_hook("megamoe")
                        self.assertEqual(reserved_sms.get(), expected)
                        self.assertEqual(
                            reserved_sms.is_set(), is_sail or explicit is not None
                        )

    def test_sail_preserves_megamoe_with_or_without_waterfill(self):
        with override_platform(is_sail=True):
            for waterfill in (False, True):
                with self.subTest(waterfill=waterfill):
                    args = self._run_hook("megamoe", waterfill)
                    self.assertEqual(resolved_view(args).moe_a2a_backend, "megamoe")

    def test_sail_megamoe_requires_only_selected_precision_apis(self):
        """Require selected precision APIs without depending on unselected ones."""
        from sglang.srt.hardware_backend.sail.moe.mega_moe_config import (
            validate_resolved_model,
        )

        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
            hf_quant_config={},
        )
        args = SimpleNamespace(
            moe_a2a_backend="megamoe",
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
        )
        common = ("get_symm_buffer_for_mega_moe", "mega_moe_pre_dispatch")
        for precision, compute, transform in (
            ("w4a4", "fp4_fp4_mega_moe", "transform_weights_for_mega_moe"),
            ("w4a8", "fp8_fp4_mega_moe", "transform_weights_for_w4a8_mega_moe"),
            ("w4a16", "bf16_fp4_mega_moe", "transform_weights_for_w4a16_mega_moe"),
        ):
            vendor = ModuleType("deep_gemm")
            for name in (*common, compute, transform):
                setattr(vendor, name, lambda *a, **kw: None)
            with (
                self.subTest(precision=precision),
                override_platform(is_sail=True, device_sm=89),
                patch.dict(sys.modules, {"deep_gemm": vendor}),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(precision == "w4a8"),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(precision == "w4a16"),
            ):
                check_mega_moe_compat(args)
                self.assertEqual(
                    validate_resolved_model(args, model_config), (False, False)
                )
                for name in (*common, compute, transform):
                    with (
                        self.subTest(missing=name),
                        patch.object(vendor, name, None),
                    ):
                        if name in common:
                            with self.assertRaisesRegex(ValueError, name):
                                check_mega_moe_compat(args)
                        else:
                            check_mega_moe_compat(args)
                        with self.assertRaisesRegex(ValueError, name):
                            validate_resolved_model(args, model_config)
                with (
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(True),
                    envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(True),
                ):
                    check_mega_moe_compat(args)
                    with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                        validate_resolved_model(args, model_config)

    def test_sail_preserves_supported_backends_and_waterfill_resolution(self):
        cases = (
            ("none", False, "none"),
            ("deepep", False, "deepep"),
            ("none", True, "deepep"),
            ("deepep", True, "deepep"),
        )
        with override_platform(is_sail=True):
            for backend, waterfill, expected in cases:
                with self.subTest(backend=backend, waterfill=waterfill):
                    args = self._run_hook(backend, waterfill)
                    # The record keeps what the operator typed; the pass declares
                    # the waterfill rewrite and the hook must accept it.
                    self.assertEqual(args.moe_a2a_backend, backend)
                    self.assertEqual(resolved_view(args).moe_a2a_backend, expected)

    def test_other_platforms_keep_megamoe(self):
        with override_platform(is_sail=False):
            args = SimpleNamespace(
                moe_a2a_backend="megamoe",
                moe_runner_backend="auto",
                enable_waterfill=True,
            )
            handle_sail_backends(args)
            self.assertEqual(resolved_view(args).moe_a2a_backend, "megamoe")


if __name__ == "__main__":
    unittest.main()

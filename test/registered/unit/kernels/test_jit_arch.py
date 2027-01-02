"""SAIL's emulated SM numbers must not enable PDL, which is NVIDIA-only."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import arch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestJitPdlCapability(CustomTestCase):
    def test_hip_does_not_query_a_device_name_for_sail(self):
        with (
            patch.object(torch.version, "hip", "7.0"),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_name") as get_device_name,
        ):
            self.assertFalse(arch.is_sail_runtime.__wrapped__())
            get_device_name.assert_not_called()

    def test_pdl_platform_and_sm_boundary(self):
        # HIP/MUSA report no PDL through their own arch type, so only the SAIL
        # short-circuit and the CUDA SM boundary are exercised here.
        cases = (
            ("sail", 9, False),
            ("sail", 10, False),
            ("cuda", 8, False),
            ("cuda", 9, True),
            ("cuda", 10, True),
        )
        for platform, major, expected in cases:
            with self.subTest(platform=platform, major=major), ExitStack() as stack:
                for name in ("sail", "hip", "musa"):
                    stack.enter_context(
                        patch.object(
                            arch, f"is_{name}_runtime", return_value=platform == name
                        )
                    )
                # A local SM90+ GPU would report PDL, so the SAIL cases only pass
                # when the short-circuit wins over the capability.
                stack.enter_context(
                    patch.object(
                        arch,
                        "current_arch",
                        return_value=SimpleNamespace(supports_pdl=major >= 9),
                    )
                )
                # Bypass the process-wide static cache so every platform
                # boundary is validated independently.
                self.assertEqual(arch.is_arch_support_pdl.__wrapped__(), expected)


class TestJitTargetFlags(CustomTestCase):
    def test_sail_macro_is_restricted_to_sail(self):
        compile_arch = arch.CompileArch(8, 9, "")
        common_flags = [
            compile_arch.jit_flag,
            "-std=c++20",
            "-O3",
            "--expt-relaxed-constexpr",
        ]
        for platform in ("sail", "cuda", "hip"):
            with self.subTest(platform=platform), ExitStack() as stack:
                stack.enter_context(
                    patch.object(arch, "is_hip_runtime", return_value=platform == "hip")
                )
                stack.enter_context(
                    patch.object(
                        arch, "is_sail_runtime", return_value=platform == "sail"
                    )
                )
                stack.enter_context(
                    patch.object(
                        arch,
                        "rocm_gcn_arch_name",
                        return_value="gfx950:sramecc+:xnack-",
                    )
                )
                flags = arch.get_default_target_flags(compile_arch)
                if platform == "sail":
                    self.assertEqual(flags, [*common_flags, "-DUSE_SAIL=1"])
                elif platform == "cuda":
                    self.assertEqual(flags, common_flags)
                else:
                    self.assertIn("-DUSE_ROCM", flags)
                    self.assertNotIn("-DUSE_SAIL=1", flags)

    def test_nvcc_host_opt_level_applies_only_to_nvcc_and_validates_bounds(self):
        """nvcc_host_opt_level emits direct -O<n> only on CUDA/nvcc and never on
        HIP/MUSA/SAIL where -O0 would disable device kernel optimization."""
        compile_arch = arch.CompileArch(12, 0, "f")

        for platform in ("cuda", "hip", "musa", "sail"):
            with self.subTest(platform=platform), ExitStack() as stack:
                for name in ("hip", "musa", "sail"):
                    stack.enter_context(
                        patch.object(
                            arch, f"is_{name}_runtime", return_value=platform == name
                        )
                    )
                stack.enter_context(
                    patch.object(
                        arch,
                        "rocm_gcn_arch_name",
                        return_value="gfx950:sramecc+:xnack-",
                    )
                )

                flags_o0 = arch.get_default_target_flags(
                    compile_arch, nvcc_host_opt_level=0
                )
                if platform == "cuda":
                    self.assertIn("-O0", flags_o0)
                    self.assertNotIn("-O3", flags_o0)
                    self.assertNotIn("-Xcompiler", flags_o0)
                    self.assertEqual(
                        arch.get_default_target_flags(
                            compile_arch, nvcc_host_opt_level=3
                        ),
                        arch.get_default_target_flags(compile_arch),
                    )
                    self.assertIn(
                        "-O1",
                        arch.get_default_target_flags(
                            compile_arch, nvcc_host_opt_level=1
                        ),
                    )
                else:
                    self.assertIn("-O3", flags_o0)
                    self.assertNotIn("-O0", flags_o0)

                for bad in (-1, 4, True, False, 0.0, 1.0, "0"):
                    with self.assertRaisesRegex(
                        ValueError, "Invalid nvcc_host_opt_level"
                    ):
                        arch.get_default_target_flags(
                            compile_arch, nvcc_host_opt_level=bad
                        )


if __name__ == "__main__":
    unittest.main()

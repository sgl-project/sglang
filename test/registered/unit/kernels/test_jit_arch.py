"""SAIL's emulated SM numbers must not enable PDL, which is NVIDIA-only."""

import subprocess
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils import arch, common
from sglang.kernels.jit.utils.compile import toolchain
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


# A real MI300X lists a generic ISA after the agent's own, and a CPU agent first.
_ROCMINFO_MI300X = """
*******
Agent 1
*******
  Name:                    AMD EPYC 9575F 64-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx942
  Marketing Name:          AMD Instinct MI300X
  Device Type:             GPU
  ISA Info:
    ISA 1
      Name:                    amdgcn-amd-amdhsa--gfx942:sramecc+:xnack-
    ISA 2
      Name:                    amdgcn-amd-amdhsa--gfx9-4-generic:sramecc+:xnack-
"""


class TestRocmArchFallback(CustomTestCase):
    @contextmanager
    def _failed_device_query(self, rocminfo_results, gcn_arch_name=None):
        """PyTorch raises for the device, or reports ``gcn_arch_name`` if given."""
        if gcn_arch_name is None:
            device_query = {"side_effect": RuntimeError("HIP context is unavailable")}
        else:
            device_query = {"return_value": SimpleNamespace(gcnArchName=gcn_arch_name)}
        # Fresh, private arch caches, so neither an earlier test's target nor this
        # test's synthetic one leaks across tests.
        with (
            patch.object(common, "_ROCM_GCN_ARCH", None),
            patch.object(
                toolchain, "gpu_arch_name", toolchain.gpu_arch_name.__wrapped__
            ),
            patch.object(toolchain, "is_hip_runtime", return_value=True),
            patch.object(toolchain, "is_sail_runtime", return_value=False),
            patch.object(arch, "is_hip_runtime", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(torch.cuda, "get_device_properties", **device_query),
            patch.object(
                common.subprocess, "check_output", side_effect=rocminfo_results
            ) as rocminfo,
        ):
            yield rocminfo

    def test_rocminfo_target_sets_offload_arch_and_fp8_format(self):
        """A HIP device query that fails or names no target must not compile for
        an unknown target, or leave E4M3 behind for gfx942, whose FP8 is FNUZ."""
        for gcn_arch_name in (None, ""):
            with (
                self.subTest(gcn_arch_name=gcn_arch_name),
                self._failed_device_query(
                    [_ROCMINFO_MI300X], gcn_arch_name
                ) as rocminfo,
            ):
                self.assertIn("-DHIP_FP8_TYPE_FNUZ=1", arch.get_default_target_flags())
                # Spelled as PyTorch's gcnArchName, so both paths share one cache key.
                self.assertEqual(
                    toolchain.target_flags(), ["--offload-arch=gfx942:sramecc+:xnack-"]
                )
                self.assertEqual(rocminfo.call_count, 1)

    def test_failed_probe_raises_without_rerunning_rocminfo(self):
        """A failed probe sets no flags, and later builds raise at once instead of
        each waiting for rocminfo to time out again."""
        timeout = subprocess.TimeoutExpired("rocminfo", common._ROCMINFO_TIMEOUT_S)
        with self._failed_device_query([timeout, _ROCMINFO_MI300X]) as rocminfo:
            with self.assertRaisesRegex(RuntimeError, "rocminfo"):
                arch.get_default_target_flags()
            with self.assertRaisesRegex(RuntimeError, "rocminfo"):
                toolchain.target_flags()
            self.assertEqual(rocminfo.call_count, 1)

    def test_mixed_gpu_targets_are_rejected(self):
        """rocminfo cannot tell which GPU this process uses, so it must not pick one."""
        gfx950 = _ROCMINFO_MI300X.replace("gfx942", "gfx950")
        with self._failed_device_query([_ROCMINFO_MI300X + gfx950]):
            with self.assertRaisesRegex(RuntimeError, "gfx942.*, gfx950"):
                toolchain.gpu_arch_name()


if __name__ == "__main__":
    unittest.main()

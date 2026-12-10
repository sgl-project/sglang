"""SAIL's emulated SM numbers must not enable PDL, which is NVIDIA-only."""

import subprocess
import unittest
from contextlib import ExitStack, contextmanager
from importlib import reload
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
                        "rocm_uses_fp8_fnuz",
                        return_value=False,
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
                common, "_triton_hip_arch", side_effect=RuntimeError("no HIP driver")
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


class TestRecoveredFp8Format(CustomTestCase):
    def test_empty_torch_arch_uses_one_format_for_jit_and_readers(self):
        import triton.language as tl

        from sglang.kernels.ops.attention.dsv4 import dequant_k_cache
        from sglang.kernels.ops.attention.dsv4.triton_sparse_decode import (
            triton_mla_kernels_decode_fused as sparse_decode,
        )
        from sglang.kernels.ops.quantization import fp8_kernel

        try:
            for target, dtype, triton_dtype, expected_flag in (
                (
                    "gfx942:sramecc+:xnack-",
                    torch.float8_e4m3fnuz,
                    tl.float8e4b8,
                    "FNUZ",
                ),
                ("gfx950", torch.float8_e4m3fn, tl.float8e4nv, "E4M3"),
            ):
                with (
                    self.subTest(target=target),
                    patch.object(common, "_ROCM_GCN_ARCH", None),
                    patch.object(torch.cuda, "current_device", return_value=3),
                    patch.object(
                        torch.cuda,
                        "get_device_properties",
                        return_value=SimpleNamespace(gcnArchName=""),
                    ),
                    patch.object(
                        common, "_triton_hip_arch", return_value=target
                    ) as triton_probe,
                    patch.object(common.subprocess, "check_output") as rocminfo,
                    patch.object(arch, "is_hip_runtime", return_value=True),
                    patch.object(toolchain, "is_hip_runtime", return_value=True),
                    patch.object(fp8_kernel, "_is_hip", True),
                ):
                    self.assertIn(
                        f"-DHIP_FP8_TYPE_{expected_flag}=1",
                        arch.get_default_target_flags(),
                    )
                    self.assertEqual(toolchain.gpu_arch_name(), target)
                    reload(dequant_k_cache)
                    reload(sparse_decode)
                    self.assertEqual(dequant_k_cache.fp8_dtype, dtype)
                    self.assertEqual(sparse_decode._KV_FP8_TY, triton_dtype)
                    encoded_one = torch.tensor([1.0]).to(dtype).view(torch.uint8)
                    self.assertEqual(
                        encoded_one.view(dequant_k_cache.fp8_dtype).float().item(), 1.0
                    )
                    triton_probe.assert_called_once_with(3)
                    rocminfo.assert_not_called()
        finally:
            reload(dequant_k_cache)
            reload(sparse_decode)

    def test_target_cache_is_keyed_by_assigned_device(self):
        with (
            patch.object(common, "_ROCM_GCN_ARCH", None),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=lambda device: SimpleNamespace(
                    gcnArchName={0: "gfx950", 1: "gfx942"}[device]
                ),
            ) as probe,
        ):
            for device, expected in (
                (0, "gfx950"),
                (1, "gfx942"),
                (0, "gfx950"),
                (1, "gfx942"),
            ):
                self.assertEqual(common.rocm_gcn_arch_name(device), expected)
            self.assertEqual(probe.call_count, 2)

    def test_failed_device_does_not_poison_another_device(self):
        def device_properties(device):
            if device == 0:
                raise RuntimeError("device zero unavailable")
            return SimpleNamespace(gcnArchName="gfx942")

        with (
            patch.object(common, "_ROCM_GCN_ARCH", None),
            patch.object(
                torch.cuda, "get_device_properties", side_effect=device_properties
            ),
            patch.object(
                common,
                "_triton_hip_arch",
                side_effect=RuntimeError("HIP driver unavailable"),
            ),
            patch.object(
                common.subprocess,
                "check_output",
                side_effect=OSError("rocminfo unavailable"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "device zero unavailable"):
                common.rocm_gcn_arch_name(0)
            self.assertEqual(common.rocm_gcn_arch_name(1), "gfx942")


if __name__ == "__main__":
    unittest.main()

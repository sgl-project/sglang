"""Regression tests for environment checker backend selection."""

import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import sglang.check_env as check_env
from sglang.srt.utils.device import get_nvidia_driver_version_str
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestCheckEnvMissingVendorTool(CustomTestCase):
    def test_missing_vendor_tool_is_reported_not_raised(self):
        """The report must still be produced where the vendor's SMI tool or compiler
        is not installed, for example a CUDA torch wheel on a machine with no GPU."""
        not_available = "Not Available"
        probes = [
            (check_env.GPUEnv, "get_topology", (), {}),
            (check_env.HIPEnv, "get_topology", (), {}),
            (
                check_env.HIPEnv,
                "_get_rocm_driver_version",
                (),
                {"ROCM Driver Version": not_available},
            ),
            (check_env.NPUEnv, "get_topology", (), {}),
            (
                check_env.NPUEnv,
                "_get_ascend_driver_version",
                (),
                {"Ascend Driver Version": not_available},
            ),
            (
                check_env.NPUEnv,
                "_get_cann_info",
                ("/nonexistent-cann-home",),
                {"CANN": not_available, "BiSheng": not_available},
            ),
            (check_env.MUSAEnv, "get_topology", (), {}),
            (
                check_env.MUSAEnv,
                "_get_musa_driver_version",
                (),
                {"MUSA Driver Version": not_available},
            ),
        ]
        with (
            tempfile.TemporaryDirectory() as empty_dir,
            patch.dict(os.environ, {"PATH": empty_dir}),
            # NPUEnv() extends the module-level list in place.
            patch.object(check_env, "PACKAGE_LIST", list(check_env.PACKAGE_LIST)),
        ):
            for env_class, probe, args, expected in probes:
                with self.subTest(env=env_class.__name__, probe=probe):
                    self.assertEqual(getattr(env_class(), probe)(*args), expected)

    def test_timed_out_nvidia_smi_is_reported_not_raised(self):
        get_nvidia_driver_version_str.cache_clear()
        self.addCleanup(get_nvidia_driver_version_str.cache_clear)
        with patch(
            "subprocess.run", side_effect=subprocess.TimeoutExpired("nvidia-smi", 10)
        ) as run:
            self.assertEqual(
                check_env.GPUEnv()._get_cuda_driver_version(),
                {"CUDA Driver Version": "Not Available"},
            )
            self.assertEqual(check_env.GPUEnv().get_topology(), {})
            self.assertEqual(run.call_args.kwargs["timeout"], 10)

    def test_cuda_driver_version_without_toolkit(self):
        with (
            patch("torch.utils.cpp_extension.CUDA_HOME", None),
            patch.object(
                check_env.GPUEnv,
                "_get_cuda_driver_version",
                return_value={"CUDA Driver Version": "580.95.05"},
            ),
            patch.object(check_env.GPUEnv, "_get_nvcc_info") as nvcc,
        ):
            self.assertEqual(
                check_env.GPUEnv()._get_cuda_version_info(),
                {"CUDA_HOME": None, "CUDA Driver Version": "580.95.05"},
            )
            nvcc.assert_not_called()


if __name__ == "__main__":
    unittest.main()

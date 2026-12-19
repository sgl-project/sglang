"""CPU-only unit tests for CUDA toolkit resolution in the JIT toolchain."""

import os
import subprocess
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils.compile import toolchain
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NVCC_12_8 = (
    "nvcc: NVIDIA (R) Cuda compiler driver\n"
    "Cuda compilation tools, release 12.8, V12.8.93\n"
)
_NVCC_13_2 = (
    "nvcc: NVIDIA (R) Cuda compiler driver\n"
    "Cuda compilation tools, release 13.2, V13.2.86\n"
)


class TestJitCudaHomeResolution(CustomTestCase):
    def _run_cuda_home(self):
        return toolchain.cuda_home.__wrapped__()

    def test_explicit_cuda_home_always_wins(self):
        for env_key in ("CUDA_HOME", "CUDA_PATH"):
            with self.subTest(env_key=env_key):
                with (
                    patch.dict(os.environ, {env_key: "/custom/cuda"}, clear=True),
                    patch.object(
                        toolchain, "_pip_cuda_home", return_value="/venv/nvidia/cu13"
                    ),
                    patch.object(toolchain.subprocess, "check_output") as probe,
                ):
                    self.assertEqual(self._run_cuda_home(), "/custom/cuda")
                    probe.assert_not_called()

    def test_prefers_pip_toolkit_when_default_system_cuda_major_mismatches(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(toolchain.shutil, "which", return_value=None),
            patch.object(
                toolchain.os.path,
                "isfile",
                side_effect=lambda p: p == "/usr/local/cuda/bin/nvcc",
            ),
            patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
            patch.object(torch.version, "cuda", "13.2"),
            patch.object(
                toolchain.subprocess, "check_output", return_value=_NVCC_12_8
            ) as probe,
            self.assertLogs(toolchain.logger, level="WARNING") as logs,
        ):
            self.assertEqual(self._run_cuda_home(), pip_root)
            probe.assert_called_once_with(
                ["/usr/local/cuda/bin/nvcc", "--version"], text=True
            )
        self.assertTrue(
            any("CUDA 12.x" in msg and pip_root in msg for msg in logs.output)
        )

    def test_prefers_pip_toolkit_when_path_nvcc_major_mismatches(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                toolchain.shutil, "which", return_value="/usr/local/cuda-12.8/bin/nvcc"
            ),
            patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
            patch.object(torch.version, "cuda", "13.2"),
            patch.object(
                toolchain.subprocess, "check_output", return_value=_NVCC_12_8
            ),
        ):
            self.assertEqual(self._run_cuda_home(), pip_root)

    def test_keeps_system_toolkit_when_major_matches(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(toolchain.shutil, "which", return_value=None),
            patch.object(
                toolchain.os.path,
                "isfile",
                side_effect=lambda p: p == "/usr/local/cuda/bin/nvcc",
            ),
            patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
            patch.object(torch.version, "cuda", "13.2"),
            patch.object(
                toolchain.subprocess, "check_output", return_value=_NVCC_13_2
            ),
        ):
            self.assertEqual(self._run_cuda_home(), "/usr/local/cuda")

    def test_keeps_system_toolkit_without_probe_when_pip_toolkit_absent(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(toolchain.shutil, "which", return_value=None),
            patch.object(
                toolchain.os.path,
                "isfile",
                side_effect=lambda p: p == "/usr/local/cuda/bin/nvcc",
            ),
            patch.object(toolchain, "_pip_cuda_home", return_value=None),
            patch.object(torch.version, "cuda", "13.2"),
            patch.object(toolchain.subprocess, "check_output") as probe,
        ):
            self.assertEqual(self._run_cuda_home(), "/usr/local/cuda")
            probe.assert_not_called()

    def test_keeps_system_toolkit_when_nvcc_probe_fails(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        effects = (
            OSError("exec failed"),
            subprocess.CalledProcessError(1, "nvcc"),
        )
        for effect in effects:
            with self.subTest(effect=type(effect).__name__):
                with (
                    patch.dict(os.environ, {}, clear=True),
                    patch.object(toolchain.shutil, "which", return_value=None),
                    patch.object(
                        toolchain.os.path,
                        "isfile",
                        side_effect=lambda p: p == "/usr/local/cuda/bin/nvcc",
                    ),
                    patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
                    patch.object(torch.version, "cuda", "13.2"),
                    patch.object(
                        toolchain.subprocess, "check_output", side_effect=effect
                    ),
                ):
                    self.assertEqual(self._run_cuda_home(), "/usr/local/cuda")

    def test_skips_probe_when_path_nvcc_is_already_pip_toolkit(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(
                toolchain.shutil, "which", return_value=f"{pip_root}/bin/nvcc"
            ),
            patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
            patch.object(torch.version, "cuda", "13.2"),
            patch.object(toolchain.subprocess, "check_output") as probe,
        ):
            self.assertEqual(self._run_cuda_home(), pip_root)
            probe.assert_not_called()

    def test_falls_back_to_pip_toolkit_when_no_system_toolkit(self):
        pip_root = "/venv/lib/python3.11/site-packages/nvidia/cu13"
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(toolchain.shutil, "which", return_value=None),
            patch.object(toolchain.os.path, "isfile", return_value=False),
            patch.object(toolchain, "_pip_cuda_home", return_value=pip_root),
        ):
            self.assertEqual(self._run_cuda_home(), pip_root)

    def test_returns_default_when_neither_system_nor_pip_exists(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(toolchain.shutil, "which", return_value=None),
            patch.object(toolchain.os.path, "isfile", return_value=False),
            patch.object(toolchain, "_pip_cuda_home", return_value=None),
        ):
            self.assertEqual(self._run_cuda_home(), "/usr/local/cuda")


if __name__ == "__main__":
    unittest.main()

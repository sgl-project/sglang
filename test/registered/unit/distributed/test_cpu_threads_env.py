"""CPU thread binding must not assume sgl_kernel ops exist on every arm64 host."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.distributed import bootstrap
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestInitCpuThreadsEnv(CustomTestCase):
    def test_arm64_without_the_sgl_kernel_op_only_warns(self):
        """macOS arm64 has no `sgl_kernel` CPU ops; startup must log that thread
        binding is disabled instead of raising AttributeError."""
        with (
            patch.object(bootstrap, "_is_cpu_amx_available", False),
            patch.object(bootstrap, "_is_cpu_arm64", True),
            patch.object(bootstrap, "_has_cpu_threads_env_op", return_value=False),
            patch.object(bootstrap, "torch") as torch_mock,
            self.assertLogs(bootstrap.logger, level="WARNING") as logs,
        ):
            bootstrap._init_cpu_threads_env(local_omp_cpuid=None)

        torch_mock.ops.sgl_kernel.init_cpu_threads_env.assert_not_called()
        self.assertIn("disabled", logs.output[0])

    def test_arm64_with_the_sgl_kernel_op_binds_threads(self):
        """Linux arm64 builds that ship the op must still bind OpenMP threads."""
        with (
            patch.object(bootstrap, "_is_cpu_amx_available", False),
            patch.object(bootstrap, "_is_cpu_arm64", True),
            patch.object(bootstrap, "_has_cpu_threads_env_op", return_value=True),
            patch.object(bootstrap, "torch") as torch_mock,
            patch.object(
                bootstrap,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=1, tp_rank=0),
            ),
            patch.object(bootstrap, "_set_shm_master_env", MagicMock()),
            patch.dict("os.environ", {}, clear=False),
        ):
            bootstrap._init_cpu_threads_env(local_omp_cpuid=[0, 1])

        torch_mock.ops.sgl_kernel.init_cpu_threads_env.assert_called_once_with([0, 1])


if __name__ == "__main__":
    unittest.main()

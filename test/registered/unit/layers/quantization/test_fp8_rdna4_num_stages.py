import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import fp8_kernel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _CaptureKernel:
    def __init__(self):
        self.kwargs = None

    def __getitem__(self, _grid):
        def _launch(*_args, **kwargs):
            self.kwargs = kwargs

        return _launch


class TestFp8Rdna4DefaultNumStages(unittest.TestCase):
    def _run_matmul(self, n: int, k: int, is_gfx120x: bool, mock_configs=None):
        capture = _CaptureKernel()
        m = 16
        a = torch.empty((m, k), dtype=torch.float16)
        b = torch.empty((n, k), dtype=torch.float16)
        a_s = torch.empty((m, k // 128), dtype=torch.float32)
        b_s = torch.empty((n // 128, k // 128), dtype=torch.float32)
        with (
            patch.object(fp8_kernel, "_is_gfx120x", is_gfx120x),
            patch.object(fp8_kernel, "_is_gfx1250", False),
            patch.object(
                fp8_kernel,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=False),
            ),
            patch.object(
                fp8_kernel, "get_w8a8_block_fp8_configs", return_value=mock_configs
            ),
            patch.object(fp8_kernel, "_w8a8_block_fp8_matmul", capture),
        ):
            fp8_kernel.w8a8_block_fp8_matmul_triton(
                a, b, a_s, b_s, [128, 128], output_dtype=torch.bfloat16
            )
        return capture.kwargs

    def test_gfx120x_uses_num_stages_1_for_medium_shapes(self):
        kwargs = self._run_matmul(n=4096, k=4096, is_gfx120x=True)
        self.assertEqual(kwargs["num_stages"], 1)

    def test_gfx120x_preserves_default_for_large_shapes(self):
        kwargs = self._run_matmul(n=14336, k=4096, is_gfx120x=True)
        self.assertEqual(kwargs["num_stages"], 3)

    def test_non_gfx120x_preserves_default(self):
        kwargs = self._run_matmul(n=4096, k=4096, is_gfx120x=False)
        self.assertEqual(kwargs["num_stages"], 3)

    def test_tuned_json_config_is_not_overridden(self):
        tuned = {
            16: {
                "BLOCK_SIZE_M": 32,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_warps": 4,
                "num_stages": 2,
            }
        }
        kwargs = self._run_matmul(n=4096, k=4096, is_gfx120x=True, mock_configs=tuned)
        self.assertEqual(kwargs["num_stages"], 2)


if __name__ == "__main__":
    unittest.main()

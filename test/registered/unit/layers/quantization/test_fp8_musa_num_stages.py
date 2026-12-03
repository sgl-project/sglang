"""MUSA Triton FP8 kernels must cap software pipelining ``num_stages``."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import fp8_kernel
from sglang.srt.layers.quantization import fp8_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _CaptureKernel:
    def __init__(self):
        self.kwargs = None

    def __getitem__(self, _grid):
        return lambda *_args, **kwargs: setattr(self, "kwargs", kwargs)


class TestFp8MusaNumStages(unittest.TestCase):
    def test_w8a8_block_fp8_matmul_num_stages(self):
        a = torch.zeros((16, 128), dtype=torch.bfloat16)
        b = torch.zeros((128, 128), dtype=torch.bfloat16)
        a_s = torch.ones((16, 1), dtype=torch.float32)
        b_s = torch.ones((1, 1), dtype=torch.float32)
        cfg = {
            16: {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 32,
                "num_warps": 4,
                "num_stages": 4,
            }
        }
        cases = ((True, None, 1), (True, cfg, 1), (False, None, 3))
        for is_musa, configs, expected in cases:
            with self.subTest(is_musa=is_musa, has_configs=configs is not None):
                capture = _CaptureKernel()
                with (
                    patch.object(fp8_kernel, "_is_musa", is_musa),
                    patch.object(fp8_kernel, "_is_gfx1250", False),
                    patch.object(
                        fp8_kernel,
                        "get_platform",
                        return_value=SimpleNamespace(is_sm90=False),
                    ),
                    patch.object(
                        fp8_kernel,
                        "get_w8a8_block_fp8_configs",
                        return_value=configs,
                    ),
                    patch.object(fp8_kernel, "_w8a8_block_fp8_matmul", capture),
                ):
                    fp8_kernel.w8a8_block_fp8_matmul_triton(
                        a, b, a_s, b_s, [128, 128], torch.bfloat16
                    )
                self.assertEqual(capture.kwargs["num_stages"], expected)
                if configs is not None:
                    self.assertEqual(configs[16]["num_stages"], 4)

    def test_apply_fp8_linear_deterministic_num_stages(self):
        x = torch.zeros((4, 128), dtype=torch.bfloat16)
        w = torch.zeros((128, 64), dtype=torch.bfloat16)
        w_s = torch.ones((1, 64), dtype=torch.float32)
        in_s = torch.ones((1,), dtype=torch.float32)
        for is_musa, expected in ((True, 2), (False, 3)):
            with self.subTest(is_musa=is_musa):
                captured = {}

                def _fake_scaled_mm(*_args, **kwargs):
                    captured.update(kwargs)
                    return torch.zeros((4, 64), dtype=torch.bfloat16)

                with (
                    patch.object(fp8_utils, "_is_musa", is_musa),
                    patch.object(
                        fp8_utils,
                        "static_quant_fp8",
                        return_value=(x, torch.ones((4, 1), dtype=torch.float32)),
                    ),
                    patch.object(
                        fp8_utils, "triton_scaled_mm", side_effect=_fake_scaled_mm
                    ),
                ):
                    out = fp8_utils.apply_fp8_linear_deterministic(x, w, w_s, in_s)
                self.assertEqual(out.shape, (4, 64))
                self.assertEqual(captured["num_stages"], expected)


if __name__ == "__main__":
    unittest.main()

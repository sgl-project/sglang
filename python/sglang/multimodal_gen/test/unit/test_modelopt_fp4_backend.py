import os
import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    _select_sm100_fp4_gemm_backend,
)
from sglang.multimodal_gen.runtime.platforms.cuda import CudaPlatform

ENV_VAR = "SGLANG_DIFFUSION_FLASHINFER_FP4_GEMM_BACKEND"


def _backend(env_value, *, sm120: bool, sm100: bool = False):
    CudaPlatform.get_modelopt_flashinfer_fp4_backend.cache_clear()
    env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
    if env_value is not None:
        env[ENV_VAR] = env_value
    try:
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(CudaPlatform, "is_sm120", classmethod(lambda cls: sm120)),
            patch.object(CudaPlatform, "is_sm100", classmethod(lambda cls: sm100)),
        ):
            return CudaPlatform.get_modelopt_flashinfer_fp4_backend()
    finally:
        CudaPlatform.get_modelopt_flashinfer_fp4_backend.cache_clear()


class TestModeloptFp4BackendDefault(unittest.TestCase):
    """Verify default FlashInfer FP4 GEMM backend selection per SM generation."""

    def test_sm120_does_not_default_to_a_backend_it_lacks(self):
        self.assertEqual(_backend(None, sm120=True), "auto")

    def test_sm100_defaults_to_cutlass(self):
        self.assertEqual(_backend(None, sm120=False, sm100=True), "cutlass")

    def test_other_gpus_keep_the_trtllm_default(self):
        self.assertEqual(_backend(None, sm120=False, sm100=False), "trtllm")

    def test_explicit_backends_are_passed_through(self):
        for env_value, expected in [
            ("trtllm", "trtllm"),
            ("flashinfer_trtllm", "trtllm"),
            ("cutlass", "cutlass"),
            ("flashinfer_cutlass", "cutlass"),
            ("cudnn", "cudnn"),
            ("flashinfer_cudnn", "cudnn"),
            ("auto", "auto"),
        ]:
            with self.subTest(env=env_value):
                self.assertEqual(_backend(env_value, sm120=True), expected)
                self.assertEqual(_backend(env_value, sm120=False, sm100=True), expected)

    def test_unknown_backend_falls_back_to_the_platform_default(self):
        self.assertEqual(_backend("nonsense", sm120=True), "auto")
        self.assertEqual(_backend("nonsense", sm120=False, sm100=True), "cutlass")
        self.assertEqual(_backend("nonsense", sm120=False, sm100=False), "trtllm")

    def test_sm100_large_m_selects_cudnn_when_available(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            0,
        ):
            self.skipTest("Requires SM100 (B200) GPU")
        x_small = torch.empty((6889, 1536), dtype=torch.uint8, device="cuda")
        w_small = torch.empty((12288, 1536), dtype=torch.uint8, device="cuda")
        x_large = torch.empty((18900, 2560), dtype=torch.uint8, device="cuda")
        w_large = torch.empty((5120, 2560), dtype=torch.uint8, device="cuda")
        env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x_small, w_small), "cutlass"
            )
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x_large, w_large), "cudnn"
            )
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("trtllm", x_large, w_large), "trtllm"
            )
        with patch.dict(os.environ, {ENV_VAR: "cutlass"}):
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x_large, w_large), "cutlass"
            )


if __name__ == "__main__":
    unittest.main()

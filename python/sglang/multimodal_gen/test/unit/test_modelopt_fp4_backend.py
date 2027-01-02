import os
import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.quantization.modelopt import config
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
    def test_platform_defaults(self):
        for value in (None, "nonsense"):
            with self.subTest(env=value):
                self.assertEqual(_backend(value, sm120=True), "auto")
                self.assertEqual(_backend(value, sm120=False, sm100=True), "cutlass")
                self.assertEqual(_backend(value, sm120=False), "trtllm")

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

    def test_sm100_cudnn_version_and_shape_thresholds(self):
        x = torch.empty((16384, 2560), dtype=torch.uint8, device="meta")
        w = torch.empty((5120, 2560), dtype=torch.uint8, device="meta")
        select = config._select_sm100_fp4_gemm_backend
        with patch.dict(os.environ):
            os.environ.pop(ENV_VAR, None)
            with patch.object(config, "_sm100_cudnn_version", return_value=91001):
                self.assertEqual(select("cutlass", x, w), "cutlass")
            with patch.object(config, "_sm100_cudnn_version", return_value=91002):
                self.assertEqual(select("cutlass", x, w), "cudnn")
                self.assertEqual(select("cutlass", x[:-1], w), "cutlass")
                self.assertEqual(select("cutlass", x, w[:2048]), "cutlass")

    def test_sm100_large_m_selects_cudnn_when_available(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            0,
        ):
            self.skipTest("Requires SM100 (B200) GPU")
        x = torch.empty((16384, 2560), dtype=torch.uint8, device="cuda")
        weight = torch.empty((5120, 2560), dtype=torch.uint8, device="cuda")
        env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                config._select_sm100_fp4_gemm_backend("cutlass", x, weight),
                "cudnn"
                if config._sm100_cudnn_version(x.device) >= 91002
                else "cutlass",
            )
            self.assertEqual(
                config._select_sm100_fp4_gemm_backend("trtllm", x, weight), "trtllm"
            )
        with patch.dict(os.environ, {ENV_VAR: "cutlass"}):
            self.assertEqual(
                config._select_sm100_fp4_gemm_backend("cutlass", x, weight), "cutlass"
            )


if __name__ == "__main__":
    unittest.main()

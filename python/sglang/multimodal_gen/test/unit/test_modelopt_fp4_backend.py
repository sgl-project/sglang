import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers.quantization.modelopt.config import (
    _cudnn_fp4_available_on_sm100,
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

    def test_cudnn_fp4_runtime_version(self):
        with patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)):
            for version, supported in ((91001, False), (91002, True)):
                cudnn = SimpleNamespace(backend_version=lambda: version)
                with (
                    self.subTest(version=version),
                    patch.dict("sys.modules", cudnn=cudnn),
                ):
                    self.assertEqual(
                        _cudnn_fp4_available_on_sm100.__wrapped__(0), supported
                    )

    def test_sm100_large_m_selects_cudnn_when_available(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            10,
            0,
        ):
            self.skipTest("Requires SM100 (B200) GPU")
        # Keep N and K fixed so only M crosses the cuDNN threshold.
        x = torch.empty((16384, 2560), dtype=torch.uint8, device="cuda")
        weight = torch.empty((5120, 2560), dtype=torch.uint8, device="cuda")
        env = {k: v for k, v in os.environ.items() if k != ENV_VAR}
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x[:-1], weight), "cutlass"
            )
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x, weight),
                "cudnn" if _cudnn_fp4_available_on_sm100(x.device.index) else "cutlass",
            )
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("trtllm", x, weight), "trtllm"
            )
        with patch.dict(os.environ, {ENV_VAR: "cutlass"}):
            self.assertEqual(
                _select_sm100_fp4_gemm_backend("cutlass", x, weight), "cutlass"
            )


if __name__ == "__main__":
    unittest.main()

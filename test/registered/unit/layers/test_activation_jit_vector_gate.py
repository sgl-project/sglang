"""CPU tests for the vector-width gate that routes act-and-mul to the JIT kernel."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.kernels.arch._cuda import CudaArch
from sglang.srt.layers import activation
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    # Pre-fill the cached device properties so no GPU is queried.
    arch.__dict__["props"] = SimpleNamespace(major=major, minor=minor)
    return arch


class TestJitActVectorGate(CustomTestCase):
    def _supported(self, capability, hidden_size, dtype):
        out = torch.empty(2, hidden_size, dtype=dtype)
        with (
            patch.object(
                activation, "current_arch", return_value=_cuda_arch(*capability)
            ),
            patch.object(activation, "_jit_act_max_vec_bytes", None),
        ):
            return activation._jit_act_supported(out)

    def test_hidden_size_must_fill_whole_vectors_of_the_arch(self):
        """The JIT kernel loads 16-byte vectors before Blackwell and 32-byte
        vectors from SM100 on; a hidden size that is not a whole number of
        vectors must go to the sgl_kernel implementation."""
        # 1368 is DeepSeek-V2-Lite's dense intermediate size at TP8.
        cases = [
            ((8, 0), 1368, torch.bfloat16, True),
            ((9, 0), 1368, torch.bfloat16, True),
            ((9, 0), 1364, torch.bfloat16, False),
            ((9, 0), 1364, torch.float32, True),
            ((10, 0), 1368, torch.bfloat16, False),
            ((10, 3), 1368, torch.bfloat16, False),
            ((12, 0), 1368, torch.bfloat16, False),
            ((10, 0), 1376, torch.bfloat16, True),
            ((10, 0), 1364, torch.float32, False),
            ((12, 1), 1368, torch.float32, True),
        ]
        for capability, hidden_size, dtype, expected in cases:
            with self.subTest(capability=capability, hidden=hidden_size, dtype=dtype):
                self.assertEqual(
                    self._supported(capability, hidden_size, dtype), expected
                )


class TestActAndMulRouting(CustomTestCase):
    def _route(self, jit_supported, x, act_fn=F.silu):
        jit_fn, sgl_fn = Mock(), Mock()
        out = torch.empty(x.shape[:-1] + (x.shape[-1] // 2,), dtype=x.dtype)
        with patch.object(
            activation, "_jit_act_supported", return_value=jit_supported
        ):
            result = activation._act_and_mul(jit_fn, sgl_fn, act_fn, x, out)
        self.assertIs(result, out)
        return jit_fn, sgl_fn, out

    def test_jit_supported_shape_uses_jit_kernel(self):
        x = torch.randn(2, 2736, dtype=torch.bfloat16)
        jit_fn, sgl_fn, _ = self._route(True, x)
        jit_fn.assert_called_once()
        sgl_fn.assert_not_called()

    def test_jit_unsupported_but_sgl_aligned_shape_uses_sgl_kernel(self):
        # d=1364 in bf16: not a whole number of 32-byte JIT vectors on
        # SM100+, but the 2728-wide input row is a multiple of 16 bytes.
        x = torch.randn(2, 2728, dtype=torch.bfloat16)
        jit_fn, sgl_fn, _ = self._route(False, x)
        jit_fn.assert_not_called()
        sgl_fn.assert_called_once()

    def test_shape_neither_kernel_can_take_falls_back_to_native(self):
        # d=2050 in bf16 / d=2049 in fp32: the input row is not a multiple
        # of 16 bytes, so sgl_kernel would raise ValueError; the native
        # implementation must fill the provided out buffer instead.
        for dtype, d in [(torch.bfloat16, 2050), (torch.float32, 2049)]:
            with self.subTest(dtype=dtype, d=d):
                x = torch.randn(2, 2 * d, dtype=dtype)
                jit_fn, sgl_fn, out = self._route(False, x)
                jit_fn.assert_not_called()
                sgl_fn.assert_not_called()
                expected = F.silu(x[..., :d]) * x[..., d:]
                torch.testing.assert_close(out, expected)

    def test_native_fallback_supports_gelu_variants(self):
        x = torch.randn(2, 4098)
        for approximate in ("none", "tanh"):
            with self.subTest(approximate=approximate):
                _, sgl_fn, out = self._route(
                    False,
                    x,
                    lambda t, approximate=approximate: F.gelu(
                        t, approximate=approximate
                    ),
                )
                sgl_fn.assert_not_called()
                expected = (
                    F.gelu(x[..., :2049], approximate=approximate) * x[..., 2049:]
                )
                torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()

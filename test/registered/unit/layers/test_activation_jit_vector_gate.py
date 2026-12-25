"""CPU tests for the vector-width gate that routes act-and-mul to the JIT kernel."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.arch._cuda import CudaArch
from sglang.srt.layers import activation
from sglang.srt.layers.activation import GeluAndMul, SiluAndMul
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

    def test_unaligned_shapes_fall_back_to_native_without_sgl_kernel_crash(self):
        """Shapes whose per-half byte width is not 16-byte aligned must bypass both
        the JIT kernel and sgl_kernel (which raises ValueError or truncates tails)
        and match forward_native in-place."""
        ops = (
            ("silu", F.silu, SiluAndMul()),
            ("gelu_none", F.gelu, GeluAndMul(approximate="none")),
            ("gelu_tanh", activation._gelu_tanh, GeluAndMul(approximate="tanh")),
        )
        # (capability, hidden_size d, dtype, expected tier)
        cases = (
            # (2 * d * itemsize) % 16 != 0 -> previously crashed in sgl_kernel with ValueError
            ((8, 9), 2050, torch.bfloat16, "native"),
            ((8, 9), 2050, torch.float16, "native"),
            ((8, 9), 2049, torch.float32, "native"),
            # (2 * d * itemsize) % 16 == 0, but (d * itemsize) % 16 == 8 -> sgl_kernel 16B load at +d is misaligned
            ((9, 0), 1364, torch.bfloat16, "native"),
            ((10, 0), 3420, torch.bfloat16, "native"),
            # 16B-aligned d that is not 32B-aligned on SM100 -> sgl_kernel fast fallback
            ((10, 0), 1368, torch.bfloat16, "sgl_kernel"),
            # 32B-aligned d on SM100 -> JIT kernel
            ((10, 0), 1376, torch.bfloat16, "jit"),
        )

        for op_name, act_fn, module_op in ops:
            for capability, d, dtype, expected_tier in cases:
                with self.subTest(op=op_name, capability=capability, d=d, dtype=dtype):
                    arch = _cuda_arch(*capability)
                    route_taken: list[str] = []

                    def jit_stub(inp: torch.Tensor, out: torch.Tensor) -> None:
                        vec_elems = arch.cuda.max_vec_bytes // out.dtype.itemsize
                        if out.shape[-1] % vec_elems != 0:
                            raise RuntimeError(
                                "hidden size must be divisible by vector size"
                            )
                        route_taken.append("jit")
                        activation._native_act_and_mul(act_fn, inp, out)

                    def sgl_stub(inp: torch.Tensor, out: torch.Tensor) -> None:
                        if (inp.shape[-1] * inp.dtype.itemsize) % 16 != 0:
                            raise ValueError(
                                "The pointers must be multiple of 16 bytes."
                            )
                        if (out.shape[-1] * out.dtype.itemsize) % 16 != 0:
                            raise RuntimeError(
                                "misaligned 16-byte vector access on half width"
                            )
                        route_taken.append("sgl_kernel")
                        activation._native_act_and_mul(act_fn, inp, out)

                    torch.manual_seed(0)
                    x = torch.randn(4, 2 * d, dtype=dtype)
                    prealloc = torch.empty(4, d, dtype=dtype)

                    with (
                        patch.object(activation, "current_arch", return_value=arch),
                        patch.object(activation, "_jit_act_max_vec_bytes", None),
                    ):
                        out = activation._dispatch_act_and_mul(
                            jit_stub, sgl_stub, act_fn, x, out=prealloc
                        )

                    self.assertIs(out, prealloc)
                    expected_routes = (
                        [] if expected_tier == "native" else [expected_tier]
                    )
                    self.assertEqual(route_taken, expected_routes)
                    torch.testing.assert_close(out, module_op.forward_native(x))


if __name__ == "__main__":
    unittest.main()

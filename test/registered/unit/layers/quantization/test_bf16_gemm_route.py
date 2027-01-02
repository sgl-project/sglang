"""bf16_gemm_route names the kernel SGLang's BF16 GEMM dispatch launches inside a
CUDA graph, so an external caller can match SGLang's kernel and tactic."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.unquant as unquant
from sglang.srt.layers.quantization.unquant import Bf16GemmKind, bf16_gemm_route
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

Kind = Bf16GemmKind

# Each kernel accepts its own shapes, so every case below meets the earlier
# branches' kernels too and checks the order the dispatch tries them in.
_WARP_TACTIC = (32, 8, 256, 11, 2)
_WARP_SHAPES = {(4, 64, 128): _WARP_TACTIC}
_SPLITK_SHAPES = {(24, 64, 128): (64, 8, 4, 11)}
_DIRECT_SHAPE = (24, 64, 128)
_TINY_GEMV_SHAPE = (32, 64, 128)
_GEMV_SHAPES = {(32, 64, 128), (48, 64, 128)}
_TGV_SHAPES = {(32, 64, 128), (48, 64, 128), (64, 64, 128), (4, 64, 96)}
_TGV_TACTIC = 21

# (m, n, k, has_bias) -> the kernel the dispatch runs.
_CASES = {
    (4, 64, 128, False): Kind.LOW_M_AUTOTUNE,
    (4, 64, 128, True): Kind.WARP_SPLITK,
    (24, 64, 128, False): Kind.DIRECT,
    (24, 64, 128, True): Kind.SPLITK,
    (32, 64, 128, False): Kind.TINY_GEMV,
    (48, 64, 128, False): Kind.GEMV,
    (32, 64, 128, True): Kind.TGV,
    (4, 64, 96, False): Kind.TGV,
    (64, 64, 256, False): Kind.CUBLAS,
}


class TestBf16GemmRoute(CustomTestCase):
    def _kernels(self, launched, n):
        def kernel(kind, out_arg=None):
            def run(*args, **kwargs):
                launched.append(kind)
                if out_arg is None:
                    return torch.zeros(args[0].shape[0], n, dtype=torch.bfloat16)
                return None

            return run

        return {
            "_mm_bf16": kernel(Kind.LOW_M_AUTOTUNE),
            "_flashinfer_autotuner": SimpleNamespace(is_tuning_mode=False),
            "_enable_bf16_splitk_gemm": True,
            "_active_warp_splitk_tactics": _WARP_SHAPES,
            "_BF16_SPLITK_TUNED_TACTICS": _SPLITK_SHAPES,
            "_warp_splitk_tactic": lambda *t: t,
            "_splitk_tactic": lambda *t: t,
            "_direct_default_tactic": lambda *shape: None,
            "_prefer_direct": lambda *shape: shape == _DIRECT_SHAPE,
            "_run_warp_splitk_dense": kernel(Kind.WARP_SPLITK, out_arg=2),
            "_run_direct_dense": kernel(Kind.DIRECT, out_arg=2),
            "_run_splitk_dense": kernel(Kind.SPLITK, out_arg=3),
            "_use_hopper_bf16_tiny_gemv": lambda *shape: shape == _TINY_GEMV_SHAPE,
            "_hopper_bf16_tiny_gemv": kernel(Kind.TINY_GEMV),
            "_use_hopper_bf16_gemv": lambda *shape: shape in _GEMV_SHAPES,
            "_hopper_bf16_gemv": kernel(Kind.GEMV),
            "_use_cutedsl_bf16_gemm": lambda *shape: shape in _TGV_SHAPES,
            "_cutedsl_bf16_gemm": kernel(Kind.TGV),
            "_cutedsl_bf16_gemm_tactic": lambda *shape: _TGV_TACTIC,
            # CPU tensors stand in for CUDA operands under graph capture.
            "_bf16_low_m_operands": lambda *a: True,
            "_bf16_tiny_gemv_operands": lambda *a: True,
            "_bf16_gemv_operands": lambda *a: True,
            "get_is_capture_mode": lambda: True,
        }

    def test_the_route_names_the_kernel_the_dispatch_launches(self):
        for (m, n, k, has_bias), expected in _CASES.items():
            with self.subTest(m=m, n=n, k=k, has_bias=has_bias), ExitStack() as stack:
                launched = []
                for name, value in self._kernels(launched, n).items():
                    stack.enter_context(patch.object(unquant, name, value))
                bias = torch.zeros(n, dtype=torch.bfloat16) if has_bias else None

                route = bf16_gemm_route(m, n, k, has_bias=has_bias)
                unquant._bf16_gemm_dispatch_impl(
                    torch.zeros(m, k, dtype=torch.bfloat16),
                    torch.zeros(n, k, dtype=torch.bfloat16),
                    bias,
                )

                self.assertEqual(route.kind, expected)
                self.assertEqual(
                    launched, [] if expected is Kind.CUBLAS else [expected]
                )
                self.assertEqual(
                    route.warp_splitk_tactic,
                    _WARP_TACTIC if expected is Kind.WARP_SPLITK else None,
                )
                self.assertEqual(
                    route.tgv_tactic, _TGV_TACTIC if expected is Kind.TGV else None
                )
        self.assertEqual(set(_CASES.values()), set(Bf16GemmKind))

    def test_an_sm107_table_entry_runs_the_split_k_ahead_of_the_warp_table(self):
        launched = []
        kernels = self._kernels(launched, 64) | {
            "_use_sm107_splitk_tactics": True,
            "_BF16_SM107_REGISTERED_CLUSTER_TACTICS": {(4, 64, 128): (64, 8, 4, 11)},
        }
        with ExitStack() as stack:
            for name, value in kernels.items():
                stack.enter_context(patch.object(unquant, name, value))
            route = bf16_gemm_route(4, 64, 128, has_bias=True)
            unquant._bf16_gemm_dispatch_impl(
                torch.zeros(4, 128, dtype=torch.bfloat16),
                torch.zeros(64, 128, dtype=torch.bfloat16),
                torch.zeros(64, dtype=torch.bfloat16),
            )
        self.assertEqual(route.kind, Kind.SPLITK)
        self.assertEqual(launched, [Kind.SPLITK])

    def test_tgv_leaves_a_non_contiguous_x_to_cublas(self):
        launched = []
        with ExitStack() as stack:
            for name, value in self._kernels(launched, 64).items():
                stack.enter_context(patch.object(unquant, name, value))
            out = unquant._bf16_gemm_dispatch_impl(
                torch.ones(4, 192, dtype=torch.bfloat16)[:, ::2],
                torch.ones(64, 96, dtype=torch.bfloat16),
                None,
            )
        self.assertEqual(launched, [])
        self.assertTrue(torch.all(out == 96))


if __name__ == "__main__":
    unittest.main()

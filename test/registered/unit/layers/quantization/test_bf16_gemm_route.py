"""BF16 GEMM dispatch: bf16_gemm_route, registered providers, in_low_m_graph_scope (CPU)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant as unquant
from sglang.srt.layers.quantization.unquant import Bf16GemmRoute
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

N, K = 64, 32


def _operands(m: int):
    torch.manual_seed(m)
    x = torch.randn(m, K, dtype=torch.bfloat16)
    weight = torch.randn(N, K, dtype=torch.bfloat16)
    return x, weight


class _Kernels:
    """Stand-ins for the CUDA kernels; each records that it ran."""

    def __init__(self):
        self.ran = []

    def kernel(self, route):
        def run(x, weight, *rest):
            self.ran.append(route)
            return F.linear(x, weight)

        return run


class TestBf16GemmRoute(CustomTestCase):
    def setUp(self):
        self.kernels = _Kernels()
        patcher = patch.multiple(
            unquant,
            _BF16_GEMM_PROVIDERS=(),
            _mm_bf16=None,
            _enable_bf16_splitk_gemm=False,
            _use_hopper_bf16_tiny_gemv=None,
            _use_hopper_bf16_gemv=None,
            _use_cutedsl_bf16_gemm=None,
            _hopper_bf16_tiny_gemv=self.kernels.kernel(Bf16GemmRoute.TINY_GEMV),
            _hopper_bf16_gemv=self.kernels.kernel(Bf16GemmRoute.GEMV),
            _cutedsl_bf16_gemm=self.kernels.kernel(Bf16GemmRoute.CUTEDSL),
            sm120_pdl_gemv=self.kernels.kernel(Bf16GemmRoute.SM120_PDL_GEMV),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        splitk = patch.object(
            unquant,
            "_bf16_splitk_gemm",
            self.kernels.kernel(Bf16GemmRoute.SPLITK),
        )
        splitk.start()
        self.addCleanup(splitk.stop)

    def _dispatch_route(self, x, weight, bias=None):
        self.kernels.ran.clear()
        unquant._bf16_gemm_dispatch_impl(x, weight, bias)
        return self.kernels.ran[0] if self.kernels.ran else Bf16GemmRoute.CUBLAS

    def test_cublas_without_kernels(self):
        x, weight = _operands(8)
        self.assertIs(unquant.bf16_gemm_route(x, weight), Bf16GemmRoute.CUBLAS)
        torch.testing.assert_close(
            unquant._bf16_gemm_dispatch_impl(x, weight, None), F.linear(x, weight)
        )

    def test_route_matches_dispatch(self):
        cases = {
            Bf16GemmRoute.SM120_PDL_GEMV: dict(
                _sm120_pdl_gemv_eligible=lambda x, w, bias, *, rows: True,
                _enable_bf16_splitk_gemm=True,
                use_bf16_splitk_gemm=lambda m, n, k: True,
            ),
            Bf16GemmRoute.SPLITK: dict(
                _enable_bf16_splitk_gemm=True,
                use_bf16_splitk_gemm=lambda m, n, k: True,
            ),
            Bf16GemmRoute.GEMV: dict(_use_hopper_bf16_gemv=lambda m, n, k: True),
            Bf16GemmRoute.CUTEDSL: dict(_use_cutedsl_bf16_gemm=lambda m, n, k: m > 4),
        }
        for route, values in cases.items():
            with self.subTest(route=route), patch.multiple(unquant, **values):
                for m in (1, 8):
                    x, weight = _operands(m)
                    expected = self._dispatch_route(x, weight)
                    self.assertIs(unquant.bf16_gemm_route(x, weight), expected)
                    if route is not Bf16GemmRoute.CUTEDSL or m > 4:
                        self.assertIs(expected, route)

    def test_gemv_needs_aligned_contiguous_operands(self):
        with patch.object(unquant, "_use_hopper_bf16_gemv", lambda m, n, k: True):
            x, weight = _operands(8)
            self.assertIs(unquant.bf16_gemm_route(x, weight), Bf16GemmRoute.GEMV)
            strided = torch.randn(8, 2 * K, dtype=torch.bfloat16)[:, ::2]
            self.assertIs(
                unquant.bf16_gemm_route(strided, weight), Bf16GemmRoute.CUBLAS
            )
            self.assertIs(
                unquant.bf16_gemm_route(
                    x, weight, torch.zeros(N, dtype=torch.bfloat16)
                ),
                Bf16GemmRoute.CUBLAS,
            )

    def test_low_m_autotune_route_needs_graph_scope(self):
        x, weight = _operands(8)
        operands_ok = patch.object(
            unquant, "_low_m_autotune_operands_ok", lambda x, w: True
        )
        with patch.object(unquant, "_mm_bf16", object()), operands_ok:
            with patch.object(unquant, "in_low_m_graph_scope", lambda x: False):
                self.assertIs(unquant.bf16_gemm_route(x, weight), Bf16GemmRoute.CUBLAS)
            with patch.object(unquant, "in_low_m_graph_scope", lambda x: True):
                self.assertIs(
                    unquant.bf16_gemm_route(x, weight), Bf16GemmRoute.LOW_M_AUTOTUNE
                )
                x_big, _ = _operands(unquant._BF16_LOW_M_AUTOTUNE_MAX_M + 1)
                self.assertIs(
                    unquant.bf16_gemm_route(x_big, weight), Bf16GemmRoute.CUBLAS
                )

    def test_public_low_m_autotune_is_the_dispatch_route(self):
        """bf16_low_m_autotune serves exactly the calls the dispatch sends to the low-M route."""
        x, weight = _operands(8)
        out = torch.empty(8, N, dtype=torch.bfloat16)
        ran = []

        def mm(a, b, bias, *, pdl, out, backend):
            ran.append(out)
            return F.linear(a, b.T)

        operands_ok = patch.object(
            unquant, "_low_m_autotune_operands_ok", lambda x, w: True
        )
        tuner = patch.object(
            unquant, "_flashinfer_autotuner", SimpleNamespace(is_tuning_mode=False)
        )
        with patch.object(unquant, "_mm_bf16", mm), operands_ok, tuner:
            with patch.object(unquant, "in_low_m_graph_scope", lambda x: False):
                self.assertIsNone(unquant.bf16_low_m_autotune(x, weight, None))
            with patch.object(unquant, "in_low_m_graph_scope", lambda x: True):
                self.assertIs(
                    unquant.bf16_gemm_route(x, weight), Bf16GemmRoute.LOW_M_AUTOTUNE
                )
                got = unquant.bf16_low_m_autotune(x, weight, None, out)
                torch.testing.assert_close(got, F.linear(x, weight))
                self.assertIs(ran[-1], out)

    def test_in_low_m_graph_scope_outside_capture(self):
        x, _ = _operands(4)
        self.assertFalse(unquant.in_low_m_graph_scope(x))
        with patch.object(unquant, "get_is_capture_mode", lambda: True):
            self.assertTrue(unquant.in_low_m_graph_scope(x))
        with patch.object(unquant, "is_in_prefill_graph_scope", lambda: True):
            self.assertTrue(unquant.in_low_m_graph_scope(x))


class TestBf16GemmProvider(CustomTestCase):
    def setUp(self):
        patcher = patch.object(unquant, "_BF16_GEMM_PROVIDERS", ())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_provider_output_wins(self):
        x, weight = _operands(8)
        calls = []

        def provider(x, weight, bias, addend):
            calls.append((bias, addend))
            return torch.full((x.shape[0], weight.shape[0]), 7.0, dtype=x.dtype)

        unquant.register_bf16_gemm_provider(provider)
        out = unquant._bf16_gemm_dispatch_impl(x, weight, None)
        self.assertTrue(torch.equal(out, torch.full_like(out, 7.0)))
        addend = torch.ones(8, N, dtype=torch.bfloat16)
        unquant._bf16_gemm_dispatch_impl(x, weight, None, addend=addend)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][1], addend)

    def test_declining_providers_keep_the_built_in_routes(self):
        x, weight = _operands(8)
        asked = []

        def first(*args):
            asked.append("first")
            return None

        def second(*args):
            asked.append("second")
            return None

        unquant.register_bf16_gemm_provider(first)
        unquant.register_bf16_gemm_provider(second)
        unquant.register_bf16_gemm_provider(first)
        self.assertEqual(unquant._BF16_GEMM_PROVIDERS, (first, second))
        out = unquant._bf16_gemm_dispatch_impl(x, weight, None)
        self.assertEqual(asked, ["first", "second"])
        self.assertTrue(torch.equal(out, F.linear(x, weight)))

    def test_tuning_profiles_the_same_calls_whether_a_provider_takes_them(self):
        """Under FlashInfer tuning, TP ranks must issue the same profiling calls
        even when a provider takes a call on some ranks and declines it on others."""
        x, weight = _operands(32)
        bias = torch.zeros(N, dtype=torch.bfloat16)
        profiled = []

        def mm(a, b, bias, *, pdl, out, backend):
            profiled.append(a.shape[0])
            return F.linear(a, b.T)

        def bias_free_only(x, weight, bias, addend):
            return None if bias is not None else F.linear(x, weight)

        unquant.register_bf16_gemm_provider(bias_free_only)
        tuner = patch.object(
            unquant, "_flashinfer_autotuner", SimpleNamespace(is_tuning_mode=True)
        )
        operands_ok = patch.object(
            unquant, "_low_m_autotune_operands_ok", lambda x, w: True
        )
        with patch.object(unquant, "_mm_bf16", mm), tuner, operands_ok:
            per_rank = []
            for rank_bias in (bias, None):
                profiled.clear()
                unquant._bf16_gemm_dispatch_impl(x, weight, rank_bias)
                per_rank.append(list(profiled))
        self.assertEqual(per_rank, [[16], [16]])


if __name__ == "__main__":
    unittest.main()

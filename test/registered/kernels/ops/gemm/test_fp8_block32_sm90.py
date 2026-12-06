"""GPU correctness tests for SM90 block-32x32 FP8 Triton GEMM kernels."""

import unittest

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.fp8_block32_sm90 import (
    _fp8_block32_splitk_reduce_kernel,
    _fp8_block32_swapab_wgmma_kernel,
    fp8_block32_sm90_gemm,
    use_fp8_block32_sm90_gemm,
)
from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_triton
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _ref_block32_fp8_gemm(
    a: torch.Tensor, b: torch.Tensor, a_s: torch.Tensor, b_s: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[0]
    a_f = (a.float().view(m, k // 32, 32) * a_s.unsqueeze(-1)).view(m, k)
    b_f = (b.float().view(n // 32, 32, k // 32, 32) * b_s[:, None, :, None]).view(n, k)
    return (a_f @ b_f.t()).to(torch.bfloat16)


def _make_block32_inputs(m: int, n: int, k: int, *, ue8m0: bool = True, seed: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    a_f = torch.randn((m, k), device="cuda", dtype=torch.float32, generator=gen) * 0.5
    b_f = torch.randn((n, k), device="cuda", dtype=torch.float32, generator=gen) * 0.5
    a = a_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    b = b_f.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if ue8m0:
        exp_a = torch.randint(-6, 3, (m, k // 32), device="cuda", generator=gen)
        exp_b = torch.randint(-6, 3, (n // 32, k // 32), device="cuda", generator=gen)
        a_s = torch.pow(2.0, exp_a.float())
        b_s = torch.pow(2.0, exp_b.float())
    else:
        a_s = (
            torch.rand((m, k // 32), device="cuda", dtype=torch.float32, generator=gen)
            * 0.5
            + 0.05
        )
        b_s = (
            torch.rand(
                (n // 32, k // 32), device="cuda", dtype=torch.float32, generator=gen
            )
            * 0.5
            + 0.05
        )
    return a, b, a_s, b_s


@unittest.skipUnless(
    current_arch().is_sm(9, 0), "fp8_block32_sm90_gemm requires an NVIDIA SM90 GPU"
)
class TestFp8Block32Sm90Gemm(CustomTestCase):
    def _assert_matches_ref(
        self, m: int, n: int, k: int, *, ue8m0: bool = True, seed=0
    ):
        a, b, a_s, b_s = _make_block32_inputs(m, n, k, ue8m0=ue8m0, seed=seed)
        self.assertTrue(
            use_fp8_block32_sm90_gemm(a, b, a_s, b_s, [32, 32], torch.bfloat16)
        )
        out = fp8_block32_sm90_gemm(a, b, a_s, b_s)
        ref = _ref_block32_fp8_gemm(a, b, a_s, b_s)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.shape, (m, n))
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_empty_m_returns_empty_bf16(self):
        a, b, a_s, b_s = _make_block32_inputs(0, 128, 64)
        out = fp8_block32_sm90_gemm(a, b, a_s, b_s)
        self.assertEqual(out.shape, (0, 128))
        self.assertEqual(out.dtype, torch.bfloat16)

    def test_m1_direct_and_splitk(self):
        # Covers M=1 across direct store, split-K + reduce, K=32 (1 group),
        # odd k-groups (K=288 -> 9, K=160 -> 5), and arbitrary fp32 scales.
        shapes = [
            (64, 32),
            (576, 5120),
            (1792, 5120),
            (4096, 1280),
            (5120, 288),
            (5120, 1024),
            (128, 160),
        ]
        for idx, (n, k) in enumerate(shapes):
            with self.subTest(n=n, k=k, ue8m0=True):
                self._assert_matches_ref(1, n, k, ue8m0=True, seed=idx)
            with self.subTest(n=n, k=k, ue8m0=False):
                self._assert_matches_ref(1, n, k, ue8m0=False, seed=idx + 100)

    def test_h20_gemv_kernel_on_any_sm90(self):
        # Exercise the H20-specific M=1 direct-store GEMV kernel even on 132-SM
        # CI runners (H100/H200) where is_h20() would otherwise stay on Swap-AB.
        from unittest.mock import patch

        from sglang.kernels.ops.gemm import fp8_block32_sm90

        real_gemv = fp8_block32_sm90._fp8_block32_gemv_kernel
        gemv_calls = []

        class _CountingGemv:
            def __getitem__(self, grid):
                launcher = real_gemv[grid]

                def _run(*args, **kwargs):
                    gemv_calls.append(grid)
                    return launcher(*args, **kwargs)

                return _run

        shapes = [(3072, 160), (4096, 1024), (5120, 288), (5120, 32)]
        with (
            patch.object(fp8_block32_sm90, "is_h20", return_value=True),
            patch.object(fp8_block32_sm90, "_sm_count", return_value=78),
            patch.object(fp8_block32_sm90, "_fp8_block32_gemv_kernel", _CountingGemv()),
        ):
            for idx, (n, k) in enumerate(shapes):
                for ue8m0 in (True, False):
                    with self.subTest(n=n, k=k, ue8m0=ue8m0):
                        self._assert_matches_ref(
                            1, n, k, ue8m0=ue8m0, seed=150 + idx + (50 if ue8m0 else 0)
                        )
        self.assertEqual(len(gemv_calls), len(shapes) * 2)

    def test_swapab_small_m_regimes(self):
        # Covers BLOCK_M in {16, 32}, BLOCK_N in {64, 128}, FULL_M True and False,
        # EXACT_EVEN_K True and False, sk=1 and sk>1, and K=32.
        cases = [
            (2, 64, 32),
            (7, 576, 5120),
            (16, 1792, 5120),
            (17, 1856, 5120),
            (24, 1792, 5120),
            (32, 4096, 1280),
            (32, 5120, 288),
            (32, 5120, 2048),
            (40, 5120, 1024),
            (40, 5120, 288),
            (64, 3200, 5120),
            (5, 128, 160),
        ]
        for idx, (m, n, k) in enumerate(cases):
            with self.subTest(m=m, n=n, k=k):
                self._assert_matches_ref(m, n, k, ue8m0=(idx % 2 == 0), seed=idx + 200)

    def test_swapab_strided_activation_view(self):
        m, n, k, full_k = 13, 512, 1024, 1792
        a_full, _, a_s_full, _ = _make_block32_inputs(m, n, full_k, seed=301)
        _, b, _, b_s = _make_block32_inputs(m, n, k, seed=302)
        a_view = a_full[:, :k]
        a_s_view = a_s_full[:, : k // 32]
        self.assertFalse(a_view.is_contiguous())
        self.assertTrue(
            use_fp8_block32_sm90_gemm(
                a_view, b, a_s_view, b_s, [32, 32], torch.bfloat16
            )
        )
        out = fp8_block32_sm90_gemm(a_view, b, a_s_view, b_s)
        ref = _ref_block32_fp8_gemm(a_view.contiguous(), b, a_s_view.contiguous(), b_s)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_swapab_empty_trailing_split_does_not_double_count(self):
        # NUM_K_GROUPS=5 with SPLIT_K=4 yields k_groups_per_split=2 so pid_k=3 has
        # k_group_start=6 > k_group_end=5; it must accumulate 0 instead of rereading k_group=4.
        m, n, k, split_k = 8, 128, 160, 4
        a, b, a_s, b_s = _make_block32_inputs(m, n, k, seed=401)
        ref = _ref_block32_fp8_gemm(a, b, a_s, b_s)
        for block_n in (64, 128):
            with self.subTest(block_n=block_n):
                partials = torch.empty(
                    (split_k, m, n), dtype=torch.float32, device="cuda"
                )
                out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                _fp8_block32_swapab_wgmma_kernel[(n // block_n, split_k)](
                    a,
                    b,
                    a_s,
                    b_s,
                    partials,
                    m,
                    m * n,
                    N=n,
                    K=k,
                    stride_a_m=a.stride(0),
                    stride_a_scale_m=a_s.stride(0),
                    stride_b_scale_n=b_s.stride(0),
                    SPLIT_K=split_k,
                    BLOCK_M=16,
                    BLOCK_N=block_n,
                    DIRECT_STORE=False,
                    EXACT_EVEN_K=False,
                    FULL_M=False,
                    num_warps=4,
                    num_stages=3 if block_n == 128 else 4,
                )
                _fp8_block32_splitk_reduce_kernel[(m, n // 64)](
                    partials, out, m * n, N=n, SPLIT_K=split_k, BLOCK_N=64, num_warps=2
                )
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_large_m_all_block_n_and_splitk_paths(self):
        # Covers BLOCK_N in {32, 64, 128}, split-K when tile count < sm_count,
        # direct store when >= sm_count, and even/odd k-groups (K=32, 160, 288, 576).
        cases = [
            (64, 5120, 288),
            (65, 64, 32),
            (96, 576, 5120),
            (128, 512, 160),
            (128, 5120, 576),
            (128, 1792, 5120),
            (129, 1856, 5120),
            (192, 1024, 288),
            (257, 4096, 1280),
            (300, 5120, 1024),
            (2048, 512, 5120),
        ]
        for idx, (m, n, k) in enumerate(cases):
            with self.subTest(m=m, n=n, k=k):
                self._assert_matches_ref(m, n, k, ue8m0=(idx % 2 == 0), seed=idx + 500)

    def test_torch_compile_dynamic_m(self):
        @torch.compile(fullgraph=True, dynamic=True)
        def _compiled(a, b, a_s, b_s):
            return fp8_block32_sm90_gemm(a, b, a_s, b_s)

        n, k = 1024, 1024
        _, b, _, b_s = _make_block32_inputs(1, n, k, seed=650)
        for m in (1, 16, 128):
            with self.subTest(m=m):
                a, _, a_s, _ = _make_block32_inputs(m, n, k, seed=650 + m)
                out = _compiled(a, b, a_s, b_s)
                ref = _ref_block32_fp8_gemm(a, b, a_s, b_s)
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_w8a8_block_fp8_matmul_triton_end_to_end(self):
        for m in (1, 16, 40, 64, 130):
            with self.subTest(m=m):
                a, b, a_s, b_s = _make_block32_inputs(m, 1024, 512, seed=600 + m)
                out = w8a8_block_fp8_matmul_triton(
                    a, b, a_s, b_s, [32, 32], output_dtype=torch.bfloat16
                )
                direct = fp8_block32_sm90_gemm(a, b, a_s, b_s)
                ref = _ref_block32_fp8_gemm(a, b, a_s, b_s)
                torch.testing.assert_close(out, direct, rtol=0, atol=0)
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_cuda_graph_capture_and_replay(self):
        for m in (1, 16, 128):
            with self.subTest(m=m):
                n, k = 1024, 1024
                a, b, a_s, b_s = _make_block32_inputs(m, n, k, seed=700 + m)
                # Warm up Triton compilation outside graph capture.
                _ = fp8_block32_sm90_gemm(a, b, a_s, b_s)
                torch.cuda.synchronize()

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = fp8_block32_sm90_gemm(a, b, a_s, b_s)

                a2, b2, a_s2, b_s2 = _make_block32_inputs(m, n, k, seed=800 + m)
                a.copy_(a2)
                b.copy_(b2)
                a_s.copy_(a_s2)
                b_s.copy_(b_s2)
                graph.replay()
                torch.cuda.synchronize()

                ref = _ref_block32_fp8_gemm(a2, b2, a_s2, b_s2)
                torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_large_strided_a_offset_above_int32_limit(self):
        # Strided A with small numel (32769 * 32) whose final row offset is
        # 32768 * 65536 == 2**31 must select 64-bit addressing instead of wrapping.
        m, k, n, row_stride = 32769, 32, 64, 65536
        backing = torch.zeros((m, row_stride), dtype=torch.uint8, device="cuda").view(
            torch.float8_e4m3fn
        )
        gen = torch.Generator(device="cuda").manual_seed(901)
        vals = (
            torch.randn((m, k), dtype=torch.float32, device="cuda", generator=gen) * 0.5
        ).clamp(-448.0, 448.0)
        backing[:, :k].copy_(vals.to(torch.float8_e4m3fn))
        a_view = backing[:, :k]
        a_s = torch.ones((m, 1), dtype=torch.float32, device="cuda")
        _, b, _, b_s = _make_block32_inputs(1, n, k, seed=902)

        out = fp8_block32_sm90_gemm(a_view, b, a_s, b_s)
        # Spot-check boundary rows around and past the 2**31 offset boundary.
        for row in (0, 1, m - 2, m - 1):
            ref_row = _ref_block32_fp8_gemm(
                a_view[row : row + 1].contiguous(), b, a_s[row : row + 1], b_s
            )
            torch.testing.assert_close(
                out[row : row + 1], ref_row, rtol=2e-2, atol=2e-2
            )

    def test_batch_invariant_mode_is_invariant_across_m(self):
        from unittest.mock import patch

        from sglang.kernels.ops.gemm import fp8_kernel

        # Cover both a shape without JSON config (1024x288) and a shape with
        # tuned H20/H200 Split-K JSON config (576x5120: SPLIT_K=16 at M=16 vs 1
        # at M=128) using cancelling K-groups so different reduction orders would
        # yield distinct bits. Standalone batch-invariant mode must route both
        # to the single-accumulator fallback and match bit-for-bit.
        for n, k in ((1024, 288), (576, 5120)):
            with self.subTest(n=n, k=k):
                a_16, b, a_s_16, b_s = _make_block32_inputs(16, n, k, seed=940)
                if k >= 5120:
                    # Craft K-group contributions (+2^24, +1, -2^24 across split
                    # boundaries) where 16-way split-K and single-accumulator
                    # produce different results (0 vs 1).
                    a_16 = torch.ones((16, k), dtype=torch.float8_e4m3fn, device="cuda")
                    b = torch.ones((n, k), dtype=torch.float8_e4m3fn, device="cuda")
                    a_s_16 = torch.zeros(
                        (16, k // 32), dtype=torch.float32, device="cuda"
                    )
                    b_s = torch.ones(
                        (n // 32, k // 32), dtype=torch.float32, device="cuda"
                    )
                    a_s_16[:, 0] = float(2**24) / 32.0
                    a_s_16[:, 1] = 1.0 / 32.0
                    a_s_16[:, k // 32 - 1] = -float(2**24) / 32.0
                a_128 = torch.cat([a_16, a_16.repeat(7, 1)], dim=0)
                a_s_128 = torch.cat([a_s_16, a_s_16.repeat(7, 1)], dim=0)
                with patch.object(
                    fp8_kernel, "is_batch_invariant_mode_enabled", return_value=True
                ):
                    out_16 = w8a8_block_fp8_matmul_triton(
                        a_16, b, a_s_16, b_s, [32, 32], output_dtype=torch.bfloat16
                    )
                    out_128 = w8a8_block_fp8_matmul_triton(
                        a_128, b, a_s_128, b_s, [32, 32], output_dtype=torch.bfloat16
                    )
                torch.testing.assert_close(out_16, out_128[:16], rtol=0, atol=0)

    def test_deepgemm_hybrid_linear_matches_deepgemm(self):
        from unittest.mock import patch

        from sglang.kernels.ops.gemm import fp8_block32_sm90
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.quantization import fp8_utils

        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            self.skipTest("Requires JIT DeepGEMM enabled")

        cases = [
            (1, 576, 5120, True, False, False),
            (8, 1792, 5120, True, True, True),
            (16, 5120, 288, False, False, False),
            (64, 512, 5120, True, True, False),
            (128, 576, 5120, True, False, False),
        ]
        with patch.object(fp8_block32_sm90, "_sm_count", return_value=78):
            for idx, (m, n, k, ue8m0, use_bias, use_out) in enumerate(cases):
                with self.subTest(
                    m=m, n=n, k=k, ue8m0=ue8m0, use_bias=use_bias, use_out=use_out
                ):
                    gen = torch.Generator(device="cuda").manual_seed(950 + idx)
                    x = (
                        torch.randn(
                            (m, k), dtype=torch.bfloat16, device="cuda", generator=gen
                        )
                        * 0.5
                    )
                    _, b, _, b_s = _make_block32_inputs(
                        1, n, k, ue8m0=True, seed=960 + idx
                    )
                    bias = (
                        torch.randn(
                            (n,), dtype=torch.bfloat16, device="cuda", generator=gen
                        )
                        * 0.1
                        if use_bias
                        else None
                    )
                    out_buf = (
                        torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
                        if use_out
                        else None
                    )
                    out_hybrid = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                        x,
                        b,
                        [32, 32],
                        b_s,
                        bias=bias,
                        act_scale_ue8m0=ue8m0,
                        output=out_buf,
                        enable_h20_block32_hybrid=True,
                    )
                    if use_out:
                        self.assertIs(out_hybrid, out_buf)
                    out_dg = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                        x,
                        b,
                        [32, 32],
                        b_s,
                        bias=bias,
                        act_scale_ue8m0=ue8m0,
                        enable_h20_block32_hybrid=False,
                    )
                    torch.testing.assert_close(out_hybrid, out_dg, rtol=2e-2, atol=2e-2)

            # K == 32 with tiny inputs (< eps=1e-10) and act_scale_ue8m0=False must keep
            # group-quant's 1e-10 floor (matching DeepGEMM output == 0 rather than 32).
            x_tiny = torch.full((4, 32), 2.0**-55, dtype=torch.bfloat16, device="cuda")
            b_ones = torch.ones((64, 32), dtype=torch.float32, device="cuda").to(
                torch.float8_e4m3fn
            )
            b_s_large = torch.full((2, 1), 2.0**55, dtype=torch.float32, device="cuda")
            out_tiny_hyb = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                x_tiny,
                b_ones,
                [32, 32],
                b_s_large,
                act_scale_ue8m0=False,
                enable_h20_block32_hybrid=True,
            )
            out_tiny_dg = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                x_tiny,
                b_ones,
                [32, 32],
                b_s_large,
                act_scale_ue8m0=False,
                enable_h20_block32_hybrid=False,
            )
            torch.testing.assert_close(out_tiny_hyb, out_tiny_dg, rtol=0, atol=0)

    def test_block32_hybrid_torch_compile_no_dynamic_m_recompile(self):
        from unittest.mock import patch

        from sglang.kernels import arch as arch_module
        from sglang.kernels.ops.gemm import fp8_block32_sm90
        from sglang.srt.layers import deep_gemm_wrapper
        from sglang.srt.layers.quantization import fp8_utils

        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            self.skipTest("Requires JIT DeepGEMM enabled")

        n, k = 576, 5120
        _, b, _, b_s = _make_block32_inputs(1, n, k, ue8m0=True, seed=990)
        compile_count = [0]

        def _counting_backend(gm, example_inputs):
            compile_count[0] += 1
            return gm

        def _linear(x):
            return fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                x,
                b,
                [32, 32],
                b_s,
                act_scale_ue8m0=True,
                enable_h20_block32_hybrid=True,
            )

        orig_arch = arch_module._DEVICE_ARCH
        arch_module._DEVICE_ARCH = None
        torch._dynamo.reset()
        compiled = torch.compile(_linear, backend=_counting_backend, fullgraph=True)
        try:
            with patch.object(fp8_block32_sm90, "_sm_count", return_value=78):
                # Mark M dynamic across [2, 256] (matching piecewise CUDA graph's
                # maybe_mark_dynamic, which avoids PyTorch's 0/1 specialization)
                # spanning both hybrid-Triton (M <= 64) and DeepGEMM (M > 64).
                x0 = (
                    torch.randn(
                        (8, k),
                        dtype=torch.bfloat16,
                        device="cuda",
                        generator=torch.Generator(device="cuda").manual_seed(991),
                    )
                    * 0.5
                )
                torch._dynamo.mark_dynamic(x0, 0, min=2, max=256)
                out0 = compiled(x0)
                ref0 = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                    x0, b, [32, 32], b_s, act_scale_ue8m0=True
                )
                torch.testing.assert_close(out0, ref0, rtol=2e-2, atol=2e-2)

                for m in (2, 16, 32, 64, 128):
                    xm = (
                        torch.randn(
                            (m, k),
                            dtype=torch.bfloat16,
                            device="cuda",
                            generator=torch.Generator(device="cuda").manual_seed(
                                992 + m
                            ),
                        )
                        * 0.5
                    )
                    out_m = compiled(xm)
                    ref_m = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                        xm, b, [32, 32], b_s, act_scale_ue8m0=True
                    )
                    torch.testing.assert_close(out_m, ref_m, rtol=2e-2, atol=2e-2)
        finally:
            if arch_module._DEVICE_ARCH is None:
                arch_module._DEVICE_ARCH = orig_arch
        self.assertEqual(compile_count[0], 1)


if __name__ == "__main__":
    unittest.main()

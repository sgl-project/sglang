"""Correctness, tail-row, PDL/CUDA-graph, validation, and dispatch tests for SM120 128x128 block-FP8 GEMV."""

import unittest
import warnings
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sm120, is_sm120_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _fp32_block128_ref(
    x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    n, k = w.shape
    w_scale_expanded = ws.repeat_interleave(128, dim=0)[:n].repeat_interleave(
        128, dim=1
    )
    w_dequant = w.float() * w_scale_expanded
    return (x.float() @ w_dequant.t()).to(torch.bfloat16)


@unittest.skipIf(
    not is_sm120_supported(),
    "SM120 block-128 FP8 GEMV requires an SM12x CUDA GPU (CUDA >= 12.8)",
)
class TestSm120Fp8Block128Gemv(CustomTestCase):
    def _run_case(self, m: int, n: int, k: int, seed: int = 0, prealloc: bool = False):
        from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
            sm120_fp8_block128_gemv,
        )

        torch.manual_seed(seed)
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.5
        w = (torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        ws = (
            torch.rand(((n + 127) // 128, k // 128), dtype=torch.float32, device="cuda")
            * 0.1
            + 0.01
        ).contiguous()

        out_buf = (
            torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
            if prealloc
            else None
        )
        if prealloc:
            self.assertTrue(torch.isnan(out_buf).all().item())
        out = sm120_fp8_block128_gemv(x, w, ws, out=out_buf)
        if prealloc:
            self.assertEqual(out.data_ptr(), out_buf.data_ptr())
        ref = _fp32_block128_ref(x, w, ws)
        self.assertFalse(torch.isnan(out).any().item(), (m, n, k))
        self.assertFalse(torch.isinf(out).any().item(), (m, n, k))
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)

    def test_qwen_and_deepseek_shapes(self):
        shapes = [
            (1024, 2048),  # shared expert gate_up (k_split=4)
            (2048, 512),  # shared expert down (row_warps=4)
            (2048, 4096),  # out_proj / o_proj
            (4096, 4096),  # dense square (row_warps=8, rows=2)
            (8192, 4096),  # wide projection
            (10240, 2048),  # GQA QKV
            (12288, 2048),  # GDN in_proj_qkvz
        ]
        for n, k in shapes:
            for m in (1, 2, 3, 4):
                self._run_case(m, n, k, seed=m + n)
        # DeepSeek-V3 wide-K shapes within the 47 KB dynamic SMEM budget (M <= 3 for K=7168).
        for m in (1, 2, 3):
            self._run_case(m, 2048, 7168, seed=m + 7168)
        # Small-N M=5..8 domain within 47 KB dynamic SMEM (covers MTP/EAGLE & small decode).
        for n, k in [(1024, 2048), (2048, 512)]:
            for m in (5, 6, 7, 8):
                self._run_case(m, n, k, seed=m * 17 + n)
        # Exact maximum admitted 47 KB dynamic SMEM boundaries (dynamic + 1 KB static <= 48 KB):
        # k_split=1: 4 * 6016 * 2 = 48,128 B; k_split=4: 8 * 2944 * 2 + 256 = 47,360 B.
        self._run_case(4, 2048, 6016, seed=6016)
        self._run_case(8, 1024, 2944, seed=2944)

    def test_tail_n_and_non_multiple_k_blocks(self):
        # Exercises N=1, tail-row clamping under k_split=4 (no __syncthreads deadlock),
        # and K/128 not divisible by 4 or k_split across both M<=4 and M=5..8.
        for n, k in [
            (1, 128),
            (1, 2048),
            (17, 2048),
            (129, 2048),
            (513, 2560),
            (1025, 384),
            (1023, 2176),
            (2050, 128),
            (2050, 640),
            (4099, 1536),
        ]:
            for m in (1, 3, 4):
                self._run_case(m, n, k, seed=n + k + m, prealloc=(m == 3))
        for n, k in [(17, 2176), (513, 2176), (1025, 640)]:
            for m in (5, 8):
                self._run_case(m, n, k, seed=n + k + m, prealloc=True)

    def test_signed_scales_subnormals_zeros_and_tail_nan_isolation(self):
        from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
            sm120_fp8_block128_gemv,
        )

        torch.manual_seed(42)
        m, n, k = 2, 1024, 2048
        x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")

        # Zero weights with arbitrary signed scales.
        w_zero = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device="cuda")
        ws = torch.randn((n // 128, k // 128), dtype=torch.float32, device="cuda")
        out = sm120_fp8_block128_gemv(x, w_zero, ws)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

        # Zero and mixed-zero scales.
        w_rand = (torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        ws_zero = torch.zeros((n // 128, k // 128), dtype=torch.float32, device="cuda")
        out_zero_s = sm120_fp8_block128_gemv(x, w_rand, ws_zero)
        self.assertTrue(torch.equal(out_zero_s, torch.zeros_like(out_zero_s)))

        ws_mixed = ws.clone()
        ws_mixed[::2, ::2] = 0.0
        out_mixed = sm120_fp8_block128_gemv(x, w_rand, ws_mixed)
        ref_mixed = _fp32_block128_ref(x, w_rand, ws_mixed)
        torch.testing.assert_close(out_mixed, ref_mixed, rtol=1e-2, atol=2e-2)

        # FP8 E4M3 subnormals (0x01..0x07, 0x81..0x87).
        sub_codes = torch.tensor(
            [1, 2, 3, 4, 5, 6, 7, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87],
            dtype=torch.uint8,
            device="cuda",
        )
        idx = torch.randint(0, len(sub_codes), (n, k), device="cuda")
        w_sub = sub_codes[idx].view(torch.float8_e4m3fn)
        ws_sub = (
            torch.ones((n // 128, k // 128), dtype=torch.float32, device="cuda") * 4.0
        )
        out_sub = sm120_fp8_block128_gemv(x, w_sub, ws_sub)
        ref_sub = _fp32_block128_ref(x, w_sub, ws_sub)
        torch.testing.assert_close(out_sub, ref_sub, rtol=1e-2, atol=2e-2)

        # Extreme FP8 magnitudes (+-448.0) with small signed scales.
        w_ext = (
            torch.randint(0, 2, (n, k), device="cuda", dtype=torch.float32) * 2 - 1
        ) * 448.0
        w_ext = w_ext.to(torch.float8_e4m3fn)
        ws_small = (
            torch.randn((n // 128, k // 128), dtype=torch.float32, device="cuda") * 1e-4
        )
        out_ext = sm120_fp8_block128_gemv(x, w_ext, ws_small)
        ref_ext = _fp32_block128_ref(x, w_ext, ws_small)
        torch.testing.assert_close(out_ext, ref_ext, rtol=1e-2, atol=2e-2)

        # Tail-row clamping with NaN in row N-1 must not corrupt rows 0..N-2.
        n_tail = 2049  # row0=2048 has r=0 valid, r=1 clamped to N-1=2048
        w_nan = (
            torch.randn((n_tail, k), dtype=torch.bfloat16, device="cuda") * 0.5
        ).to(torch.float8_e4m3fn)
        w_nan_u8 = w_nan.view(torch.uint8)
        w_nan_u8[-1, 0] = 0x7F  # FP8 E4M3 NaN on last row
        ws_tail = torch.ones(
            ((n_tail + 127) // 128, k // 128), dtype=torch.float32, device="cuda"
        )
        out_nan = sm120_fp8_block128_gemv(x, w_nan, ws_tail)
        self.assertTrue(torch.isnan(out_nan[:, -1]).all().item())
        self.assertFalse(torch.isnan(out_nan[:, :-1]).any().item())
        ref_clean = _fp32_block128_ref(x, w_nan[:-1], ws_tail)
        torch.testing.assert_close(out_nan[:, :-1], ref_clean, rtol=1e-2, atol=2e-2)

        # 2B-aligned (non-16B-aligned) contiguous out must succeed.
        out_2b = torch.full(
            (m * n + 1,), float("nan"), dtype=torch.bfloat16, device="cuda"
        )[1:].view(m, n)
        self.assertTrue(out_2b.is_contiguous())
        self.assertNotEqual(out_2b.data_ptr() % 16, 0)
        self.assertTrue(torch.isnan(out_2b).all().item())
        sm120_fp8_block128_gemv(x, w_rand, ws, out=out_2b)
        torch.testing.assert_close(
            out_2b, _fp32_block128_ref(x, w_rand, ws), rtol=1e-2, atol=2e-2
        )

    def test_validation_rejects_invalid_inputs(self):
        from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
            sm120_fp8_block128_gemv,
        )

        x = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
        w = torch.zeros((1024, 2048), dtype=torch.float8_e4m3fn, device="cuda")
        ws = torch.ones((1024 // 128, 2048 // 128), dtype=torch.float32, device="cuda")

        # M out of range (0 and 9)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x[:0], w, ws)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((9, 2048), dtype=torch.bfloat16, device="cuda"), w, ws
            )
        # K not multiple of 128
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((1, 192), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((1024, 192), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((8, 1), dtype=torch.float32, device="cuda"),
            )
        # Wrong ws rows for non-multiple N
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                x,
                torch.zeros((129, 2048), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((1, 16), dtype=torch.float32, device="cuda"),
            )
        # Non-contiguous x, w, ws, and out
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((2048, 2), dtype=torch.bfloat16, device="cuda").t(), w, ws
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((2, 2049), dtype=torch.bfloat16, device="cuda")[:, 1:],
                w,
                ws,
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                x,
                torch.zeros((2048, 1024), dtype=torch.float8_e4m3fn, device="cuda").t(),
                ws,
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                x, w, torch.ones((16, 8), dtype=torch.float32, device="cuda").t()
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                x,
                w,
                ws,
                out=torch.empty((1024, 2), dtype=torch.bfloat16, device="cuda").t(),
            )
        # Contiguous 16B misalignment on x and w (isolates ensure_alignment(16))
        x_bad = torch.randn(2 * 2048 + 1, dtype=torch.bfloat16, device="cuda")[1:].view(
            2, 2048
        )
        self.assertTrue(x_bad.is_contiguous())
        self.assertNotEqual(x_bad.data_ptr() % 16, 0)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x_bad, w, ws)

        w_bad = (
            torch.zeros(1024 * 2048 + 1, dtype=torch.uint8, device="cuda")[1:]
            .view(1024, 2048)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w_bad.is_contiguous())
        self.assertNotEqual(w_bad.data_ptr() % 16, 0)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x, w_bad, ws)

        # Wrong dtypes, wrong out shape, CPU tensor, and exact/partial x/out aliasing
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x.to(torch.float16), w, ws)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x, w, ws.to(torch.float16))
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                x,
                w,
                ws,
                out=torch.empty((2, 512), dtype=torch.bfloat16, device="cuda"),
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x.cpu(), w.cpu(), ws.cpu())
        w_sq = torch.zeros((2048, 2048), dtype=torch.float8_e4m3fn, device="cuda")
        ws_sq = torch.ones((16, 16), dtype=torch.float32, device="cuda")
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(x, w_sq, ws_sq, out=x)
        ov_buf = torch.randn(2 * 2048 + 16, dtype=torch.bfloat16, device="cuda")
        # Both directions of partial overlap: out_begin > x_begin and x_begin > out_begin.
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                ov_buf[: 2 * 2048].view(2, 2048),
                w_sq,
                ws_sq,
                out=ov_buf[1 : 1 + 2 * 2048].view(2, 2048),
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                ov_buf[8 : 8 + 2 * 2048].view(2, 2048),
                w_sq,
                ws_sq,
                out=ov_buf[: 2 * 2048].view(2, 2048),
            )

        # Dynamic SMEM overflow (> 47 KB): k_split=1 (49,152 B) and k_split=4 (49,408 B)
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((4, 6144), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((2048, 6144), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((16, 48), dtype=torch.float32, device="cuda"),
            )
        with self.assertRaises(RuntimeError):
            sm120_fp8_block128_gemv(
                torch.randn((8, 3072), dtype=torch.bfloat16, device="cuda"),
                torch.zeros((1024, 3072), dtype=torch.float8_e4m3fn, device="cuda"),
                torch.ones((8, 24), dtype=torch.float32, device="cuda"),
            )

    def test_cuda_graph_pdl_chain_and_non_default_stream(self):
        from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
            sm120_fp8_block128_gemv,
        )

        # Chain producer -> GEMV1 (k_split=4) -> GEMV2 (row_warps=4) -> GEMV3 (row_warps=8, rows=2)
        # -> consumer inside a CUDA graph captured and replayed on a non-default stream
        # to stress coherent non-.nc x loads across PDLWaitPrimary / PDLTriggerSecondary.
        for m in (1, 4, 8):
            torch.manual_seed(100 + m)
            raw_in = torch.randn((m, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
            x_buf = torch.empty_like(raw_in)
            w1 = (
                torch.randn((1024, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
            ).to(torch.float8_e4m3fn)
            ws1 = (
                torch.rand((8, 16), dtype=torch.float32, device="cuda") * 0.1 + 0.01
            ).contiguous()
            mid1 = torch.empty((m, 1024), dtype=torch.bfloat16, device="cuda")
            w2 = (
                torch.randn((2048, 1024), dtype=torch.bfloat16, device="cuda") * 0.5
            ).to(torch.float8_e4m3fn)
            ws2 = (
                torch.rand((16, 8), dtype=torch.float32, device="cuda") * 0.1 + 0.01
            ).contiguous()
            mid2 = torch.empty((m, 2048), dtype=torch.bfloat16, device="cuda")
            w3 = (
                torch.randn((4096, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
            ).to(torch.float8_e4m3fn)
            ws3 = (
                torch.rand((32, 16), dtype=torch.float32, device="cuda") * 0.1 + 0.01
            ).contiguous()
            out = torch.empty((m, 4096), dtype=torch.bfloat16, device="cuda")
            final = torch.empty_like(out)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.mul(raw_in, 1.5, out=x_buf)
                sm120_fp8_block128_gemv(x_buf, w1, ws1, out=mid1)
                sm120_fp8_block128_gemv(mid1, w2, ws2, out=mid2)
                sm120_fp8_block128_gemv(mid2, w3, ws3, out=out)
                torch.add(out, 0.25, out=final)
            stream.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                torch.mul(raw_in, 1.5, out=x_buf)
                sm120_fp8_block128_gemv(x_buf, w1, ws1, out=mid1)
                sm120_fp8_block128_gemv(mid1, w2, ws2, out=mid2)
                sm120_fp8_block128_gemv(mid2, w3, ws3, out=out)
                torch.add(out, 0.25, out=final)

            for _ in range(5):
                raw_in.normal_(0.0, 0.5)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    g.replay()
                stream.synchronize()
                ref_mid1 = _fp32_block128_ref(
                    (raw_in * 1.5).to(torch.bfloat16), w1, ws1
                )
                ref_mid2 = _fp32_block128_ref(ref_mid1, w2, ws2)
                ref_final = _fp32_block128_ref(ref_mid2, w3, ws3) + 0.25
                torch.testing.assert_close(final, ref_final, rtol=3e-2, atol=5e-2)

    def test_live_dispatch_parity_and_torch_compile_safety(self):
        from sglang.kernels.ops.gemm.sm120_fp8_block128_gemv import (
            sm120_fp8_block128_gemv,
        )
        from sglang.srt.layers.quantization import fp8_utils

        torch.manual_seed(7)
        x = torch.randn((1, 2, 2048), dtype=torch.bfloat16, device="cuda") * 0.5
        w = (torch.randn((1024, 2048), dtype=torch.bfloat16, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
        ws = (
            torch.rand((8, 16), dtype=torch.float32, device="cuda") * 0.1 + 0.01
        ).contiguous()
        bias = torch.randn((1024,), dtype=torch.bfloat16, device="cuda") * 0.1

        with (
            envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(False),
            mock.patch.object(
                fp8_utils,
                "sm120_fp8_block128_gemv",
                wraps=fp8_utils.sm120_fp8_block128_gemv,
            ) as spy_off,
        ):
            out_cutlass = fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                x, w, [128, 128], ws, bias=bias
            )
        self.assertEqual(spy_off.call_count, 0)

        if is_sm120():
            # Forbid silent fallback to quant+CUTLASS during live SM120 E2E check.
            def _forbid_fallback(*args, **kwargs):
                raise AssertionError(
                    "Unexpected CUTLASS fallback during live SM120 GEMV E2E"
                )

            with (
                envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(True),
                mock.patch.object(
                    fp8_utils,
                    "sm120_fp8_block128_gemv",
                    wraps=fp8_utils.sm120_fp8_block128_gemv,
                ) as spy_on,
                mock.patch.object(
                    fp8_utils,
                    "sglang_per_token_group_quant_fp8_row_padded",
                    side_effect=_forbid_fallback,
                ),
                mock.patch.object(
                    fp8_utils,
                    "fp8_blockwise_scaled_mm",
                    side_effect=_forbid_fallback,
                    create=True,
                ),
            ):
                out_gemv = fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                    x, w, [128, 128], ws, bias=bias
                )
            self.assertEqual(spy_on.call_count, 1)
            ref = _fp32_block128_ref(x.view(-1, 2048), w, ws).view(1, 2, 1024) + bias
            torch.testing.assert_close(out_gemv, ref, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(out_gemv, out_cutlass, rtol=5e-2, atol=1e-1)
        else:
            with (
                envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(True),
                mock.patch.object(
                    fp8_utils,
                    "sm120_fp8_block128_gemv",
                    wraps=fp8_utils.sm120_fp8_block128_gemv,
                ) as spy_on,
            ):
                out_gemv = fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                    x, w, [128, 128], ws, bias=bias
                )
            # Auto-dispatch is restricted to exact sm_120 ((12, 0)); sm_121 falls
            # back bit-identically to CUTLASS while direct-op tests remain active.
            self.assertEqual(spy_on.call_count, 0)
            self.assertTrue(torch.equal(out_gemv, out_cutlass))

        # torch.compile(fullgraph=True, dynamic=True) must capture our registered
        # custom op into 1 FX graph across dynamic M without graph breaks or
        # recompilations, and must trace the real dispatch entrypoint cleanly
        # without touching lru_cache device probes.
        captured_graphs = []

        def _capture_gemv(gm, example_inputs):
            captured_graphs.append(gm)
            return gm

        dispatch_graphs = []

        def _capture_dispatch(gm, example_inputs):
            dispatch_graphs.append(gm)
            return gm

        torch._dynamo.reset()
        try:
            compiled_gemv_fx = torch.compile(
                sm120_fp8_block128_gemv,
                backend=_capture_gemv,
                fullgraph=True,
                dynamic=True,
            )
            for m_dyn in (2, 4, 8):
                x_dyn = (
                    torch.randn((m_dyn, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.5
                )
                out_fx = compiled_gemv_fx(x_dyn, w, ws)
                torch.testing.assert_close(
                    out_fx, _fp32_block128_ref(x_dyn, w, ws), rtol=1e-2, atol=2e-2
                )
            self.assertEqual(len(captured_graphs), 1)
            self.assertTrue(
                any(
                    "sm120_fp8_block128_gemv" in str(node.target)
                    for node in captured_graphs[0].graph.nodes
                )
            )

            @torch.compile(fullgraph=True, dynamic=True)
            def compiled_gemv(inp, weight, scale):
                return sm120_fp8_block128_gemv(inp, weight, scale)

            for m_dyn in (1, 2, 4, 8):
                x_dyn = (
                    torch.randn((m_dyn, 2048), dtype=torch.bfloat16, device="cuda")
                    * 0.5
                )
                out_compiled = compiled_gemv(x_dyn, w, ws)
                torch.testing.assert_close(
                    out_compiled,
                    _fp32_block128_ref(x_dyn, w, ws),
                    rtol=1e-2,
                    atol=2e-2,
                )

            with (
                envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_GEMV.override(True),
                warnings.catch_warnings(record=True) as caught_warnings,
            ):
                warnings.simplefilter("always")
                compiled_dispatch_fx = torch.compile(
                    lambda inp, weight, scale, b: (
                        fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                            inp, weight, [128, 128], scale, bias=b
                        )
                    ),
                    backend=_capture_dispatch,
                    fullgraph=True,
                    dynamic=True,
                )
                for m_dyn in (4, 8, 12):
                    x_dyn = (
                        torch.randn(
                            (1, m_dyn, 2048), dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.5
                    )
                    out_disp = compiled_dispatch_fx(x_dyn, w, ws, bias)
                    ref_dyn = (
                        _fp32_block128_ref(x_dyn.view(-1, 2048), w, ws).view(
                            1, m_dyn, 1024
                        )
                        + bias
                    )
                    torch.testing.assert_close(out_disp, ref_dyn, rtol=5e-2, atol=1e-1)
                self.assertEqual(len(dispatch_graphs), 1)
                self.assertFalse(
                    any(
                        "sm120_fp8_block128_gemv" in str(node.target)
                        for node in dispatch_graphs[0].graph.nodes
                    )
                )
                gemv_lru_warnings = [
                    str(item.message)
                    for item in caught_warnings
                    if "lru_cache" in str(item.message)
                    and (
                        "is_sm120" in str(item.message)
                        or "_use_sm120_fp8_block128_gemv" in str(item.message)
                    )
                ]
                self.assertEqual(gemv_lru_warnings, [])

                @torch.compile(fullgraph=True, dynamic=True)
                def compiled_dispatch(inp, weight, scale, b):
                    return fp8_utils.cutlass_w8a8_block_fp8_linear_with_fallback(
                        inp, weight, [128, 128], scale, bias=b
                    )

                for m_dyn in (2, 4, 12):
                    x_dyn = (
                        torch.randn(
                            (1, m_dyn, 2048), dtype=torch.bfloat16, device="cuda"
                        )
                        * 0.5
                    )
                    out_disp_compiled = compiled_dispatch(x_dyn, w, ws, bias)
                    ref_dyn = (
                        _fp32_block128_ref(x_dyn.view(-1, 2048), w, ws).view(
                            1, m_dyn, 1024
                        )
                        + bias
                    )
                    torch.testing.assert_close(
                        out_disp_compiled, ref_dyn, rtol=5e-2, atol=1e-1
                    )
        finally:
            torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()

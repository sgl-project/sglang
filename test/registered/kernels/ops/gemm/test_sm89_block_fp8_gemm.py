"""Tests for SM89 (Ada Lovelace) block-wise FP8 GEMV and Triton Split-K/SWAP_AB paths."""

import unittest
from unittest import mock

import torch
import triton

from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_triton
from sglang.kernels.ops.gemm.hopper_fp8_block_gemv import (
    hopper_fp8_block_gemv,
    use_hopper_fp8_block_gemv,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-large")

BLOCK = [128, 128]


def _is_sm89_or_sm90() -> bool:
    return (
        torch.version.hip is None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((8, 9), (9, 0))
    )


def _dequant_fp32_ref(
    xq: torch.Tensor, xs: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor
) -> torch.Tensor:
    m, k = xq.shape
    n = wq.shape[0]
    bk = 128
    bn = 128
    x_fp32 = (xq.float().view(m, k // bk, bk) * xs.unsqueeze(-1)).view(m, k)
    ws_n = ws.repeat_interleave(bn, dim=0)[:n]
    ws_expanded = ws_n.repeat_interleave(bk, dim=1)[:, :k]
    w_fp32 = wq.float() * ws_expanded
    return x_fp32 @ w_fp32.t()


@unittest.skipIf(not _is_sm89_or_sm90(), "Requires SM89 or SM90 CUDA GPU")
class TestSm89BlockFp8Gemm(CustomTestCase):
    def _make_inputs(self, m: int, n: int, k: int, seed: int = 0):
        torch.manual_seed(seed)
        x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) * 0.5
        wq = (
            (torch.randn((n, k), device="cuda", dtype=torch.float32) * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        ws = (
            torch.rand(
                (triton.cdiv(n, 128), k // 128), device="cuda", dtype=torch.float32
            )
            * 0.1
            + 0.01
        )
        xq, xs = sglang_per_token_group_quant_fp8(x, 128)
        return x, xq, xs.contiguous(), wq, ws

    def test_block_gemv_accuracy_and_tail_rows(self):
        cases = [
            (1, 4096, 4096),
            (4, 6144, 4096),
            (8, 24576, 4096),
            (16, 1536, 4096),
            (8, 8192, 6144),
            # Tail rows (N not divisible by 32 or 128)
            (1, 144, 512),
            (4, 4112, 4096),
        ]
        for idx, (m, n, k) in enumerate(cases):
            _, xq, xs, wq, ws = self._make_inputs(m, n, k, seed=idx)
            out = hopper_fp8_block_gemv(xq, xs, wq, ws)
            ref = _dequant_fp32_ref(xq, xs, wq, ws)
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.9999, (m, n, k, cos))
            self.assertFalse(torch.isnan(out).any().item(), (m, n, k))

    def test_triton_splitk_and_swap_ab_accuracy(self):
        cases = [
            (1, 4096, 12288),
            (8, 4096, 12288),
            (16, 4096, 12288),
            (32, 4096, 12288),
            (32, 4096, 4096),
            (64, 6144, 4096),
            # Non-divisible N
            (4, 4112, 12288),
        ]
        for idx, (m, n, k) in enumerate(cases):
            _, xq, xs, wq, ws = self._make_inputs(m, n, k, seed=100 + idx)
            out = w8a8_block_fp8_matmul_triton(
                xq, wq, xs, ws, BLOCK, output_dtype=torch.bfloat16
            )
            ref = _dequant_fp32_ref(xq, xs, wq, ws)
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.9999, (m, n, k, cos))
            self.assertFalse(torch.isnan(out).any().item(), (m, n, k))

    def test_triton_linear_dispatch_bias_fp16_and_cudagraph(self):
        for m, n, k in [(1, 4096, 4096), (8, 4096, 12288), (16, 6144, 4096)]:
            x, xq, xs, wq, ws = self._make_inputs(m, n, k, seed=200 + m)
            bias = torch.randn((n,), device="cuda", dtype=torch.bfloat16) * 0.1
            out = triton_w8a8_block_fp8_linear(x, wq, BLOCK, ws, bias=bias)
            ref = _dequant_fp32_ref(xq, xs, wq, ws) + bias.float()
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.999, (m, n, k, cos))

        # fp16 input must stay on Triton path and return fp16
        x_fp16 = torch.randn((4, 4096), device="cuda", dtype=torch.float16) * 0.5
        _, _, _, wq, ws = self._make_inputs(4, 4096, 4096, seed=300)
        out_fp16 = triton_w8a8_block_fp8_linear(x_fp16, wq, BLOCK, ws)
        self.assertEqual(out_fp16.dtype, torch.float16)

        # CUDA Graph capture & replay on SM89 GEMV + Split-K
        for n, k in [(4096, 4096), (4096, 12288)]:
            x, _, _, wq, ws = self._make_inputs(4, n, k, seed=400)
            eager = triton_w8a8_block_fp8_linear(x, wq, BLOCK, ws)
            # Warmup before capture
            _ = triton_w8a8_block_fp8_linear(x, wq, BLOCK, ws)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                captured = triton_w8a8_block_fp8_linear(x, wq, BLOCK, ws)
            g.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, eager, rtol=1e-2, atol=1e-2)

    def test_predicate_preserves_shape_and_hip_guards(self):
        # M=16 stays restricted to N <= 1536; M <= 8 allows all N
        self.assertFalse(use_hopper_fp8_block_gemv(16, 4096, 4096, BLOCK))
        self.assertTrue(use_hopper_fp8_block_gemv(16, 1536, 4096, BLOCK))
        self.assertTrue(use_hopper_fp8_block_gemv(8, 24576, 4096, BLOCK))
        # K > 6144 falls back to Triton Split-K
        self.assertFalse(use_hopper_fp8_block_gemv(1, 4096, 12288, BLOCK))
        # HIP/ROCm must be excluded even when torch.cuda.is_available() is True
        with mock.patch.object(torch.version, "hip", "6.3.0"):
            self.assertFalse(use_hopper_fp8_block_gemv(1, 4096, 4096, BLOCK))

    def test_smem_limits_cached_per_device(self):
        from types import SimpleNamespace

        import sglang.kernels.ops.gemm.hopper_fp8_block_gemv as gemv_mod

        fake_props = {
            0: SimpleNamespace(
                multi_processor_count=128,
                shared_memory_per_multiprocessor=100 * 1024,
                shared_memory_per_block_optin=64 * 1024,
            ),
            1: SimpleNamespace(
                multi_processor_count=132,
                shared_memory_per_multiprocessor=228 * 1024,
                shared_memory_per_block_optin=227 * 1024,
            ),
        }
        caches = (
            gemv_mod._sm_count,
            gemv_mod._smem_per_sm,
            gemv_mod._max_smem_per_block_optin,
            gemv_mod._select_config,
            gemv_mod._fits_smem,
        )
        for cache in caches:
            cache.cache_clear()
        try:
            with (
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch(
                    "torch.cuda.get_device_properties",
                    side_effect=lambda idx: fake_props[idx],
                ),
            ):
                self.assertEqual(gemv_mod._sm_count(0), 128)
                self.assertEqual(gemv_mod._sm_count(1), 132)
                self.assertEqual(gemv_mod._smem_per_sm(0), 100 * 1024)
                self.assertEqual(gemv_mod._smem_per_sm(1), 135 * 1024)
                self.assertEqual(gemv_mod._max_smem_per_block_optin(0), 64 * 1024)
                self.assertEqual(gemv_mod._max_smem_per_block_optin(1), 227 * 1024)
                # M=16, N=1536, K=4096 needs 76032 B (> 64 KB on dev 0, <= 227 KB on dev 1)
                self.assertFalse(
                    use_hopper_fp8_block_gemv(
                        16,
                        1536,
                        4096,
                        BLOCK,
                        device=torch.device("cuda:0"),
                    )
                )
                self.assertTrue(
                    use_hopper_fp8_block_gemv(
                        16,
                        1536,
                        4096,
                        BLOCK,
                        device=torch.device("cuda:1"),
                    )
                )
        finally:
            for cache in caches:
                cache.cache_clear()

    def test_sm89_split_k_heuristic_avoids_small_k_overhead(self):
        from sglang.kernels.ops.gemm.fp8_kernel import _select_sm89_triton_config

        for sm_count in (128, 142):  # RTX 4090 and L40S
            # K <= 6144 must skip Split-K to avoid the reduce launch overhead.
            for m, n, k in [
                (16, 4096, 6144),
                (32, 4096, 4096),
                (64, 4096, 4096),
            ]:
                cfg = _select_sm89_triton_config(m, n, k, 128, sm_count)
                self.assertEqual(cfg.get("SPLIT_K", 1), 1)
            # M > 32 keeps bn=128 to preserve arithmetic intensity.
            cfg_64k4 = _select_sm89_triton_config(64, 4096, 4096, 128, sm_count)
            self.assertEqual(cfg_64k4["BLOCK_SIZE_N"], 128)
            cfg_64k12 = _select_sm89_triton_config(64, 4096, 12288, 128, sm_count)
            self.assertEqual(cfg_64k12["BLOCK_SIZE_N"], 128)
            # Large-K narrow-M shapes enable consistent Split-K on both 4090 & L40S.
            for m, n, k, expected in [
                (1, 4096, 12288, 4),
                (16, 4096, 12288, 4),
                (1, 4096, 16384, 4),
                (1, 2048, 12288, 8),
            ]:
                cfg = _select_sm89_triton_config(m, n, k, 128, sm_count)
                self.assertEqual(cfg.get("SPLIT_K", 1), expected)

    def test_sm89_dispatch_under_mocked_platform(self):
        """Exercise SM89 dispatch branches even when CI runs on SM90 (H100)."""
        from types import SimpleNamespace

        fake_sm89 = SimpleNamespace(
            is_cuda=True, is_sm90=False, device_capability=(8, 9)
        )
        x_gemv, xq_gemv, xs_gemv, wq_gemv, ws_gemv = self._make_inputs(
            4, 4096, 4096, seed=600
        )
        x_triton, _, _, wq_triton, ws_triton = self._make_inputs(
            4, 4096, 12288, seed=601
        )
        with (
            mock.patch(
                "sglang.srt.layers.quantization.fp8_utils.get_platform",
                return_value=fake_sm89,
            ),
            mock.patch(
                "sglang.kernels.ops.gemm.fp8_kernel.get_platform",
                return_value=fake_sm89,
            ),
            mock.patch(
                "sglang.kernels.ops.gemm.fp8_kernel.get_w8a8_block_fp8_configs",
                return_value=None,
            ),
            mock.patch(
                "sglang.srt.layers.quantization.fp8_utils.hopper_fp8_block_gemv",
                wraps=hopper_fp8_block_gemv,
            ) as spy_gemv,
        ):
            out_gemv = triton_w8a8_block_fp8_linear(x_gemv, wq_gemv, BLOCK, ws_gemv)
            self.assertEqual(spy_gemv.call_count, 1)
            self.assertEqual(out_gemv.shape, (4, 4096))

            out_triton = triton_w8a8_block_fp8_linear(
                x_triton, wq_triton, BLOCK, ws_triton
            )
            self.assertEqual(spy_gemv.call_count, 1)
            self.assertEqual(out_triton.shape, (4, 4096))

            # Non-contiguous weight_scale or input_scale must fall back cleanly to Triton.
            ws_noncontig = ws_gemv.t().contiguous().t()
            self.assertFalse(ws_noncontig.is_contiguous())
            out_ws_fallback = triton_w8a8_block_fp8_linear(
                x_gemv, wq_gemv, BLOCK, ws_noncontig
            )
            self.assertEqual(spy_gemv.call_count, 1)
            torch.testing.assert_close(out_ws_fallback, out_gemv, rtol=1e-2, atol=1e-2)

            xs_noncontig = xs_gemv.t().contiguous().t()
            self.assertFalse(xs_noncontig.is_contiguous())
            out_xs_fallback = triton_w8a8_block_fp8_linear(
                xq_gemv, wq_gemv, BLOCK, ws_gemv, input_scale=xs_noncontig
            )
            self.assertEqual(spy_gemv.call_count, 1)
            torch.testing.assert_close(out_xs_fallback, out_gemv, rtol=1e-2, atol=1e-2)

            # Explicit --fp8-gemm-backend triton must bypass the GEMV shortcut.
            with mock.patch(
                "sglang.srt.layers.quantization.fp8_utils.get_fp8_gemm_runner_backend",
                return_value=SimpleNamespace(is_auto=lambda: False),
            ):
                out_forced_triton = triton_w8a8_block_fp8_linear(
                    x_gemv, wq_gemv, BLOCK, ws_gemv
                )
            self.assertEqual(spy_gemv.call_count, 1)
            self.assertEqual(out_forced_triton.shape, (4, 4096))

    def test_batch_invariant_mode_skips_block_gemv(self):
        x, _, _, wq, ws = self._make_inputs(4, 4096, 4096, seed=500)
        with (
            mock.patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                return_value=True,
            ),
            mock.patch(
                "sglang.srt.layers.quantization.fp8_utils.hopper_fp8_block_gemv"
            ) as mock_gemv,
        ):
            out = triton_w8a8_block_fp8_linear(x, wq, BLOCK, ws)
            mock_gemv.assert_not_called()
            self.assertEqual(out.shape, (4, 4096))


if __name__ == "__main__":
    unittest.main()

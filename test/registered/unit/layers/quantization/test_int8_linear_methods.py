"""Numerics for the INT8 dense-linear methods.

Real layer path vs a dequantized-reference matmul, in two formats:
channel W8A8 (W8A8Int8LinearMethod, per-channel weight scale + dynamic
per-token int8 activations) and blockwise (BlockInt8LinearMethod,
(128, 128) block weight scale).
"""

import unittest
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.int8_utils as int8_utils_mod
from sglang.kernels.ops.gemm.int8_kernel import w8a8_block_int8_matmul
from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config
from sglang.srt.layers.quantization.int8_utils import apply_w8a8_block_int8_linear
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.layer_ut_utils import (
    assert_output_close,
    init_single_process_dist,
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-large-amd")

INT8_MAX = 127.0

# (M, N, K); channel int8 has no block-alignment constraints.
CHANNEL_SHAPES = [
    (64, 512, 512),
    (5, 160, 336),
    (128, 1024, 1024),
]

# (M, N, K), N and K multiples of the (128, 128) weight block.
BLOCK_SHAPES = [
    (64, 512, 512),
    (5, 384, 896),
    (128, 1024, 1024),
]


def _quantize_int8_channel(w: torch.Tensor):
    """Per-output-channel symmetric int8; returns checkpoint-format
    (w_int8 [N, K], scale fp32 [N, 1]) and the dequant reference."""
    amax = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / INT8_MAX
    w_int8 = torch.round(w.float() / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    w_dequant = w_int8.float() * scale
    return w_int8, scale, w_dequant


def _quantize_int8_block(w: torch.Tensor, block: int = 128):
    """Per (block, block) tile symmetric int8; returns checkpoint-format
    (w_int8 [N, K], scale_inv fp32 [N/block, K/block]) and the dequant reference."""
    n, k = w.shape
    tiles = w.float().reshape(n // block, block, k // block, block)
    amax = tiles.abs().amax(dim=(1, 3)).clamp(min=1e-12)
    scale = amax / INT8_MAX
    w_int8 = (
        torch.round(tiles / scale[:, None, :, None])
        .clamp(-INT8_MAX, INT8_MAX)
        .to(torch.int8)
    )
    w_dequant = (w_int8.float() * scale[:, None, :, None]).reshape(n, k)
    return w_int8.reshape(n, k), scale, w_dequant


class _Int8LinearCheck(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def _check(self, shapes, build_layer):
        torch.manual_seed(7)
        for m, n, k in shapes:
            with self.subTest(shape=(m, n, k)):
                layer, w_dequant = build_layer(n, k)
                layer.quant_method.process_weights_after_loading(layer)

                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16) / 10
                out, _ = layer(x)

                ref = x.float() @ w_dequant.T
                # atol absorbs the dynamic per-token int8 activation quant,
                # which the reference does not mirror.
                assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)


@unittest.skipIf(
    get_device_sm() >= 100, "sgl-kernel int8_scaled_mm has no SM100+ kernel"
)
class TestW8A8Int8Linear(_Int8LinearCheck):
    @staticmethod
    def _build_layer(n: int, k: int):
        layer = make_tp1_column_parallel_linear(W8A8Int8Config({}), n, k)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
        w_int8, scale, w_dequant = _quantize_int8_channel(w)
        load_linear_weights(layer, weight=w_int8, weight_scale=scale)
        return layer, w_dequant

    def test_channel(self):
        self._check(CHANNEL_SHAPES, self._build_layer)


class TestBlockInt8Linear(_Int8LinearCheck):
    @staticmethod
    def _build_layer(n: int, k: int):
        quant_config = BlockInt8Config(
            is_checkpoint_int8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        layer = make_tp1_column_parallel_linear(quant_config, n, k)
        w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / 10
        w_int8, scale_inv, w_dequant = _quantize_int8_block(w)
        load_linear_weights(layer, weight=w_int8, weight_scale_inv=scale_inv)
        return layer, w_dequant

    def test_block(self):
        self._check(BLOCK_SHAPES, self._build_layer)

    def test_fused_bias_epilogue_and_empty_m(self):
        device = torch.device("cuda")
        torch.manual_seed(3)
        block_size = [128, 128]
        n, k = 384, 512
        w_fp = torch.randn((n, k), device=device, dtype=torch.bfloat16) / 8
        w_int8, w_scale, w_deq = _quantize_int8_block(w_fp)

        empty_x = torch.empty((0, k), device=device, dtype=torch.bfloat16)
        empty_bias = torch.randn((n,), device=device, dtype=torch.bfloat16)
        out_empty = apply_w8a8_block_int8_linear(
            empty_x, w_int8, block_size, w_scale, bias=empty_bias
        )
        self.assertEqual(tuple(out_empty.shape), (0, n))
        self.assertEqual(out_empty.dtype, torch.bfloat16)

        for dtype in (torch.bfloat16, torch.float16):
            for bias_dtype in (dtype, torch.float32):
                for m_shape in ((1, k), (5, k), (17, k), (2, 3, k), (64, k)):
                    with self.subTest(
                        dtype=dtype, bias_dtype=bias_dtype, m_shape=m_shape
                    ):
                        x = torch.randn(m_shape, device=device, dtype=dtype) / 8
                        bias = torch.randn((n,), device=device, dtype=bias_dtype)
                        out = apply_w8a8_block_int8_linear(
                            x, w_int8, block_size, w_scale, bias=bias
                        )
                        ref = (
                            x.reshape(-1, k).float() @ w_deq.T + bias.float()[None, :]
                        ).reshape(*m_shape[:-1], n)
                        self.assertEqual(out.dtype, dtype)
                        torch.testing.assert_close(
                            out.float(), ref, rtol=5e-2, atol=1e-1
                        )

    def test_quant_dispatch_alignment_and_fallback(self):
        device = torch.device("cuda")
        torch.manual_seed(9)
        block_size = [128, 128]
        n, k = 256, 256
        w_fp = torch.randn((n, k), device=device, dtype=torch.bfloat16) / 8
        w_int8, w_scale, w_deq = _quantize_int8_block(w_fp)

        # Aligned 32B input -> takes fast sglang_per_token_group_quant_int8.
        x_aligned = torch.randn((8, k), device=device, dtype=torch.bfloat16) / 8
        self.assertEqual(x_aligned.data_ptr() % 32, 0)
        with patch.object(
            int8_utils_mod,
            "per_token_group_quant_int8",
            side_effect=AssertionError("expected fast group quant"),
        ):
            out_fast = apply_w8a8_block_int8_linear(
                x_aligned, w_int8, block_size, w_scale
            )
        ref = x_aligned.float() @ w_deq.T
        torch.testing.assert_close(out_fast.float(), ref, rtol=5e-2, atol=1e-1)

        # 2B-shifted view -> falls back to Triton group quant.
        buf = torch.randn((8 * k + 16,), device=device, dtype=torch.bfloat16) / 8
        shift = 1 if (buf[1:].data_ptr() % 32 != 0) else 2
        x_unaligned = buf[shift : shift + 8 * k].view(8, k)
        self.assertNotEqual(x_unaligned.data_ptr() % 32, 0)
        with patch.object(
            int8_utils_mod,
            "sglang_per_token_group_quant_int8",
            side_effect=AssertionError("expected Triton fallback on unaligned ptr"),
        ):
            out_fallback = apply_w8a8_block_int8_linear(
                x_unaligned, w_int8, block_size, w_scale
            )
        ref_u = x_unaligned.float() @ w_deq.T
        torch.testing.assert_close(out_fallback.float(), ref_u, rtol=5e-2, atol=1e-1)

        # Direct w8a8_block_int8_matmul matches with and without fused bias.
        xq, xs = int8_utils_mod.per_token_group_quant_int8(x_aligned, block_size[1])
        bias = torch.randn((n,), device=device, dtype=torch.bfloat16)
        c_no_bias = w8a8_block_int8_matmul(
            xq, w_int8, xs, w_scale, block_size, output_dtype=torch.bfloat16
        )
        c_fused = w8a8_block_int8_matmul(
            xq, w_int8, xs, w_scale, block_size, output_dtype=torch.bfloat16, bias=bias
        )
        torch.testing.assert_close(
            c_fused.float(),
            c_no_bias.float() + bias.float()[None, :],
            rtol=2e-2,
            atol=2e-2,
        )

    def test_fused_bias_near_cancellation(self):
        device = torch.device("cuda")
        torch.manual_seed(11)
        block_size = [128, 128]
        m, n, k = 8, 256, 256
        w_fp = torch.randn((n, k), device=device, dtype=torch.bfloat16)
        w_int8, w_scale, _ = _quantize_int8_block(w_fp)

        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype):
                x = torch.randn((m, k), device=device, dtype=dtype) * 2.0
                xq, xs = int8_utils_mod.per_token_group_quant_int8(x, block_size[1])
                mm_fp32 = w8a8_block_int8_matmul(
                    xq, w_int8, xs, w_scale, block_size, output_dtype=torch.float32
                )
                bias = (-mm_fp32[0] + 0.05).to(dtype)

                c_fused = w8a8_block_int8_matmul(
                    xq, w_int8, xs, w_scale, block_size, output_dtype=dtype, bias=bias
                )
                c_unfused = (
                    w8a8_block_int8_matmul(
                        xq, w_int8, xs, w_scale, block_size, output_dtype=dtype
                    )
                    + bias
                )
                ref_fp32 = mm_fp32 + bias.float()[None, :]

                self.assertTrue(torch.isfinite(c_fused).all())
                torch.testing.assert_close(
                    c_fused, ref_fp32.to(dtype), rtol=1e-2, atol=1e-3
                )
                err_fused = (c_fused[0].float() - ref_fp32[0]).abs().max().item()
                err_unfused = (c_unfused[0].float() - ref_fp32[0]).abs().max().item()
                self.assertLessEqual(err_fused, err_unfused)

    def test_compiling_skips_data_ptr_and_uses_triton_quant(self):
        x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        w = torch.randint(-64, 64, (128, 256), device="cuda", dtype=torch.int8)
        ws = torch.ones((1, 2), device="cuda", dtype=torch.float32) * 0.01
        q_stub = torch.empty((4, 256), device="cuda", dtype=torch.int8)
        s_stub = torch.ones((4, 2), device="cuda", dtype=torch.float32)
        out_stub = torch.zeros((4, 128), device="cuda", dtype=torch.bfloat16)

        with (
            patch.object(torch.compiler, "is_compiling", return_value=True),
            patch.object(
                torch.Tensor,
                "data_ptr",
                side_effect=AssertionError("data_ptr must not run while compiling"),
            ),
            patch.object(
                int8_utils_mod,
                "sglang_per_token_group_quant_int8",
                side_effect=AssertionError("CUDA fast path should be skipped"),
            ),
            patch.object(
                int8_utils_mod,
                "per_token_group_quant_int8",
                return_value=(q_stub, s_stub),
            ) as triton_quant,
            patch.object(
                int8_utils_mod,
                "w8a8_block_int8_matmul",
                return_value=out_stub,
            ) as matmul_mock,
        ):
            out = int8_utils_mod.apply_w8a8_block_int8_linear(x, w, [128, 128], ws)

        self.assertEqual(triton_quant.call_count, 1)
        self.assertEqual(matmul_mock.call_count, 1)
        self.assertEqual(out.data_ptr(), out_stub.data_ptr())
        self.assertTrue(torch.equal(out, out_stub))

    def test_tuner_int8_kernel_launch(self):
        from sglang.kernels.ops.gemm.int8_kernel import _w8a8_block_int8_matmul

        m, n, k = 16, 128, 128
        a = torch.randint(-32, 32, (m, k), device="cuda", dtype=torch.int8)
        b = torch.randint(-32, 32, (n, k), device="cuda", dtype=torch.int8)
        a_s = torch.ones((m, 1), device="cuda", dtype=torch.float32) * 0.02
        b_s = torch.ones((1, 1), device="cuda", dtype=torch.float32) * 0.02
        c = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        config = {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 3,
        }
        _w8a8_block_int8_matmul[(1,)](
            a,
            b,
            c,
            a_s,
            b_s,
            m,
            n,
            k,
            128,
            128,
            a.stride(-2),
            a.stride(-1),
            b.stride(1),
            b.stride(0),
            c.stride(-2),
            c.stride(-1),
            a_s.stride(-2),
            a_s.stride(-1),
            b_s.stride(1),
            b_s.stride(0),
            **config,
            bias_ptr=c,
            USE_INT64_OFFSETS=False,
        )
        ref = w8a8_block_int8_matmul(
            a, b, a_s, b_s, [128, 128], output_dtype=torch.bfloat16
        )
        self.assertTrue(torch.equal(c, ref))


if __name__ == "__main__":
    unittest.main()

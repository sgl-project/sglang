"""Numerics for INT8 dense-linear layers against a dequantized FP32 reference."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization.int8_utils as int8_utils_mod
from sglang.kernels.ops.gemm.int8_kernel import w8a8_block_int8_matmul
from sglang.srt.environ import envs
from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config
from sglang.srt.layers.quantization.int8_utils import apply_w8a8_block_int8_linear
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.layer_ut_utils import (
    assert_output_close,
    init_single_process_dist,
    load_linear_weights,
    make_compressed_tensors_w8a8_int8_config,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase, published_topology

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
# backend-specific: SAIL DeepGEMM dense INT8 dispatch and Triton fallback on PPU.
register_ppu_ci(est_time=185, suite="extra-test-1-gpu-ppu")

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

# (M, N, K, dtype, use_bias, expect_deepgemm).
SAIL_SHAPES = [
    (128, 1024, 1024, torch.bfloat16, False, True),
    (1, 128, 256, torch.bfloat16, True, True),
    (16, 48, 80, torch.bfloat16, True, True),
    (16, 48, 80, torch.float16, True, True),
    (5, 150, 336, torch.bfloat16, True, False),
    (5, 160, 330, torch.bfloat16, False, False),
]


def _quantize_int8_channel(w: torch.Tensor):
    """Per-output-channel symmetric int8; returns checkpoint-format
    (w_int8 [N, K], scale fp32 [N, 1]) and the dequant reference."""
    amax = w.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
    scale = amax / INT8_MAX
    w_int8 = torch.round(w.float() / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    w_dequant = w_int8.float() * scale
    return w_int8, scale, w_dequant


def _quantize_int8_tensor(w: torch.Tensor):
    scale = w.float().abs().amax().clamp(min=1e-12) / INT8_MAX
    w_int8 = torch.round(w.float() / scale).clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    w_dequant = w_int8.float() * scale
    return w_int8, scale.reshape(1), w_dequant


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
        if is_sail():
            from sglang.srt.layers.deep_gemm_wrapper import compile_utils

            warmup_ms = sorted({m for m, *_ in CHANNEL_SHAPES + SAIL_SHAPES})
            cls.enterClassContext(
                patch.object(compile_utils, "_BUILTIN_M_LIST", warmup_ms)
            )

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
    not is_sail() and get_device_sm() >= 100,
    "sgl-kernel int8_scaled_mm has no SM100+ kernel",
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


@unittest.skipUnless(is_sail(), "requires a SAIL device")
class TestSailW8A8Int8LinearNumerics(_Int8LinearCheck):
    @contextmanager
    def _assert_sail_dispatch(self, *, expect_deepgemm: bool):
        from sglang.srt.hardware_backend.sail.deep_gemm import sail_fused_deepgemm_ops
        from sglang.srt.hardware_backend.sail.quantization import (
            w8a8_int8_linear as sail_w8a8_linear,
        )

        with (
            patch.object(
                sail_fused_deepgemm_ops,
                "gemm_nt_i8i8bf16",
                wraps=sail_fused_deepgemm_ops.gemm_nt_i8i8bf16,
            ) as spy_dg,
            patch.object(
                sail_w8a8_linear,
                "triton_scaled_mm",
                wraps=sail_w8a8_linear.triton_scaled_mm,
            ) as spy_triton,
        ):
            yield
        self.assertEqual(spy_dg.call_count, int(expect_deepgemm))
        self.assertEqual(spy_triton.call_count, int(not expect_deepgemm))

    def _check_sail_channel(
        self, quant_config, get_flag, *, dense_enabled: bool = True
    ):
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense_enabled):
            for m, n, k, dtype, use_bias, expect_dg in SAIL_SHAPES:
                with self.subTest(
                    dense=dense_enabled, shape=(m, n, k), dtype=dtype, bias=use_bias
                ):
                    layer = make_tp1_column_parallel_linear(
                        quant_config, n, k, bias=use_bias, params_dtype=dtype
                    )
                    w = torch.randn((n, k), device="cuda", dtype=dtype) / 10
                    w_int8, scale, w_dequant = _quantize_int8_channel(w)
                    load_linear_weights(layer, weight=w_int8, weight_scale=scale)
                    b = None
                    if use_bias:
                        b = torch.randn((n,), device="cuda", dtype=dtype) / 10
                        layer.bias.data.copy_(b)
                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertEqual(get_flag(layer), dense_enabled and expect_dg)

                    x = torch.randn((m, k), device="cuda", dtype=dtype) / 10
                    ran_dg = dense_enabled and expect_dg and dtype == torch.bfloat16
                    with self._assert_sail_dispatch(expect_deepgemm=ran_dg):
                        out, _ = layer(x)
                    self.assertEqual(out.dtype, dtype)
                    ref = x.float() @ w_dequant.T
                    if b is not None:
                        ref = ref + b.float()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)

    def test_w8a8_method_deepgemm_and_triton_toggle(self):
        torch.manual_seed(9)
        cfg = W8A8Int8Config({})
        for dense_enabled in (True, False):
            self._check_sail_channel(
                cfg,
                lambda layer: layer.quant_method.use_sail_deepgemm,
                dense_enabled=dense_enabled,
            )

    def test_compressed_tensors_channel(self):
        torch.manual_seed(11)
        self._check_sail_channel(
            make_compressed_tensors_w8a8_int8_config("channel"),
            lambda layer: layer.scheme.use_deepgemm,
        )

    def test_compressed_tensors_tensor_and_bias(self):
        torch.manual_seed(13)
        ct_tensor = make_compressed_tensors_w8a8_int8_config("tensor")
        k = 256

        def rand_bf16(rows: int, div: float):
            return torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) / div

        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True):
            for fused in (False, True):
                with self.subTest(fused=fused):
                    layer = MergedColumnParallelLinear(
                        input_size=k,
                        output_sizes=[64, 32],
                        bias=True,
                        params_dtype=torch.bfloat16,
                        quant_config=ct_tensor,
                        prefix="model.layers.0.mlp.gate_up_proj",
                        parallel_group="replicated",
                    ).cuda()
                    b = torch.randn((96,), device="cuda", dtype=torch.bfloat16) / 10
                    layer.bias.data.copy_(b)
                    if fused:
                        w_int8, scale, w_dequant = _quantize_int8_tensor(
                            rand_bf16(96, 10)
                        )
                        load_linear_weights(layer, weight=w_int8, weight_scale=scale)
                    else:
                        q0, s0, d0 = _quantize_int8_tensor(rand_bf16(64, 20))
                        q1, s1, d1 = _quantize_int8_tensor(rand_bf16(32, 5))
                        w_dequant = torch.cat([d0, d1], dim=0)
                        load_linear_weights(
                            layer, shard_id=0, weight=q0, weight_scale=s0
                        )
                        load_linear_weights(
                            layer, shard_id=1, weight=q1, weight_scale=s1
                        )

                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertTrue(layer.scheme.use_deepgemm)

                    x = rand_bf16(16, 10)
                    with self._assert_sail_dispatch(expect_deepgemm=True):
                        out, _ = layer(x)
                    ref = x.float() @ w_dequant.T + b.float()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)
                    if not fused:
                        saved = {k: v.clone() for k, v in layer.state_dict().items()}
                        with torch.no_grad(), published_topology():
                            WeightChecker(get_model=lambda: layer).handle(
                                "reset_tensors", role="target"
                            )
                        layer.load_state_dict(saved)
                        torch.testing.assert_close(layer(x)[0], out, rtol=0, atol=0)

    def test_compressed_tensors_qkv_reload_under_cudagraph(self):
        """Captured graphs read updated Q/K/V weights and scales after in-place reloads."""

        def build(cfg):
            return QKVParallelLinear(
                256,
                64,
                2,
                1,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=cfg,
                parallel_group="replicated",
            ).cuda()

        def load(layer, strategy: str, version: int):
            gen = torch.Generator(device="cuda").manual_seed(version * 100)
            for i, (shard, rows) in enumerate(zip("qkv", (128, 64, 64)), 1):
                w = torch.randint(
                    -64, 64, (rows, 256), generator=gen, device="cuda", dtype=torch.int8
                )
                shape = (rows, 1) if strategy == "channel" else (1,)
                s = (
                    torch.rand(shape, generator=gen, device="cuda") / 256
                    + i * version / 128
                )
                layer.weight.weight_loader(layer.weight, w, shard)
                layer.weight_scale.weight_loader(layer.weight_scale, s, shard)
            layer.quant_method.process_weights_after_loading(layer)

        torch.manual_seed(23)
        for strategy in ("channel", "tensor"):
            for dense, m in ((True, 1), (False, 8)):
                with (
                    self.subTest(strategy=strategy, dense=dense),
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense),
                ):
                    x = torch.randn((m, 256), device="cuda", dtype=torch.bfloat16) / 10
                    cfg = make_compressed_tensors_w8a8_int8_config(strategy)
                    layer = build(cfg)
                    load(layer, strategy, 1)
                    self.assertEqual(layer.scheme.use_deepgemm, dense)
                    with self._assert_sail_dispatch(expect_deepgemm=dense):
                        layer(x)
                    for _ in range(2):
                        layer(x)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        graph_out, _ = layer(x)
                    graph.replay()
                    out_a = graph_out.clone()

                    load(layer, strategy, 2)
                    graph.replay()

                    fresh_b = build(cfg)
                    load(fresh_b, strategy, 2)
                    expected_b, _ = fresh_b(x)
                    self.assertFalse(torch.equal(out_a, graph_out))
                    torch.testing.assert_close(graph_out, expected_b, rtol=0, atol=0)

                    layer.weight_scale.data.mul_(2)
                    graph.replay()
                    torch.testing.assert_close(
                        graph_out, expected_b * 2, rtol=0, atol=0
                    )
                    del graph

    def test_fp16_overflow_and_cross_dtype_bias_boundaries(self):
        """Finite FP16 products and FP32 bias cancellation must remain finite."""
        from sglang.srt.hardware_backend.sail.quantization.w8a8_int8_linear import (
            sail_apply_w8a8_int8_linear,
        )

        w_nk = (64 * torch.eye(16, device="cuda", dtype=torch.int32)).to(torch.int8)
        ws = torch.ones((16, 1), device="cuda", dtype=torch.float32)
        x = torch.full((1, 16), 1023.0, device="cuda", dtype=torch.float16)
        out = sail_apply_w8a8_int8_linear(
            weight=w_nk.t(), weight_scale=ws, x=x, use_deepgemm=True
        )
        torch.testing.assert_close(out, torch.full_like(x, 65472.0), rtol=0, atol=0)
        cancelled = sail_apply_w8a8_int8_linear(
            weight=(-w_nk).t(),
            weight_scale=ws,
            x=x,
            use_deepgemm=True,
            bias=torch.full((32,), 65536.0, device="cuda", dtype=torch.float32)[::2],
        )
        torch.testing.assert_close(cancelled, torch.full_like(x, 64.0), rtol=0, atol=0)


@unittest.skipIf(is_sail(), "blockwise INT8 has no SAIL-specific path")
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

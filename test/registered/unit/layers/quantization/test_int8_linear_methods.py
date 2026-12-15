"""Numerics for the INT8 dense-linear methods.

Real layer path vs a dequantized-reference matmul across:
- channel W8A8 (W8A8Int8LinearMethod, per-channel weight scale + dynamic
  per-token int8 activations),
- blockwise (BlockInt8LinearMethod, (128, 128) block weight scale), and
- SAIL compressed-tensors W8A8 INT8 (SAILCompressedTensorsW8A8Int8, per-channel
  and per-tensor weight scales with and without post-GEMM bias).
"""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.layer_ut_utils import (
    assert_output_close,
    init_single_process_dist,
    load_linear_weights,
    make_compressed_tensors_w8a8_int8_config,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
# backend-specific: SAIL DeepGEMM gemm_nt_i8i8bf16 dense INT8 dispatch and
# triton_scaled_mm unaligned fallback on PPU.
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

# (M, N, K, dtype, use_bias, expect_deepgemm): covers large no-bias prefill,
# decode with bias, 16-aligned non-64 FP16, and N- or K-unaligned fallbacks.
SAIL_SHAPES = [
    (128, 1024, 1024, torch.bfloat16, False, True),
    (1, 128, 256, torch.bfloat16, True, True),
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
    """Per-tensor symmetric int8; returns checkpoint-format
    (w_int8 [N, K], scale fp32 [1]) and the dequant reference."""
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
                    out, _ = layer(x)
                    ref = x.float() @ w_dequant.T + b.float()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)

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
                    for _ in range(3):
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


if __name__ == "__main__":
    unittest.main()

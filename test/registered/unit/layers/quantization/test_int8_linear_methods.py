"""Numerics for the INT8 dense-linear methods.

Real layer path vs a dequantized-reference matmul, in two formats:
channel W8A8 (W8A8Int8LinearMethod, per-channel weight scale + dynamic
per-token int8 activations) and blockwise (BlockInt8LinearMethod,
(128, 128) block weight scale).
"""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.blockwise_int8 import BlockInt8Config
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.layer_ut_utils import (
    assert_output_close,
    init_single_process_dist,
    load_linear_weights,
    make_tp1_column_parallel_linear,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-large")
# backend-specific: SAIL DeepGEMM gemm_nt_i8i8bf16 dense INT8 dispatch and Triton unaligned fallback.
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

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
        if not is_sail():
            self._check(CHANNEL_SHAPES, self._build_layer)
            return

        sail_shapes = CHANNEL_SHAPES + [
            (1, 128, 256),
            (16, 48, 80),
            (5, 150, 336),
        ]
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True):
            self._check(sail_shapes, self._build_layer)
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(False):
            self._check(CHANNEL_SHAPES, self._build_layer)

    @staticmethod
    def _make_ct_w8a8_config(strategy: str) -> CompressedTensorsConfig:
        return CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "int-quantized",
                "ignore": [],
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": {
                            "num_bits": 8,
                            "type": "int",
                            "strategy": strategy,
                            "symmetric": True,
                            "dynamic": False,
                        },
                        "input_activations": {
                            "num_bits": 8,
                            "type": "int",
                            "strategy": "token",
                            "symmetric": True,
                            "dynamic": True,
                        },
                    }
                },
            }
        )

    @unittest.skipUnless(
        is_sail(), "Exercises SAIL DeepGEMM post-GEMM bias and CT channel scheme"
    )
    def test_sail_compressed_tensors_channel_and_bias(self):
        from sglang.srt.layers.linear import ColumnParallelLinear

        torch.manual_seed(11)
        ct_channel = self._make_ct_w8a8_config("channel")
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True):
            for m, n, k, dtype in (
                (1, 128, 256, torch.bfloat16),
                (16, 48, 80, torch.bfloat16),
                (16, 48, 80, torch.float16),
                (5, 150, 336, torch.bfloat16),
            ):
                with self.subTest(shape=(m, n, k), dtype=dtype):
                    layer = ColumnParallelLinear(
                        input_size=k,
                        output_size=n,
                        bias=True,
                        params_dtype=dtype,
                        quant_config=ct_channel,
                        prefix="model.layers.0.mlp.up_proj",
                        parallel_group="replicated",
                    ).cuda()
                    w = torch.randn((n, k), device="cuda", dtype=dtype) / 10
                    b = torch.randn((n,), device="cuda", dtype=dtype) / 10
                    w_int8, scale, w_dequant = _quantize_int8_channel(w)
                    load_linear_weights(layer, weight=w_int8, weight_scale=scale)
                    layer.bias.data.copy_(b)
                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertEqual(
                        layer.scheme.use_deepgemm, (n % 16 == 0 and k % 16 == 0)
                    )

                    x = torch.randn((m, k), device="cuda", dtype=dtype) / 10
                    out, _ = layer(x)
                    self.assertEqual(out.dtype, dtype)
                    ref = x.float() @ w_dequant.T + b.float()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)

    @unittest.skipUnless(
        is_sail(), "Exercises SAIL CT per-tensor to channelwise conversion"
    )
    def test_sail_compressed_tensors_tensor_and_bias(self):
        from sglang.srt.layers.linear import MergedColumnParallelLinear

        torch.manual_seed(13)
        ct_tensor = self._make_ct_w8a8_config("tensor")
        k = 256
        with envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True):
            for fused in (False, True):
                with self.subTest(fused=fused):
                    layer = MergedColumnParallelLinear(
                        input_size=k,
                        output_sizes=[64, 64],
                        bias=True,
                        params_dtype=torch.bfloat16,
                        quant_config=ct_tensor,
                        prefix="model.layers.0.mlp.gate_up_proj",
                        parallel_group="replicated",
                    ).cuda()
                    b = torch.randn((128,), device="cuda", dtype=torch.bfloat16) / 10
                    layer.bias.data.copy_(b)
                    if fused:
                        w = (
                            torch.randn((128, k), device="cuda", dtype=torch.bfloat16)
                            / 10
                        )
                        w_int8, scale, w_dequant = _quantize_int8_tensor(w)
                        load_linear_weights(layer, weight=w_int8, weight_scale=scale)
                    else:
                        w0 = (
                            torch.randn((64, k), device="cuda", dtype=torch.bfloat16)
                            / 20
                        )
                        w1 = (
                            torch.randn((64, k), device="cuda", dtype=torch.bfloat16)
                            / 5
                        )
                        q0, s0, d0 = _quantize_int8_tensor(w0)
                        q1, s1, d1 = _quantize_int8_tensor(w1)
                        w_dequant = torch.cat([d0, d1], dim=0)
                        load_linear_weights(
                            layer, shard_id=0, weight=q0, weight_scale=s0
                        )
                        load_linear_weights(
                            layer, shard_id=1, weight=q1, weight_scale=s1
                        )

                    layer.quant_method.process_weights_after_loading(layer)
                    self.assertTrue(layer.scheme.use_deepgemm)

                    x = torch.randn((16, k), device="cuda", dtype=torch.bfloat16) / 10
                    out, _ = layer(x)
                    ref = x.float() @ w_dequant.T + b.float()
                    assert_output_close(self, out, ref, rtol=5e-2, atol=1e-1)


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

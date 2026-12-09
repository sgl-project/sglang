"""Quark W4A8 MXFP4 MoE: the loader's rank-local and whole-block window contract."""

import math
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.fused_moe_triton import layer as fused_moe_layer
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.layers.quantization.quark.schemes.quark_w4a8_mxfp4_moe import (
    QuarkW4A8MXFp4MoE,
)
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

HIDDEN = 128
INTERMEDIATE = 2880
TP = 4


def quark_config():
    return QuarkConfig(
        quant_config={
            "packed_modules_mapping": {},
            "layer_quant_config": {},
            "layer_type_quant_config": {},
            "global_quant_config": {
                "weight": {
                    "dtype": "fp4",
                    "qscheme": "per_group",
                    "group_size": 32,
                    "is_dynamic": False,
                    "scale_format": "e8m0",
                },
                "input_tensors": {
                    "dtype": "fp8_e4m3",
                    "qscheme": "per_tensor",
                    "is_dynamic": False,
                },
                "output_tensors": None,
                "bias": None,
            },
        },
        is_prequantized=True,
    )


def pattern(shape, offset=0):
    count = math.prod(shape)
    return ((torch.arange(count) + offset) % 251).to(torch.uint8).reshape(shape)


class TestQuarkW4A8LoaderWindows(CustomTestCase):
    """The non-shuffled W4A8 layout pads the buffer to the whole mxfp4 block, so
    the loader windows come from the buffer. A pre-sharded checkpoint is already
    rank-local and must not be offset by the TP shard again.
    """

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    @staticmethod
    def loader_state(is_cpu, aiter):
        """`use_padded_loading` reads both from the host: pin them per arm."""
        return patch.multiple(fused_moe_layer, _is_cpu=is_cpu, use_aiter=lambda: aiter)

    def build(self, rank, presharded):
        reset_context()
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=TP,
                moe_runner_backend="triton",
            ),
            role="test",
            ranks=SpawnRanks(world_rank=rank),
        )
        # W4A8 has no runner outside AITER; the parameters and their registered
        # loaders are what this test exercises.
        with patch.object(QuarkW4A8MXFp4MoE, "create_moe_runner", return_value=None):
            layer = FusedMoE(
                num_experts=2,
                top_k=1,
                hidden_size=HIDDEN,
                intermediate_size=INTERMEDIATE,
                layer_id=0,
                quant_config=quark_config(),
                params_dtype=torch.uint8,
                reduce_results=False,
                use_presharded_weights=presharded,
                prefix="model.layers.0.mlp.experts",
            )
        self.assertIsInstance(layer.scheme, QuarkW4A8MXFp4MoE)
        # The weight buffers are allocated zero-filled, so a loader that stopped
        # clearing a tail would pass by leaving the allocation alone. Prefill them
        # (the scales already start at `torch.ones`, i.e. 1) to make the tail
        # assertions bite.
        layer.w13_weight.data.fill_(0xFF)
        layer.w2_weight.data.fill_(0xFF)
        return layer

    def test_presharded_rank_chunk_keeps_the_leading_rows(self):
        # Each rank gets its own (720, 64) chunk of the 2880-row intermediate, so
        # the loader must write it at the front of the buffer. Offsetting it by
        # shard_size * rank starts past the source on every rank but 0 and clears
        # the gate and up halves. Only the CPU latch keeps the padded loader here:
        # the marker must not, whatever use_aiter() says.
        shard = INTERMEDIATE // TP
        for is_cpu, aiter in ((False, False), (False, True), (True, False)):
            for rank in range(TP):
                with (
                    self.subTest(is_cpu=is_cpu, aiter=aiter, rank=rank),
                    torch.inference_mode(),
                    self.loader_state(is_cpu, aiter),
                ):
                    layer = self.build(rank, presharded=True)
                    self.assertEqual(layer.use_padded_loading, is_cpu)
                    hidden = layer.w13_weight.shape[2]
                    half = layer.w13_weight.shape[1] // 2
                    gate = pattern((shard, hidden), 0)
                    up = pattern((shard, hidden), 97)
                    down = pattern((HIDDEN, shard // 2), 193)
                    gate_scale = pattern((shard, HIDDEN // 32), 11)
                    up_scale = pattern((shard, HIDDEN // 32), 29)
                    down_scale = pattern((HIDDEN, shard // 32), 41)
                    for name, weight, shard_id in (
                        ("w13_weight", gate, "w1"),
                        ("w13_weight", up, "w3"),
                        ("w2_weight", down, "w2"),
                        ("w13_weight_scale", gate_scale, "w1"),
                        ("w13_weight_scale", up_scale, "w3"),
                        ("w2_weight_scale", down_scale, "w2"),
                    ):
                        param = getattr(layer, name)
                        param.weight_loader(param, weight, name, shard_id, 0)

                    expected = torch.zeros_like(layer.w13_weight[0])
                    expected[:shard] = gate
                    expected[half : half + shard] = up
                    torch.testing.assert_close(layer.w13_weight[0], expected)
                    expected = torch.zeros_like(layer.w13_weight_scale[0])
                    expected[:shard] = gate_scale
                    expected[half : half + shard] = up_scale
                    torch.testing.assert_close(layer.w13_weight_scale[0], expected)
                    expected = torch.zeros_like(layer.w2_weight[0])
                    expected[:, : shard // 2] = down
                    torch.testing.assert_close(layer.w2_weight[0], expected)
                    expected = torch.zeros_like(layer.w2_weight_scale[0])
                    expected[:, : shard // 32] = down_scale
                    torch.testing.assert_close(layer.w2_weight_scale[0], expected)

    def test_full_checkpoint_keeps_the_whole_block_window(self):
        # A full checkpoint is split on whole-block boundaries: 2880 rows are
        # 3 * 736 + 672 and 90 blocks are 3 * 23 + 21, so the four windows tile
        # the checkpoint exactly once and the last one ends in a zero tail. All
        # five parameter tensors carry that same window on their own axis.
        blocks = INTERMEDIATE // 32
        shard = math.ceil(blocks / TP) * 32
        rows, seen_blocks = set(), set()
        for aiter in (False, True):
            for rank in range(TP):
                with (
                    self.subTest(aiter=aiter, rank=rank),
                    torch.inference_mode(),
                    self.loader_state(False, aiter),
                ):
                    layer = self.build(rank, presharded=False)
                    self.assertFalse(layer.use_presharded_weights)
                    # A full checkpoint keeps the buffer window in both AITER states.
                    self.assertTrue(layer.use_padded_loading)
                    hidden = layer.w13_weight.shape[2]
                    scale_cols = layer.w13_weight_scale.shape[2]
                    half = layer.w13_weight.shape[1] // 2
                    self.assertEqual(half, shard)
                    self.assertEqual(layer.w2_weight_scale.shape[2], shard // 32)
                    gate = pattern((INTERMEDIATE, hidden), 0)
                    up = pattern((INTERMEDIATE, hidden), 101)
                    down = pattern((HIDDEN, INTERMEDIATE // 2), 211)
                    gate_scale = pattern((INTERMEDIATE, scale_cols), 23)
                    up_scale = pattern((INTERMEDIATE, scale_cols), 47)
                    down_scale = pattern((HIDDEN, blocks), 71)
                    for name, weight, shard_id in (
                        ("w13_weight", gate, "w1"),
                        ("w13_weight", up, "w3"),
                        ("w2_weight", down, "w2"),
                        ("w13_weight_scale", gate_scale, "w1"),
                        ("w13_weight_scale", up_scale, "w3"),
                        ("w2_weight_scale", down_scale, "w2"),
                    ):
                        param = getattr(layer, name)
                        param.weight_loader(param, weight, name, shard_id, 0)

                    gate_rows = self.check_window(
                        layer.w13_weight[0, :half], gate, rank * shard, 0
                    )
                    self.check_window(layer.w13_weight[0, half:], up, rank * shard, 0)
                    self.check_window(
                        layer.w2_weight[0],
                        down,
                        rank * (shard // 2),
                        1,
                    )
                    self.check_window(
                        layer.w13_weight_scale[0, :half], gate_scale, rank * shard, 0
                    )
                    self.check_window(
                        layer.w13_weight_scale[0, half:], up_scale, rank * shard, 0
                    )
                    down_blocks = self.check_window(
                        layer.w2_weight_scale[0],
                        down_scale,
                        rank * (shard // 32),
                        1,
                    )
                    rows.update(range(rank * shard, rank * shard + gate_rows))
                    seen_blocks.update(
                        range(rank * (shard // 32), rank * (shard // 32) + down_blocks)
                    )
        self.assertEqual(rows, set(range(INTERMEDIATE)))
        self.assertEqual(seen_blocks, set(range(blocks)))

    @staticmethod
    def check_window(got, source, start, dim):
        """`got` carries source[start:start+width] at the front of `dim`, zeros after."""
        width = got.shape[dim]
        count = max(0, min(width, source.shape[dim] - start))
        expected = torch.zeros_like(got)
        index = [slice(None)] * got.dim()
        index[dim] = slice(0, count)
        expected[tuple(index)] = source.narrow(dim, start, count)
        torch.testing.assert_close(got, expected)
        return count


if __name__ == "__main__":
    unittest.main()

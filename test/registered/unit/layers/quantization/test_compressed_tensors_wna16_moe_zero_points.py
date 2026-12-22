"""Asymmetric compressed-tensors WNA16 MoE: zero points through the FusedMoE loader
and the Marlin conversion, against compressed-tensors' own packer."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy
import torch
from compressed_tensors import CompressionFormat
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.token_dispatcher import standard
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA16MoE,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    compressed_tensors_wNa16_moe as wna16_moe,
)
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_zero_points,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HIDDEN = 256
INTERMEDIATE = 512
GROUP = 128
EXPERTS = 2
BITS = 4


def _fused_moe(*, tp_size, tp_rank):
    """A FusedMoE on one MoE TP rank for an asymmetric W4A16 checkpoint, and the
    scheme its config resolves to."""
    config = CompressedTensorsConfig.from_config(
        {
            "quant_method": "compressed-tensors",
            "format": CompressionFormat.pack_quantized.value,
            "ignore": [],
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": BITS,
                        "type": "int",
                        "strategy": "group",
                        "group_size": GROUP,
                        "symmetric": False,
                    },
                }
            },
        }
    )
    with (
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_flags().moe.override(
            a2a_backend=MoeA2ABackend.NONE, runner_backend=MoeRunnerBackend.AUTO
        ),
        get_parallel().override(
            tp_size=tp_size,
            tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
        ),
        mock.patch.object(standard, "get_device", return_value="cpu"),
        mock.patch.object(
            standard,
            "get_lora",
            return_value=SimpleNamespace(enable_lora=False, lora_paths=None),
        ),
    ):
        layer = FusedMoE(
            num_experts=EXPERTS,
            top_k=1,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            layer_id=0,
            params_dtype=torch.float32,
            quant_config=config,
            prefix="model.layers.0.mlp.experts",
            uses_expert_location=False,
        )
    assert type(layer.scheme) is CompressedTensorsWNA16MoE
    return layer, layer.scheme


def _checkpoint_zero_points(seed):
    """Signed per-expert zero points [out, in // GROUP] and their checkpoint packing."""
    gen = torch.Generator().manual_seed(seed)
    lo, hi = -(1 << (BITS - 1)), 1 << (BITS - 1)
    shapes = {
        "w1": (INTERMEDIATE, HIDDEN // GROUP),
        "w3": (INTERMEDIATE, HIDDEN // GROUP),
        "w2": (HIDDEN, INTERMEDIATE // GROUP),
    }
    zps = {
        shard: [
            torch.randint(lo, hi, shape, generator=gen, dtype=torch.int8)
            for _ in range(EXPERTS)
        ]
        for shard, shape in shapes.items()
    }
    # compressed-tensors packs zero points N-first along the output dim.
    packed = {
        shard: [pack_to_int32(z, BITS, packed_dim=0) for z in zs]
        for shard, zs in zps.items()
    }
    return zps, packed


def _expected_unpacked(zps, expert, tp_size, tp_rank):
    """Unsigned zero points the rank should hold, [groups, N] per projection."""
    offset = 1 << (BITS - 1)
    shard = INTERMEDIATE // tp_size
    rows = slice(tp_rank * shard, (tp_rank + 1) * shard)
    groups = slice(tp_rank * shard // GROUP, (tp_rank + 1) * shard // GROUP)
    w13 = torch.cat([zps["w1"][expert][rows], zps["w3"][expert][rows]], dim=0)
    w2 = zps["w2"][expert][:, groups]
    return (
        (w13.to(torch.int32) + offset).t().contiguous(),
        (w2.to(torch.int32) + offset).t().contiguous(),
    )


def _load(layer, packed):
    for expert in range(EXPERTS):
        for shard in ("w1", "w3"):
            param = layer.w13_weight_zero_point
            param.weight_loader(
                param, packed[shard][expert], "w13_weight_zero_point", shard, expert
            )
        param = layer.w2_weight_zero_point
        param.weight_loader(
            param, packed["w2"][expert], "w2_weight_zero_point", "w2", expert
        )


class TestCompressedTensorsWNA16MoEZeroPoints(CustomTestCase):
    def test_loader_shards_zero_points_like_weights(self):
        """Checkpoint zero points are [N / 8, groups]; each rank must hold its own
        N range (w13) or group range (w2) in the [groups, N / 8] buffers."""
        zps, packed = _checkpoint_zero_points(seed=0)
        for tp_size in (1, 2):
            for tp_rank in range(tp_size):
                with self.subTest(tp_size=tp_size, tp_rank=tp_rank):
                    layer, scheme = _fused_moe(tp_size=tp_size, tp_rank=tp_rank)
                    _load(layer, packed)
                    for expert in range(EXPERTS):
                        exp13, exp2 = _expected_unpacked(zps, expert, tp_size, tp_rank)
                        for loaded, expected in (
                            (layer.w13_weight_zero_point[expert], exp13),
                            (layer.w2_weight_zero_point[expert], exp2),
                        ):
                            unpacked = _unpack(loaded, *expected.shape)
                            torch.testing.assert_close(unpacked, expected)

    def test_marlin_conversion_keeps_channel_order(self):
        """After process_weights_after_loading the zero points must be exactly
        marlin_zero_points() of the true per-channel values: compressed-tensors
        packs in channel order, so no AWQ interleave may be undone."""
        zps, packed = _checkpoint_zero_points(seed=1)
        tp_size, tp_rank = 2, 1
        layer, scheme = _fused_moe(tp_size=tp_size, tp_rank=tp_rank)
        # Fill the buffers in their loaded layout directly, so this test does not
        # depend on the loader (covered above).
        pf, shard = scheme.packed_factor, INTERMEDIATE // tp_size
        rows = slice(tp_rank * shard // pf, (tp_rank + 1) * shard // pf)
        groups = slice(tp_rank * shard // GROUP, (tp_rank + 1) * shard // GROUP)
        for expert in range(EXPERTS):
            w13 = torch.cat([packed["w1"][expert][rows], packed["w3"][expert][rows]])
            layer.w13_weight_zero_point.data[expert] = w13.t()
            layer.w2_weight_zero_point.data[expert] = packed["w2"][expert][
                :, groups
            ].t()
        # The weight and scale repacks are GPU kernels and play no part here.
        with (
            mock.patch.object(
                wna16_moe, "gptq_marlin_moe_repack", side_effect=lambda w, *a: w.clone()
            ),
            mock.patch.object(
                wna16_moe,
                "marlin_moe_permute_scales",
                side_effect=lambda s, *a: s.clone(),
            ),
            mock.patch.object(wna16_moe, "marlin_make_workspace", return_value=None),
        ):
            scheme.process_weights_after_loading(layer)
        for expert in range(EXPERTS):
            exp13, exp2 = _expected_unpacked(zps, expert, tp_size, tp_rank)
            for converted, expected in (
                (layer.w13_weight_zero_point[expert], exp13),
                (layer.w2_weight_zero_point[expert], exp2),
            ):
                reference = marlin_zero_points(
                    expected, expected.shape[0], expected.shape[1], BITS
                )
                torch.testing.assert_close(converted, reference)

    def test_awq_converter_still_undoes_awq_interleave(self):
        """Control: AWQ-packed words keep using the AWQ converter unchanged."""
        gen = torch.Generator().manual_seed(2)
        groups, size_n = 4, 64
        zp = torch.randint(0, 1 << BITS, (groups, size_n), generator=gen)
        order = numpy.array([0, 2, 4, 6, 1, 3, 5, 7])
        interleaved = zp.reshape(-1, 8)[:, order].reshape(groups, size_n)
        shifts = torch.arange(8, dtype=torch.int32) * BITS
        words = (
            (interleaved.to(torch.int32).reshape(groups, -1, 8) << shifts)
            .sum(-1)
            .to(torch.int32)
        )
        converted = moe_awq_to_marlin_zero_points(words[None], groups, size_n, BITS)
        torch.testing.assert_close(
            converted[0], marlin_zero_points(zp.to(torch.int32), groups, size_n, BITS)
        )


def _unpack(words, groups, size_n):
    """[groups, N / 8] int32 words packed in channel order -> [groups, N]."""
    shifts = torch.arange(8, dtype=torch.int32) * BITS
    values = (words.to(torch.int32)[..., None] >> shifts) & ((1 << BITS) - 1)
    return values.reshape(groups, size_n)


if __name__ == "__main__":
    unittest.main()

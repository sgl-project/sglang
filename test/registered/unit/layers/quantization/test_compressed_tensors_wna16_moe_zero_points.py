"""Asymmetric compressed-tensors WNA16 MoE: zero points through the FusedMoE loader
and the Marlin conversion, against compressed-tensors' own packer."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

HIDDEN = 256
INTERMEDIATE = 512
GROUP = 128
EXPERTS = 2
BITS = 4


def _scheme():
    # Bypass __init__, which needs a full CompressedTensorsConfig.
    scheme = CompressedTensorsWNA16MoE.__new__(CompressedTensorsWNA16MoE)
    scheme.group_size = GROUP
    scheme.sym = False
    scheme.actorder = None
    scheme.strategy = "group"
    scheme.num_bits = BITS
    scheme.packed_factor = 32 // BITS
    return scheme


def _fused_moe_shell(*, tp_size, tp_rank):
    """FusedMoE with real loader methods but no distributed/device init."""
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    for name, value in dict(
        moe_tp_size=tp_size,
        moe_tp_rank=tp_rank,
        intermediate_size_per_partition=INTERMEDIATE // tp_size,
        use_presharded_weights=False,
        use_padded_loading=False,
        use_triton_kernels=False,
        use_flashinfer_trtllm_moe=False,
        uses_expert_location=False,
        _has_fused_shared=False,
        _expert_storage_rank=0,
        _num_local_routed=EXPERTS,
        _num_global_routed=EXPERTS,
        num_local_experts=EXPERTS,
        layer_id=0,
        quant_config=None,
        moe_runner_config=SimpleNamespace(is_gated=True),
    ).items():
        setattr(layer, name, value)
    scheme = _scheme()
    layer.scheme = layer.quant_method = scheme
    scheme.create_weights(
        layer,
        EXPERTS,
        HIDDEN,
        INTERMEDIATE // tp_size,
        torch.float32,
        weight_loader=layer.weight_loader,
    )
    return layer, scheme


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
                    layer, scheme = _fused_moe_shell(tp_size=tp_size, tp_rank=tp_rank)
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
        layer, scheme = _fused_moe_shell(tp_size=tp_size, tp_rank=tp_rank)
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

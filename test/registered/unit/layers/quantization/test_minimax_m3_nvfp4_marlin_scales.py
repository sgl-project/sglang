"""M3.1 NVFP4 experts on Marlin: a gated layer whose gate and up global scales
differ is refused at load when Marlin pads its shard (96 wide), since Marlin
applies the gate's scale to both halves of w13; an aligned shard (128 wide)
keeps the warning and goes on to weight prep."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.quantization import marlin_utils_fp4
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.test.test_utils import CustomTestCase


class _ReachedWeightPrep(Exception):
    pass


def _layer(intermediate_size: int) -> torch.nn.Module:
    n, h = 4, 128
    layer = torch.nn.Module()
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    for name, shape, dtype in (
        ("w13_weight_packed", (n, 2 * intermediate_size, h // 2), torch.uint8),
        ("w2_weight_packed", (n, h, intermediate_size // 2), torch.uint8),
        ("w13_weight_global_scale", (n, 2), torch.float32),
        ("w2_weight_global_scale", (n,), torch.float32),
    ):
        layer.register_parameter(
            name,
            torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False),
        )
    layer.w13_weight_global_scale.data[:, 1] = 4.0
    return layer


class TestMiniMaxM3Nvfp4MarlinScales(CustomTestCase):
    def test_marlin_refuses_padded_gated_shards_with_unequal_global_scales(self):
        scheme = object.__new__(MiniMaxM3Nvfp4MoE)
        for size, raises in ((96, True), (128, False)):
            with (
                self.subTest(size=size),
                mock.patch.object(
                    marlin_utils_fp4,
                    "prepare_moe_nvfp4_layer_for_marlin",
                    side_effect=_ReachedWeightPrep,
                ),
            ):
                expected = (
                    self.assertRaisesRegex(
                        ValueError, r"size per partition 96 is padded to 128"
                    )
                    if raises
                    else self.assertRaises(_ReachedWeightPrep)
                )
                with expected:
                    scheme._process_marlin_weights(_layer(size))


if __name__ == "__main__":
    unittest.main()

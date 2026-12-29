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

from sglang.srt.layers.quantization import marlin_utils_fp4, minimax_m3_nvfp4
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.srt.model_loader.weight_utils import initialize_dummy_weights
from sglang.test.test_utils import CustomTestCase


class _ReachedWeightPrep(Exception):
    pass


def _marlin_scheme() -> MiniMaxM3Nvfp4MoE:
    """The scheme as a GPU older than Blackwell gets it, which runs Marlin."""
    platform = SimpleNamespace(is_hip=False, is_gfx95=False, is_blackwell=False)
    with mock.patch.object(minimax_m3_nvfp4, "get_platform", return_value=platform):
        scheme = MiniMaxM3Nvfp4MoE()
    assert scheme.use_marlin
    return scheme


def _layer(intermediate_size: int, w1: float, w3: float) -> torch.nn.Module:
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
    layer.w13_weight_global_scale.data[:, 0] = w1
    layer.w13_weight_global_scale.data[:, 1] = w3
    return layer


class TestMiniMaxM3Nvfp4MarlinScales(CustomTestCase):
    def test_marlin_refuses_padded_gated_shards_with_unequal_global_scales(self):
        """Scales 2e-9 and 8e-9 pass torch.allclose, yet Marlin would run the
        up projection at one quarter of its checkpoint value; a padded shard
        refuses them and leaves every parameter as loaded."""
        scheme = _marlin_scheme()
        for size, w1, w3, raises in (
            (96, 1.0, 4.0, True),
            (96, 2e-9, 8e-9, True),
            (96, 1.0, 1.0, False),
            (128, 1.0, 4.0, False),
        ):
            layer = _layer(size, w1, w3)
            before = {
                name: param.detach().clone() for name, param in layer.named_parameters()
            }
            with (
                self.subTest(size=size, w1=w1, w3=w3),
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
                    scheme._process_marlin_weights(layer)
                if raises:
                    after = dict(layer.named_parameters())
                    self.assertEqual(after.keys(), before.keys())
                    for name, value in before.items():
                        self.assertTrue(torch.equal(after[name], value), name)

    def test_dummy_loaded_padded_shard_reaches_weight_prep(self):
        """--load-format dummy sets NVFP4 global weight scales to ones, so a
        dummy-loaded padded shard is not refused for unequal gate and up scales."""
        scheme = _marlin_scheme()
        layer = _layer(96, 1.0, 4.0)
        initialize_dummy_weights(layer)
        with mock.patch.object(
            marlin_utils_fp4,
            "prepare_moe_nvfp4_layer_for_marlin",
            side_effect=_ReachedWeightPrep,
        ):
            with self.assertRaises(_ReachedWeightPrep):
                scheme._process_marlin_weights(layer)


if __name__ == "__main__":
    unittest.main()

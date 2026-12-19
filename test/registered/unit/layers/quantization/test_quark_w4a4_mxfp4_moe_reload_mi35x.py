import unittest

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.utils.device import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

# Rows a multiple of 256 and scale groups of 8, so e8m0_shuffle pads nothing.
_SHAPES = {
    "w13_weight": (2, 512, 128),
    "w13_weight_scale": (2, 512, 8),
    "w2_weight": (2, 256, 128),
    "w2_weight_scale": (2, 256, 8),
}


def _layer(weights: dict[str, torch.Tensor]) -> torch.nn.Module:
    layer = torch.nn.Module()
    for name, value in weights.items():
        layer.register_parameter(name, torch.nn.Parameter(value.clone(), False))
    layer.moe_runner_config = MoeRunnerConfig(activation="silu")
    layer.quark_mxfp4_scales_shuffled = False
    layer.quark_mxfp4_weights_shuffled = False
    return layer


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "requires gfx95 with aiter")
class QuarkMxfp4MoeReloadTest(CustomTestCase):
    def test_partial_reload_matches_a_fresh_load_in_place(self) -> None:
        """Reloading one expert must not reshuffle the expert it skipped,
        and must keep the buffers captured graphs read."""
        from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
            QuarkW4A4MXFp4MoE,
        )

        scheme = QuarkW4A4MXFp4MoE(
            weight_config={"qscheme": "per_group"},
            input_config={"qscheme": "per_group", "is_dynamic": True},
        )
        scheme._owns_moe_weight_layout = True
        old, new = (
            {
                name: torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
                for name, shape in _SHAPES.items()
            }
            for _ in range(2)
        )
        layer = _layer(old)
        scheme.process_weights_after_loading(layer)
        addresses = {name: getattr(layer, name).data_ptr() for name in _SHAPES}

        scheme.restore_weights_before_loading(layer)
        for name in _SHAPES:
            getattr(layer, name).data[0].copy_(new[name][0])
        scheme.process_weights_after_loading(layer)

        expected = _layer({n: torch.stack((new[n][0], old[n][1])) for n in _SHAPES})
        scheme.process_weights_after_loading(expected)
        for name in _SHAPES:
            self.assertEqual(getattr(layer, name).data_ptr(), addresses[name])
            self.assertTrue(torch.equal(getattr(layer, name), getattr(expected, name)))


if __name__ == "__main__":
    unittest.main()

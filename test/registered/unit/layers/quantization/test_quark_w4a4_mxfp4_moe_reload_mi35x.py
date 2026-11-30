"""Reload regressions for Quark W4A4 MXFP4 MoE storage on gfx95."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.utils.device import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

_NUM_EXPERTS = 2
# Expert rows are multiples of 256 and scale groups of 8, so e8m0_shuffle pads nothing.
_SHAPES = {
    "w13_weight": (_NUM_EXPERTS, 512, 128),
    "w13_weight_scale": (_NUM_EXPERTS, 512, 8),
    "w2_weight": (_NUM_EXPERTS, 256, 128),
    "w2_weight_scale": (_NUM_EXPERTS, 256, 8),
}


def _checkpoint(seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return {
        name: torch.randint(
            0, 256, shape, dtype=torch.uint8, device="cuda", generator=generator
        )
        for name, shape in _SHAPES.items()
    }


def _scheme():
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        QuarkW4A4MXFp4MoE,
    )

    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    scheme._owns_moe_weight_layout = True
    return scheme


def _loaded_layer(checkpoint: dict[str, torch.Tensor]) -> torch.nn.Module:
    layer = torch.nn.Module()
    for name, value in checkpoint.items():
        layer.register_parameter(
            name, torch.nn.Parameter(value.clone(), requires_grad=False)
        )
    layer.moe_runner_config = MoeRunnerConfig(activation="silu")
    layer.quark_mxfp4_scales_shuffled = False
    layer.quark_mxfp4_weights_shuffled = False
    return layer


@unittest.skipUnless(
    is_hip() and is_gfx95_supported(), "requires a gfx95 GPU with aiter"
)
class QuarkMxfp4MoeReloadTest(CustomTestCase):
    def test_partial_reload_matches_a_fresh_load_in_the_same_buffers(self) -> None:
        """Reloading one expert must not reshuffle the experts the update skipped,
        and must leave the result in the buffers captured graphs read."""
        scheme = _scheme()
        old, new = _checkpoint(seed=0), _checkpoint(seed=1)
        layer = _loaded_layer(old)
        scheme.process_weights_after_loading(layer)
        addresses = {name: getattr(layer, name).data_ptr() for name in _SHAPES}

        scheme.restore_weights_before_loading(layer)
        for name in _SHAPES:
            getattr(layer, name).data[0].copy_(new[name][0])
        scheme.process_weights_after_loading(layer)

        expected = _loaded_layer(
            {name: torch.stack((new[name][0], old[name][1])) for name in _SHAPES}
        )
        scheme.process_weights_after_loading(expected)
        for name in _SHAPES:
            with self.subTest(param=name):
                self.assertEqual(getattr(layer, name).data_ptr(), addresses[name])
                torch.testing.assert_close(
                    getattr(layer, name), getattr(expected, name), rtol=0, atol=0
                )


class GlmGluonReloadTest(CustomTestCase):
    def test_reprepare_keeps_the_native_shared_backing(self) -> None:
        """With a native shared expert, preparing reloaded weights must keep the
        packed tensors graphs captured and refill them with the new weights."""
        from sglang.srt.layers.moe.glm_mxfp4_gluon import (
            _WEIGHT_NAMES,
            GlmMxfp4GluonMoeBackend,
        )

        intermediate = 32
        shapes = (
            (1, 2 * intermediate, 3072),
            (1, 2 * intermediate, 192),
            (1, 6144, intermediate // 2),
            (1, 6144, intermediate // 32),
        )
        experts = torch.nn.Module()
        for name, shape in zip(_WEIGHT_NAMES, shapes):
            experts.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.zeros(shape, dtype=torch.uint8), requires_grad=False
                ),
            )
        backend = GlmMxfp4GluonMoeBackend()
        backend.experts = experts
        backend.layer = SimpleNamespace(
            gate=SimpleNamespace(
                weight=torch.zeros(1), e_score_correction_bias=torch.zeros(1)
            )
        )
        backend.local_experts, backend.local_intermediate = 1, intermediate
        backend.is_nextn, backend.fuse_shared_expert = False, False
        backend.prepare_weights()
        captured = backend.parameters

        for name in _WEIGHT_NAMES:
            getattr(experts, name).data.fill_(7)
        backend.prepare_weights()

        for before, after in zip(captured[2:], backend.parameters[2:]):
            self.assertEqual(after.data_ptr(), before.data_ptr())
            self.assertTrue(torch.all(after[:1] == 7))


if __name__ == "__main__":
    unittest.main()

"""Muse NVFP4 experts on Marlin go through the base ModelOpt Marlin weight prep
with both w13 global scale columns. Marlin applies the gate's scale to both
halves of w13, so a shard that Marlin pads (96 wide) is refused at load unless
its gate and up scales are exactly equal; an unpadded shard (128 wide) loads
with w13's scale collapsed to the gate column. w2's global scale is left as loaded."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization import modelopt_quant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, stage="base-a", runner_config="cpu")


class TestMuseNvFp4MarlinScales(CustomTestCase):
    def _process(self, intermediate_size, gate_up_scales):
        a2a = SimpleNamespace(
            is_none=lambda: True,
            is_deepep=lambda: False,
            is_megamoe=lambda: False,
            is_flashinfer=lambda: False,
        )
        with (
            mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
            mock.patch.object(
                modelopt_quant,
                "get_platform",
                return_value=SimpleNamespace(is_blackwell=False),
            ),
            mock.patch.object(
                modelopt_quant,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.MARLIN,
            ),
            mock.patch.object(
                modelopt_quant, "is_moe_runner_backend_explicit", return_value=True
            ),
            mock.patch.object(modelopt_quant, "get_moe_a2a_backend", return_value=a2a),
            mock.patch.object(
                modelopt_quant, "_use_nvfp4_dispatch", return_value=False
            ),
            mock.patch.object(
                modelopt_quant, "prepare_moe_nvfp4_layer_for_marlin"
            ) as prep,
        ):
            method = MuseSparkNvFp4FusedMoEMethod(
                modelopt_quant.ModelOptFp4Config(
                    is_checkpoint_nvfp4_serialized=True, group_size=16
                )
            )
            layer = torch.nn.Module()
            layer.moe_runner_config = SimpleNamespace(is_gated=True)
            method.create_weights(layer, 2, 128, intermediate_size, torch.bfloat16)
            layer.gate_up_proj_weight_scale_2.data.copy_(torch.tensor(gate_up_scales))
            layer.down_proj_weight_scale_2.data.fill_(2.0)
            error = None
            try:
                method.process_weights_after_loading(layer)
            except ValueError as e:
                error = e
        return layer, prep, error

    def test_padded_shard_with_unequal_scales_is_refused(self):
        _, prep, error = self._process(96, [[0.25, 1.0], [0.5, 0.5]])
        self.assertIsNotNone(error)
        self.assertIn("is padded to 128", str(error))
        prep.assert_not_called()

    def test_padded_shard_with_equal_scales_loads(self):
        layer, prep, error = self._process(96, [[0.25, 0.25], [0.5, 0.5]])
        self.assertIsNone(error)
        prep.assert_called_once_with(layer)
        torch.testing.assert_close(layer.w13_weight_scale_2, torch.tensor([0.25, 0.5]))
        torch.testing.assert_close(layer.w2_weight_scale_2, torch.full((2,), 2.0))

    def test_unpadded_shard_keeps_the_gate_scale(self):
        layer, prep, error = self._process(128, [[0.25, 1.0], [0.5, 0.25]])
        self.assertIsNone(error)
        prep.assert_called_once_with(layer)
        torch.testing.assert_close(layer.w13_weight_scale_2, torch.tensor([0.25, 0.5]))
        torch.testing.assert_close(layer.w2_weight_scale_2, torch.full((2,), 2.0))


if __name__ == "__main__":
    unittest.main()

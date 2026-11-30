"""Muse NVFP4 experts on Marlin hand the base method only the gate's global
scale: Muse's Marlin forward requires the post-expert norm, which cancels the
gain of running up on the gate's scale, so a padded shard (96 wide) with
unequal gate and up scales loads instead of hitting the base refusal."""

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
    def test_marlin_gets_the_gate_column_of_unequal_scales(self):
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
            method.create_weights(layer, 4, 128, 96, torch.bfloat16)
            layer.gate_up_proj_weight_scale_2.data[:, 0] = 0.25
            layer.gate_up_proj_weight_scale_2.data[:, 1] = 1.0
            method.process_weights_after_loading(layer)
        prep.assert_called_once_with(layer)
        self.assertEqual(layer.w13_weight_scale_2.shape, (4,))
        self.assertTrue(torch.all(layer.w13_weight_scale_2 == 0.25))


if __name__ == "__main__":
    unittest.main()

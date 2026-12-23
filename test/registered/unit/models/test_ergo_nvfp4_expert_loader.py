import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.models.ergo import _load_experts
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestErgoNvfp4ExpertLoader(unittest.TestCase):
    def test_global_input_scales_and_local_packed_weights(self):
        with (
            patch.object(modelopt_quant, "is_cuda", return_value=False),
            patch.object(
                modelopt_quant,
                "get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
            patch.object(
                modelopt_quant,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.FLASHINFER_TRTLLM,
            ),
        ):
            quant_method = ModelOptNvFp4FusedMoEMethod(
                ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16)
            )
        experts = SimpleNamespace(
            num_experts=4,
            quant_method=quant_method,
        )
        layer = SimpleNamespace(
            experts=experts,
            first_local_expert_id=2,
            end_local_expert_id=4,
            host_expert_weights={},
            quantize_experts_on_load=False,
        )
        for projection, scale_shape, weight_shape in (
            ("up_proj", (4, 1), (4, 3, 2)),
            ("down_proj", (4,), (4, 4, 1)),
        ):
            with self.subTest(projection=projection):
                scales = torch.tensor([0.75, 0.5, 0.25, 0.125])
                # Unloaded entries default to 1.0 and would skew the activation scale.
                input_scale = nn.Parameter(torch.ones(scale_shape), requires_grad=False)
                weights = torch.arange(
                    torch.Size(weight_shape).numel(), dtype=torch.uint8
                ).reshape(weight_shape)
                packed_weight = nn.Parameter(
                    torch.zeros_like(weights[2:]), requires_grad=False
                )
                for first_id in (0, 2):
                    _load_experts(
                        layer,
                        f"{projection}_input_scale",
                        input_scale,
                        scales[first_id : first_id + 2],
                        first_id,
                    )
                    _load_experts(
                        layer,
                        projection,
                        packed_weight,
                        weights[first_id : first_id + 2],
                        first_id,
                    )
                torch.testing.assert_close(input_scale.flatten(), scales)
                torch.testing.assert_close(packed_weight, weights[2:])


if __name__ == "__main__":
    unittest.main()

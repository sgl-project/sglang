# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for MuseGlimmer vision module quantization behavior under FP8."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMuseGlimmerVisionQuantization(CustomTestCase):
    def test_vision_modules_unquantized_under_online_fp8(self):
        config = SimpleNamespace(
            language_model_only=False,
            vision_config=SimpleNamespace(),
            projector_hidden_size=4096,
            hidden_size=6656,
            rms_norm_eps=1e-5,
            output_soft_cap_temp=None,
            vocab_size=202048,
            output_multiplier=1.0,
        )
        online_fp8 = Fp8Config(is_checkpoint_fp8_serialized=False)
        serialized_fp8 = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
        )
        other_serialized = SimpleNamespace(get_name=lambda: "modelopt_fp4")

        cases = (
            ("online_fp8", online_fp8, None),
            ("serialized_fp8", serialized_fp8, serialized_fp8),
            ("other_serialized", other_serialized, other_serialized),
            ("unquantized", None, None),
        )

        for label, quant_cfg, expected_vision_cfg in cases:
            with (
                self.subTest(mode=label),
                mock.patch(
                    "sglang.srt.models.muse_glimmer.MuseGlimmerForCausalLM.__init__",
                    return_value=None,
                ) as base_init,
                mock.patch(
                    "sglang.srt.models.muse_glimmer.MuseGlimmerVisionModel"
                ) as vision_cls,
                mock.patch(
                    "sglang.srt.models.muse_glimmer.MuseGlimmerVisionAdapter"
                ) as adapter_cls,
                mock.patch(
                    "sglang.srt.models.muse_glimmer.ReplicatedLinear"
                ) as proj_cls,
                mock.patch("sglang.srt.models.muse_glimmer.RMSNorm"),
            ):
                MuseGlimmerForConditionalGeneration(config, quant_config=quant_cfg)

                self.assertIs(base_init.call_args.kwargs["quant_config"], quant_cfg)
                self.assertIs(
                    vision_cls.call_args.kwargs["quant_config"], expected_vision_cfg
                )
                self.assertIs(
                    adapter_cls.call_args.kwargs["quant_config"], expected_vision_cfg
                )
                self.assertIs(
                    proj_cls.call_args.kwargs["quant_config"], expected_vision_cfg
                )


if __name__ == "__main__":
    unittest.main()

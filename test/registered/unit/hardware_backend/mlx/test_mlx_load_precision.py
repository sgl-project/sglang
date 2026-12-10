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
"""Unit tests for the MLX load-time compute-dtype cast and lm_head quantization.

No real weights: a toy module carries the four parameter kinds that matter —
float32 quantization scales, a bf16 float weight, a packed uint32 4-bit weight,
and the router's selection-only bias. The cast must rewrite only the float
tensors, and lm_head quantization must replace the module and shrink it.
"""

from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn

from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
from sglang.test.ci.ci_register import register_mlx_ci
from sglang.test.test_utils import CustomTestCase

register_mlx_ci(est_time=5, suite="extra-unit-test-mlx")


class _ToyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(64, 64, bias=False)
        # Packed 4-bit weight plus float32 scales, as a 4-bit export loads.
        self.packed = mx.zeros((64, 8), dtype=mx.uint32)
        self.scales = mx.ones((64, 1), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((60,), dtype=mx.float32)


class _ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [_ToyLayer()]
        self.lm_head = nn.Linear(64, 128, bias=False)


def _dtypes(model: nn.Module) -> dict[str, mx.Dtype]:
    return {
        "up_proj": model.layers[0].up_proj.weight.dtype,
        "packed": model.layers[0].packed.dtype,
        "scales": model.layers[0].scales.dtype,
        "router_bias": model.layers[0].e_score_correction_bias.dtype,
        "lm_head": model.lm_head.weight.dtype,
    }


class TestCastFloatParameters(CustomTestCase):
    def test_casts_float_tensors_and_keeps_packed_weights(self):
        runner = object.__new__(MlxModelRunner)
        runner.model = _ToyModel()
        runner.model.layers[0].up_proj.weight = mx.zeros((64, 64), dtype=mx.bfloat16)
        mx.eval(runner.model.parameters())

        before = runner._cast_float_parameters(mx.float16)

        self.assertEqual(before, ["mlx.core.bfloat16", "mlx.core.float32"])
        after = _dtypes(runner.model)
        self.assertEqual(after["up_proj"], mx.float16)
        self.assertEqual(after["lm_head"], mx.float16)
        self.assertEqual(after["scales"], mx.float16)
        # Packed 4-bit weights are not float tensors.
        self.assertEqual(after["packed"], mx.uint32)
        # Selection-only router bias keeps its dtype: a rounding flip there
        # changes which experts a token routes to.
        self.assertEqual(after["router_bias"], mx.float32)

    def test_mixed_model_casts_lm_head_too(self):
        runner = object.__new__(MlxModelRunner)
        runner.model = _ToyModel()
        mx.eval(runner.model.parameters())

        runner._cast_float_parameters(mx.float16)
        self.assertEqual(_dtypes(runner.model)["lm_head"], mx.float16)


class TestQuantizeLmHead(CustomTestCase):
    def test_quantizes_head_in_place(self):
        runner = object.__new__(MlxModelRunner)
        runner.model = _ToyModel()
        mx.eval(runner.model.parameters())
        before = MlxModelRunner._module_bytes(runner.model.lm_head)

        runner._quantize_lm_head(8)

        head = runner.model.lm_head
        self.assertTrue(hasattr(head, "scales"))
        self.assertLess(MlxModelRunner._module_bytes(head), before)

    def test_no_head_is_a_no_op(self):
        runner = object.__new__(MlxModelRunner)
        runner.model = nn.Module()
        runner._quantize_lm_head(8)  # must not raise


if __name__ == "__main__":
    unittest.main()

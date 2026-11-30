"""Unit coverage for Humming W4AFP8 packing and stacked block-FP8 scale shapes."""

from __future__ import annotations

import math
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.quantization.humming import (  # noqa: E402
    HummingConfig,
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
    _convert_humming_tensors,
    _StackedBlockFp8CheckpointWeightSchema,
    _W4AFp8CheckpointWeightSchema,
)

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class TestW4AFp8CheckpointSchema(CustomTestCase):
    def test_shape_k_must_preserve_groups(self):
        schema = _W4AFp8CheckpointWeightSchema(group_size=128)
        with self.assertRaises(ValueError):
            schema.get_tensors_attrs(
                shape_n=64, shape_k=192, param_dtype=torch.bfloat16
            )

    def test_config_carries_declared_group_size(self):
        """HummingConfig must not silently fall back to the default group size.

        W4AFp8Config.from_config() ignores the checkpoint's group_size; the
        Humming wrapper is responsible for carrying the declared value into
        the per-layer weight config.
        """
        config = HummingConfig(
            {
                "quant_method": "w4afp8",
                "group_size": 64,
                "weight_block_size": [128, 128],
            }
        )
        weight_config, _ = config.get_checkpoint_configs_for_layer("moe")
        self.assertEqual(weight_config["group_size"], 64)

        default_config = HummingConfig(
            {"quant_method": "w4afp8", "weight_block_size": [128, 128]}
        )
        weight_config, _ = default_config.get_checkpoint_configs_for_layer("moe")
        self.assertEqual(weight_config["group_size"], 128)

        # An explicit null must be carried (and later rejected by schema
        # validation), not silently replaced with the default.
        null_config = HummingConfig(
            {
                "quant_method": "w4afp8",
                "group_size": None,
                "weight_block_size": [128, 128],
            }
        )
        weight_config, _ = null_config.get_checkpoint_configs_for_layer("moe")
        self.assertIsNone(weight_config["group_size"])
        with self.assertRaises(ValueError):
            _W4AFp8CheckpointWeightSchema(group_size=weight_config["group_size"])

    def test_config_carries_declared_weight_block_size(self):
        """Checkpoint-declared block geometry must survive config translation.

        Scale shapes and the MLA post-processing both read this value; losing a
        non-default declaration quantizes with the wrong block layout.
        """
        config = HummingConfig(
            {
                "quant_method": "w4afp8",
                "weight_block_size": [64, 64],
            }
        )
        self.assertEqual(config.weight_block_size, [64, 64])
        _, fp8_config = config.get_checkpoint_configs_for_layer("moe")
        self.assertEqual(fp8_config["weight_block_size"], [64, 64])

        default_config = HummingConfig({"quant_method": "w4afp8"})
        self.assertEqual(default_config.weight_block_size, [128, 128])


class TestStackedBlockFp8Schema(CustomTestCase):
    @staticmethod
    def _make_schema(weight_block_size=(128, 128)):
        base = SimpleNamespace(
            quant_method="fp8",
            weight_block_size=list(weight_block_size),
            weight_scale_key="weight_scale_inv",
            get_tensors_attrs=lambda **kwargs: {
                "weight": {
                    "shape": (kwargs["shape_n"], kwargs["shape_k"]),
                    "dtype": torch.float8_e4m3fn,
                    "extra_attrs": {},
                },
                "weight_scale_inv": {
                    "shape": (),
                    "dtype": torch.float32,
                    "extra_attrs": {},
                },
            },
        )
        return _StackedBlockFp8CheckpointWeightSchema(base)

    def test_stacked_scale_rows_use_per_stack_ceil(self):
        """Unequal output partitions each round up to their own block count.

        A gate of 96 rows and an up of 32 rows both occupy one 128-row scale
        block; the stacked checkpoint therefore stores 2 scale rows, not
        ceil((96+32)/128) == 1. Reading the naive shape would misalign every
        scale after the first stack.
        """
        schema = self._make_schema()
        attrs = schema.get_stacked_tensors_attrs(
            shape_n_stacks=[96, 32],
            shape_k=256,
            param_dtype=torch.bfloat16,
        )
        self.assertEqual(attrs["weight_scale_inv"]["shape"], (2, 2))

        # Equal partitions that align with the block size collapse to the
        # naive shape, so the distinction only shows up on unequal stacks.
        aligned = schema.get_stacked_tensors_attrs(
            shape_n_stacks=[128, 128],
            shape_k=256,
            param_dtype=torch.bfloat16,
        )
        self.assertEqual(aligned["weight_scale_inv"]["shape"], (2, 2))
        self.assertEqual(
            aligned["weight_scale_inv"]["shape"][0],
            sum(math.ceil(n / 128) for n in [128, 128]),
        )

    def test_single_tensor_scale_shape_uses_ceil(self):
        schema = self._make_schema()
        attrs = schema.get_tensors_attrs(
            shape_n=96, shape_k=384, param_dtype=torch.bfloat16, num_experts=4
        )
        self.assertEqual(attrs["weight_scale_inv"]["shape"], (4, 1, 3))


class TestHummingSchemaConversion(CustomTestCase):
    def setUp(self):
        # These cases exercise actual schema conversions on CPU tensors. Only
        # the CUDA device context is suppressed; no quantization kernels run.
        self.cuda_context = patch(
            "torch.cuda.device", side_effect=lambda _: nullcontext()
        )
        self.cuda_context.start()
        self.addCleanup(self.cuda_context.stop)

    def test_modelopt_nvfp4_preserves_secondary_input_scale(self):
        from humming.schema.modelopt import (
            ModeloptNvfp4InputSchema,
            ModeloptNvfp4WeightSchema,
        )

        tensors = {
            "weight": torch.zeros((4, 16), dtype=torch.uint8),
            "weight_scale": torch.ones((4, 2), dtype=torch.float8_e4m3fn),
            "weight_scale_2": torch.tensor([2.0, 4.0]),
            "input_scale": torch.tensor([0.5, 0.75]),
        }
        weight_schema, input_schema, converted = _convert_humming_tensors(
            ModeloptNvfp4WeightSchema(),
            ModeloptNvfp4InputSchema(quant_algo="nvfp4"),
            tensors,
            shape_n_stacks=[2, 2],
            shape_k_stacks=[32],
            param_dtype=torch.bfloat16,
        )
        self.assertEqual(weight_schema.weight_scale_2_type.value, "channel")
        self.assertEqual(
            input_schema.input_quant_mode.value, "static_tensor_dynamic_group"
        )
        self.assertNotIn("input_scale", converted)
        torch.testing.assert_close(converted["input_scale_2"], torch.tensor([0.75]))
        torch.testing.assert_close(
            converted["weight_scale_2"],
            torch.tensor([2.0, 2.0, 4.0, 4.0], dtype=torch.bfloat16),
        )

    def test_dynamic_override_removes_checkpoint_static_scale(self):
        from humming.schema import HummingInputSchema
        from humming.schema.fp8 import Fp8InputSchema, Fp8WeightSchema

        _, input_schema, converted = _convert_humming_tensors(
            Fp8WeightSchema(),
            Fp8InputSchema(activation_scheme="static"),
            {
                "weight": torch.ones((2, 8), dtype=torch.float8_e4m3fn),
                "weight_scale": torch.tensor([3.0]),
                "input_scale": torch.tensor([0.5]),
            },
            shape_n_stacks=[2],
            shape_k_stacks=[8],
            param_dtype=torch.bfloat16,
            force_input_schema=HummingInputSchema(
                a_dtype="float8e4m3", input_quant_mode="dynamic_token"
            ),
        )
        self.assertEqual(input_schema.input_quant_mode.value, "dynamic_token")
        self.assertNotIn("input_scale", converted)
        self.assertNotIn("input_scale_2", converted)

    def test_prepare_replacements_are_registered_before_transform(self):
        from humming.schema import HummingWeightSchema
        from humming.schema.fp8 import Fp8InputSchema

        from sglang.srt.layers.quantization import humming

        layer = torch.nn.Module()
        layer.with_bias = False
        method = HummingLinearMethod(
            HummingLayerQuantizationConfig(
                weight_schema=HummingWeightSchema(b_dtype="float4e2m1"),
                input_schema=Fp8InputSchema(activation_scheme="static"),
            )
        )
        method.create_weights(
            layer,
            input_size_per_partition=8,
            output_partition_sizes=[2],
            input_size=8,
            output_size=2,
            params_dtype=torch.bfloat16,
        )
        layer.weight.data.fill_(1)
        layer.weight_scale.data.fill_(2)
        layer.input_scale.data.fill_(0.5)
        replacement = torch.full((2, 2), 17, dtype=torch.int32)

        def prepare(**kwargs):
            # E0Mx preparation replaces packed tensor entries in-place.
            kwargs["tensors"]["weight"] = replacement

        def transform(transformed_layer):
            torch.testing.assert_close(transformed_layer.weight, replacement)
            torch.testing.assert_close(
                transformed_layer.input_scale, torch.tensor([0.5])
            )

        with (
            patch.object(
                humming.HummingMethod, "prepare_layer_meta", side_effect=prepare
            ),
            patch.object(
                humming.HummingMethod, "transform_humming_layer", side_effect=transform
            ),
        ):
            method.process_weights_after_loading(layer)


class TestHummingCheckpointConfig(CustomTestCase):
    def test_static_input_override_requires_checkpoint_calibration(self):
        from sglang.srt.environ import envs

        for quant_mode, extra_config in (
            ("static_tensor", {"dtype": "float8e4m3"}),
            ("static_tensor_dynamic_group", {"dtype": "float4e2m1", "group_size": 16}),
        ):
            with (
                self.subTest(quant_mode=quant_mode),
                patch.object(
                    envs.SGLANG_HUMMING_ONLINE_QUANT_CONFIG,
                    "get",
                    return_value={"dtype": "float4e2m1", "group_size": 32},
                ),
                patch.object(
                    envs.SGLANG_HUMMING_INPUT_QUANT_CONFIG,
                    "get",
                    return_value={"quant_mode": quant_mode, **extra_config},
                ),
            ):
                config = HummingConfig()
                with self.assertRaisesRegex(
                    ValueError, "calibrated checkpoint input scales"
                ):
                    config.get_quant_config_for_layer("model.layers.0.proj", "linear")


if __name__ == "__main__":
    unittest.main()

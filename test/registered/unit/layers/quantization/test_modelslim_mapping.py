"""ModelSlim name resolution and weight dtypes, using small CPU layers."""

import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.modelslim.modelslim import (
    ModelSlimConfig,
    ModelSlimLinearMethod,
)
from sglang.srt.model_loader.auto_loader import WeightsMapper

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestModelSlimMapping(CustomTestCase):
    def make_linear(self, config, prefix):
        """Build a small CPU layer: input width 4, output width 6."""
        with torch.device("cpu"):
            return ReplicatedLinear(
                4,
                6,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix=prefix,
            )

    def test_qwen_qkvz_uses_model_mapping_and_creates_int8_weights(self):
        """Use qkv + z descriptions to create an INT8 qkvz weight."""
        parent = "model.layers.0.linear_attn."
        mapping = {"in_proj_qkvz": ["in_proj_qkv", "in_proj_z"]}
        config = ModelSlimConfig(
            {parent + part + ".weight": "W8A8" for part in mapping["in_proj_qkvz"]}
        )
        config.update_packed_modules_mapping(mapping)
        layer = self.make_linear(config, parent + "in_proj_qkvz")
        self.assertIsInstance(layer.quant_method, ModelSlimLinearMethod)
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertEqual(layer.weight.shape, (6, 4))
        self.assertEqual(
            config._resolve_linear_quant_prefixes(parent + "in_proj_qkvz"),
            [parent + "in_proj_qkv", parent + "in_proj_z"],
        )

    def test_mapper_preserves_auxiliary_entries_and_is_repeatable(self):
        """Rename qkv.weight, qkv.weight_scale and qkv.weight_offset together.

        Keep global settings; repeating the mapper must change nothing.
        """
        fields = {
            "weight": "W8A8_DYNAMIC",
            "weight_scale": "FLOAT",
            "weight_offset": "FLOAT",
        }
        original = {
            "model.visual.attn.qkv." + field: value for field, value in fields.items()
        }
        original.update(
            {
                "quant_method": "modelslim",
                "packed_modules_mapping": {"qkv_proj": ["q_proj", "k_proj", "v_proj"]},
            }
        )
        config = ModelSlimConfig(original)
        mapper = WeightsMapper(
            orig_to_new_prefix={"model.visual.": "visual."},
            orig_to_new_suffix={".qkv": ".qkv_proj"},
        )
        before_mapper = deepcopy(mapper)
        config.apply_weight_name_mapper(mapper)
        expected = {
            **original,
            **{
                "visual.attn.qkv_proj." + field: value
                for field, value in fields.items()
            },
        }
        self.assertEqual(config.quant_description, expected)
        config.apply_weight_name_mapper(mapper)
        self.assertEqual(config.quant_description, expected)
        self.assertEqual(mapper, before_mapper)
        layer = self.make_linear(config, "visual.attn.qkv_proj")
        self.assertEqual(layer.weight.dtype, torch.int8)
        self.assertTrue(layer.scheme.is_dynamic)
        self.assertTrue(hasattr(layer, "weight_scale"))

    def test_mapper_conflict_leaves_description_unchanged(self):
        """If qkv -> qkv_proj would mix W8A8 and FLOAT, raise and keep the config."""
        config = ModelSlimConfig(
            {"attn.qkv.weight": "W8A8", "attn.qkv_proj.weight": "FLOAT"}
        )
        before = deepcopy(config.quant_description)
        with self.assertRaisesRegex(ValueError, "Conflicting ModelSlim descriptions"):
            config.apply_weight_name_mapper(
                WeightsMapper(orig_to_new_substr={"attn.qkv": "attn.qkv_proj"})
            )
        self.assertEqual(config.quant_description, before)

    def test_incomplete_mixed_and_ambiguous_layouts_raise(self):
        """Require all q/k/v parts with one scheme; reject whole + split layouts."""
        parts = {
            "visual.attn." + part + ".weight": "W8A8"
            for part in ("q_proj", "k_proj", "v_proj")
        }
        cases = (
            ({"visual.attn.q_proj.weight": "W8A8"}, "Missing ModelSlim"),
            (
                {**parts, "visual.attn.v_proj.weight": "FLOAT"},
                "same quantization scheme",
            ),
            ({**parts, "visual.attn.qkv_proj.weight": "W8A8"}, "Ambiguous ModelSlim"),
            ({**parts, "visual.attn.qkv.weight": "W8A8"}, "Ambiguous ModelSlim"),
        )
        for entries, error in cases:
            with (
                self.subTest(entries=entries),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.make_linear(ModelSlimConfig(entries), "visual.attn.qkv_proj")

    def test_zero_width_components_are_optional_only_with_matching_sizes(self):
        """Allow missing V for sizes [8, 4, 0], but not for a shorter size list."""
        parent = "model.layers.0.self_attn."
        config = ModelSlimConfig(
            {
                parent + part + ".weight": "W8A8"
                for part in ("index_q_proj", "index_k_proj")
            }
        )
        config.update_packed_modules_mapping(
            {"index_qkv_proj": ["index_q_proj", "index_k_proj", "index_v_proj"]}
        )
        scheme = config.get_linear_scheme(
            SimpleNamespace(output_sizes=[8, 4, 0]), parent + "index_qkv_proj"
        )
        self.assertIsNotNone(scheme)
        with self.assertRaisesRegex(ValueError, "Missing ModelSlim"):
            config.get_linear_scheme(
                SimpleNamespace(output_sizes=[8, 4]), parent + "index_qkv_proj"
            )


if __name__ == "__main__":
    unittest.main()

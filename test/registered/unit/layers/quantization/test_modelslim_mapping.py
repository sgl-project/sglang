"""ModelSlim name resolution and weight dtypes, using small CPU layers."""

import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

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

    _CHECKPOINT_NAME = "model.visual.blocks.0.attn.qkv.weight"
    _RUNTIME_NAME = "visual.blocks.0.attn.qkv_proj.weight"

    @staticmethod
    def _vision_quant_config(model_cls, quant_config):
        """Build ``model_cls`` with a stub vision tower; return its quant config."""
        from sglang.srt.configs.qwen3_vl import Qwen3VLConfig
        from sglang.srt.models import qwen3_vl
        from sglang.srt.runtime_context import get_context, get_parallel

        config = Qwen3VLConfig(vision_config={"deepstack_visual_indexes": []})
        config.encoder_only = True
        config.rope_scaling = {}
        config.vocab_size = config.text_config.vocab_size
        with (
            get_context().override_server_args(),
            get_parallel().override(pp_group=None),
            patch.object(
                qwen3_vl, "Qwen3VLMoeVisionModel", return_value=torch.nn.Identity()
            ) as vision,
        ):
            model_cls(config, quant_config)
        return vision.call_args.kwargs["quant_config"]

    @staticmethod
    def _opt_in_config_types():
        from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config

        class VisionOptInConfig(W8A8Int8Config):
            """Maps names again on every call, unlike ModelSlim."""

            def quantizes_vision_encoder(self) -> bool:
                return True

            def apply_weight_name_mapper(self, mapper):
                self.quant_description = mapper.apply_dict(self.quant_description)

        class NestedOptInConfig(VisionOptInConfig):
            """Maps a nested dict in place."""

            def apply_weight_name_mapper(self, mapper):
                layers = self.quant_description["layers"]
                mapped = mapper.apply_dict(layers)
                layers.clear()
                layers.update(mapped)

        return W8A8Int8Config, VisionOptInConfig, NestedOptInConfig

    def test_qwen_vision_shares_the_loader_mapped_config(self):
        """The base class reuses the config the loader mapped, mapped once."""
        from sglang.srt.models import qwen3_vl

        W8A8Int8Config, VisionOptInConfig, _ = self._opt_in_config_types()
        model_cls = qwen3_vl.Qwen3VLForConditionalGeneration
        self.assertIsNone(self._vision_quant_config(model_cls, W8A8Int8Config({})))

        description = {self._CHECKPOINT_NAME: "W8A8"}
        for quant_config in (
            VisionOptInConfig(dict(description)),
            ModelSlimConfig(dict(description)),
        ):
            with self.subTest(config_type=type(quant_config).__name__):
                # As model_loader/loader.py does before building the model.
                quant_config.apply_weight_name_mapper(model_cls.hf_to_sglang_mapper)
                vision_config = self._vision_quant_config(model_cls, quant_config)
                self.assertIs(vision_config, quant_config)
                self.assertEqual(
                    vision_config.quant_description[self._RUNTIME_NAME], "W8A8"
                )
                self.assertFalse(
                    any(
                        "qkv_proj_proj" in name
                        for name in vision_config.quant_description
                    )
                )

    def test_qwen_vision_maps_a_copy_without_the_language_mapper(self):
        """A subclass without the mapper, as Qwen3.5, gets a mapped copy."""
        from sglang.srt.models import qwen3_vl

        _, VisionOptInConfig, _ = self._opt_in_config_types()

        class NoMapperQwen3VL(qwen3_vl.Qwen3VLForConditionalGeneration):
            hf_to_sglang_mapper = None

        description = {self._CHECKPOINT_NAME: "W8A8"}
        quant_config = VisionOptInConfig(dict(description))
        vision_config = self._vision_quant_config(NoMapperQwen3VL, quant_config)
        self.assertIsNot(vision_config, quant_config)
        self.assertEqual(vision_config.quant_description[self._RUNTIME_NAME], "W8A8")
        self.assertEqual(quant_config.quant_description, description)

    def test_qwen_vision_copy_isolates_nested_state(self):
        """Mapping a nested dict in place leaves the language config unchanged."""
        from sglang.srt.models import qwen3_vl

        _, _, NestedOptInConfig = self._opt_in_config_types()

        class NoMapperQwen3VL(qwen3_vl.Qwen3VLForConditionalGeneration):
            hf_to_sglang_mapper = None

        layers = {self._CHECKPOINT_NAME: "W8A8"}
        quant_config = NestedOptInConfig({"layers": dict(layers)})
        vision_config = self._vision_quant_config(NoMapperQwen3VL, quant_config)
        self.assertEqual(
            vision_config.quant_description["layers"], {self._RUNTIME_NAME: "W8A8"}
        )
        self.assertEqual(quant_config.quant_description["layers"], layers)


if __name__ == "__main__":
    unittest.main()

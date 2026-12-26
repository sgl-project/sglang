"""Unit tests for config-driven NextN layer weight mapping and Quark exclusions."""

import re
import unittest
from types import SimpleNamespace

from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm4_moe import (
    GlmMoeDsaForCausalLMNextN,
    glm_nextn_mtp_fused_experts_excluded,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

DEPTHS = (61, 45, 48, 78, 1)


def _expected_layer_id(depth: int) -> int:
    return 0 if depth == 1 else depth


class TestDeepseekNextNLayerMapper(CustomTestCase):
    def _mapper(self, depth: int) -> WeightsMapper:
        return DeepseekV3ForCausalLMNextN.get_hf_to_sglang_mapper(
            SimpleNamespace(num_hidden_layers=depth)
        )

    def test_attention_and_expert_names_across_depths(self):
        for depth in DEPTHS:
            layer_id = _expected_layer_id(depth)
            mapper = self._mapper(depth)
            for root in ("model.", ""):
                for leaf in (
                    "self_attn.q_b_proj",
                    "self_attn.kv_b_proj",
                    "self_attn.indexer.wq_b",
                    "mlp.experts.0.up_proj",
                ):
                    with self.subTest(depth=depth, root=root, leaf=leaf):
                        self.assertEqual(
                            mapper._map_name(f"{root}layers.{layer_id}.{leaf}"),
                            f"{root}decoder.{leaf}",
                        )

    def test_special_modules_live_outside_decoder(self):
        for depth in DEPTHS:
            layer_id = _expected_layer_id(depth)
            mapper = self._mapper(depth)
            for root in ("model.", ""):
                for name in ("enorm", "hnorm", "eh_proj", "shared_head.norm"):
                    for suffix in ("", ".weight", ".*"):
                        with self.subTest(
                            depth=depth, root=root, name=name, suffix=suffix
                        ):
                            self.assertEqual(
                                mapper._map_name(
                                    f"{root}layers.{layer_id}.{name}{suffix}"
                                ),
                                f"{root}{name}{suffix}",
                            )

    def test_layer_and_component_boundaries(self):
        for depth in DEPTHS:
            layer_id = _expected_layer_id(depth)
            mapper = self._mapper(depth)
            for root in ("model.", ""):
                for untouched in (
                    f"{root}layers.{layer_id}0.self_attn.q_b_proj",
                    f"{root}layers.{layer_id + 1}.self_attn.q_b_proj",
                    f"{root}embed_tokens",
                    f"{root}decoder.self_attn.q_b_proj",
                ):
                    with self.subTest(depth=depth, untouched=untouched):
                        self.assertEqual(mapper._map_name(untouched), untouched)

        mapper_61 = self._mapper(61)
        for root in ("model.", ""):
            for leaf in ("enormous", "hnorm2", "eh_projection", "shared_head.normal"):
                with self.subTest(root=root, leaf=leaf):
                    self.assertEqual(
                        mapper_61._map_name(f"{root}layers.61.{leaf}"),
                        f"{root}decoder.{leaf}",
                    )

    def test_fp8_attention_exclusions_and_mxfp4_wildcards(self):
        attention = (
            "q_a_proj",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_b_proj",
            "o_proj",
            "indexer.wq_b",
            "indexer.wk",
            "indexer.weights_proj",
        )
        for depth in DEPTHS:
            layer_id = _expected_layer_id(depth)
            mapper = self._mapper(depth)
            for root in ("model.", ""):
                excluded = [
                    f"{root}layers.{layer_id}.self_attn.{name}" for name in attention
                ]
                mapped = mapper.apply_list(excluded)
                self.assertEqual(
                    mapped,
                    [f"{root}decoder.self_attn.{name}" for name in attention],
                )
                self.assertNotIn(f"{root}decoder.mlp.experts.0.up_proj", mapped)

            self.assertEqual(
                mapper.apply_list(
                    [f"model.layers.{layer_id}.*", f"model.layers.{layer_id}*"]
                ),
                ["model.decoder.*", "model.decoder*"],
            )

    def test_glm_subclass_override_preserved(self):
        class _DerivedGlmNextN(GlmMoeDsaForCausalLMNextN):
            pass

        config = SimpleNamespace(num_hidden_layers=78)
        raw_excludes = [
            "model.layers.78.self_attn.q_proj",
            "model.layers.78.mlp.experts.0.up_proj",
        ]
        for model_cls in (GlmMoeDsaForCausalLMNextN, _DerivedGlmNextN):
            with self.subTest(cls=model_cls.__name__):
                mapper = model_cls.get_hf_to_sglang_mapper(config)
                self.assertIs(mapper, GlmMoeDsaForCausalLMNextN.hf_to_sglang_mapper)
                mapped = mapper.apply_list(raw_excludes)
                self.assertEqual(mapped, raw_excludes)
                self.assertTrue(
                    glm_nextn_mtp_fused_experts_excluded(
                        SimpleNamespace(exclude_layers=mapped),
                        config.num_hidden_layers,
                    )
                )

    def test_quark_whole_layer_exclusion(self):
        dummy_self = SimpleNamespace()
        for depth in DEPTHS:
            config = SimpleNamespace(num_hidden_layers=depth)
            layer_id = _expected_layer_id(depth)
            mapper = self._mapper(depth)
            for root in ("model.", ""):
                for name in (f"{root}layers.{layer_id}", f"{root}decoder"):
                    for pattern, should_disable in (
                        (name, True),
                        (f"{name}*", True),
                        (f"{name}.*", True),
                        (f"re:^{re.escape(name)}$", True),
                        (f"{name}.self_attn.*", False),
                        (f"{name}.enorm", False),
                        (rf"re:^{re.escape(name)}\.self_attn.*", False),
                    ):
                        with self.subTest(depth=depth, pattern=pattern):
                            quant = SimpleNamespace(
                                get_name=lambda: "quark",
                                exclude_layers=[pattern],
                                quant_config={},
                                kv_cache_group=None,
                            )
                            QuarkConfig.apply_weight_name_mapper(quant, mapper)
                            result = (
                                DeepseekV3ForCausalLMNextN._resolve_nextn_quant_config(
                                    dummy_self, config, quant
                                )
                            )
                            self.assertIs(result, None if should_disable else quant)

    def test_invalid_num_hidden_layers(self):
        dummy_self = SimpleNamespace()
        quant = SimpleNamespace(get_name=lambda: "quark", exclude_layers=[])
        for fields in [{}] + [
            {"num_hidden_layers": value} for value in (0, -1, True, False, 1.0, "61")
        ]:
            config = SimpleNamespace(**fields)
            with self.subTest(fields=fields):
                with self.assertRaisesRegex(
                    ValueError, "positive integer num_hidden_layers"
                ):
                    DeepseekV3ForCausalLMNextN.get_hf_to_sglang_mapper(config)
                with self.assertRaisesRegex(
                    ValueError, "positive integer num_hidden_layers"
                ):
                    DeepseekV3ForCausalLMNextN._resolve_nextn_quant_config(
                        dummy_self, config, quant
                    )


if __name__ == "__main__":
    unittest.main()

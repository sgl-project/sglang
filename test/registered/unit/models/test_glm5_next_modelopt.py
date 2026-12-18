import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.models import glm5_next
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.models.glm5_next_nextn import Glm5NextForConditionalGenerationNextN
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

NVIDIA_EXCLUDE_MODULES = [
    "model.language_model.embed_tokens",
    "model.language_model.layers.11.self_attn*",
    "model.language_model.layers.11.mlp.gate",
    "model.language_model.layers.11.mlp.shared_experts*",
    "model.visual*",
]

RADIXARK_EXCLUDE_MODULES = [
    "model.language_model.embed_tokens",
    "model.language_model.layers.11.self_attn*",
    "model.language_model.layers.11.mlp.gate",
    "model.visual*",
    "model.embed_tokens",
    "model.layers.11.self_attn*",
    "model.layers.11.mlp.gate",
    "model.language_model.layers.45*",
    "model.layers.45*",
    "visual*",
]


class TestGlm5NextModelOpt(CustomTestCase):
    def _config(self, exclude_modules):
        config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            exclude_modules=exclude_modules,
        )
        config.apply_weight_name_mapper(
            Glm5NextForConditionalGeneration.hf_to_sglang_mapper
        )
        return config

    def _hf_config(self):
        return SimpleNamespace(
            text_config=SimpleNamespace(
                first_k_dense_replace=3,
                num_hidden_layers=45,
                n_shared_experts=1,
            )
        )

    def test_checkpoint_exclusions_match_sglang_module_names(self):
        checkpoints = {
            "nvidia/GLM-5.3-Flash-NVFP4": NVIDIA_EXCLUDE_MODULES,
            "RadixArk/GLM-5.3-Flash-NVFP4": RADIXARK_EXCLUDE_MODULES,
        }

        for checkpoint, exclude_modules in checkpoints.items():
            with self.subTest(checkpoint=checkpoint):
                config = self._config(exclude_modules)
                self.assertTrue(config.is_layer_excluded("model.embed_tokens"))
                self.assertTrue(
                    config.is_layer_excluded("model.layers.11.self_attn.kv_b_proj")
                )
                self.assertTrue(config.is_layer_excluded("model.layers.11.mlp.gate"))
                self.assertTrue(
                    config.is_layer_excluded("visual.blocks.0.attn.qkv_proj")
                )

    def test_nvidia_mixed_precision_shared_experts_disable_fusion(self):
        config = self._config(NVIDIA_EXCLUDE_MODULES)

        reason = Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
            self._hf_config(), config
        )

        self.assertIn("shared experts unquantized", reason)

    def test_radixark_uniform_fp4_shared_experts_keep_fusion(self):
        config = self._config(RADIXARK_EXCLUDE_MODULES)
        a2a_backend = SimpleNamespace(is_deepep=lambda: False)

        with (
            patch.object(glm5_next, "_is_cuda", True),
            patch.object(glm5_next, "_device_sm", 100),
            patch.object(glm5_next, "get_moe_a2a_backend", return_value=a2a_backend),
            get_parallel().override(moe_ep_size=1),
        ):
            reason = (
                Glm5NextForConditionalGeneration.shared_experts_fusion_disable_reason(
                    self._hf_config(), config
                )
            )

        self.assertIsNone(reason)

    def test_nextn_mapper_routes_checkpoint_names_to_runtime_modules(self):
        """Draft quant lookups miss unless checkpoint names reach NextN module paths."""
        mapper = Glm5NextForConditionalGenerationNextN.get_hf_to_sglang_mapper(
            self._hf_config()
        )
        cases = {
            "model.language_model.layers.45.mlp.experts.7.up_proj": "model.decoder.mlp.experts.7.up_proj",
            "model.language_model.layers.45.eh_proj.weight": "model.eh_proj.weight",
            "model.layers.45.eh_proj.weight": "model.eh_proj.weight",
            "model.language_model.layers.45.enorm.weight": "model.enorm.weight",
            "model.language_model.layers.44.mlp.experts.3.up_proj": "model.layers.44.mlp.experts.3.up_proj",
            "model.visual.blocks.0.attn.proj": "visual.blocks.0.attn.proj",
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(mapper._map_name(source), expected)


class TestGlm5NextTextOnlyLoading(CustomTestCase):
    def test_text_only_skips_vision_but_preserves_the_language_model(self):
        """Text-only PD must not build a tower or load visual checkpoint tensors."""
        for text_only in (False, True):
            with self.subTest(text_only=text_only):
                text = SimpleNamespace(
                    q_lora_rank=None,
                    tie_word_embeddings=True,
                    vocab_size=8,
                    hidden_size=4,
                    mhc=False,
                    rope_scaling={"mrope_section": [1, 1, 1]},
                    n_routed_experts=0,
                )
                config = SimpleNamespace(
                    text_config=text,
                    vision_config=SimpleNamespace(),
                    language_model_only=text_only,
                )
                language = torch.nn.Module()
                language.layers = torch.nn.ModuleList()
                language.embed_tokens = torch.nn.Embedding(8, 4)
                vision = torch.nn.Module()
                vision.proj = torch.nn.Linear(4, 4, bias=False)

                def prepare_vision(_):
                    if text_only:
                        raise AssertionError(
                            "text-only mode configured the vision tower"
                        )

                def build_vision(*args, **kwargs):
                    if text_only:
                        raise AssertionError(
                            "text-only mode allocated the vision tower"
                        )
                    return vision

                with (
                    patch.object(
                        glm5_next.vision_utils,
                        "update_vit_attn_dummy_heads_config",
                        side_effect=prepare_vision,
                    ),
                    patch.object(glm5_next, "Glm5NextModel", return_value=language),
                    patch.object(
                        glm5_next, "Glm5NextVisionModel", side_effect=build_vision
                    ),
                    patch.object(
                        glm5_next, "LogitsProcessor", return_value=torch.nn.Identity()
                    ),
                    patch.object(glm5_next, "is_deepseek_dsa", return_value=False),
                    patch.object(
                        glm5_next, "get_num_fused_shared_experts", return_value=0
                    ),
                    patch.object(
                        glm5_next,
                        "get_parallel",
                        return_value=SimpleNamespace(
                            pp_group=SimpleNamespace(is_last_rank=True, world_size=1)
                        ),
                    ),
                    patch.object(glm5_next, "get_attn_tp_context"),
                    patch.object(
                        glm5_next,
                        "get_mm",
                        return_value=SimpleNamespace(mm_enable_dp_encoder=False),
                    ),
                ):
                    model = Glm5NextForConditionalGeneration(config)
                self.assertIs(model.model, language)
                self.assertIs(model.lm_head, language.embed_tokens)
                self.assertFalse(model.language_only)
                self.assertIs(model.visual, None if text_only else vision)
                self.assertEqual(model.is_mrope_enabled, not text_only)

                text_weight = torch.full((8, 4), 0.25)
                vision_weight = torch.full((4, 4), 0.75)

                def pad_visual(_config, _name, tensor):
                    if text_only:
                        raise AssertionError("text-only mode processed a visual weight")
                    return tensor

                with (
                    torch.no_grad(),
                    patch.object(
                        glm5_next.FusedMoE,
                        "make_expert_params_mapping",
                        return_value=[],
                    ),
                    patch.object(
                        glm5_next.vision_utils,
                        "pad_vit_attn_dummy_heads",
                        side_effect=pad_visual,
                    ),
                    patch.object(
                        glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"
                    ),
                ):
                    model.load_weights(
                        [
                            ("model.visual.proj.weight", vision_weight),
                            ("model.language_model.embed_tokens.weight", text_weight),
                        ]
                    )
                torch.testing.assert_close(language.embed_tokens.weight, text_weight)
                if not text_only:
                    torch.testing.assert_close(vision.proj.weight, vision_weight)


class TestGlm5NextNextNScaleLoading(CustomTestCase):
    def _load(self, weights, params):
        model = SimpleNamespace(
            config=SimpleNamespace(
                num_nextn_predict_layers=1, num_hidden_layers=45, n_routed_experts=2
            ),
            num_fused_shared_experts=0,
            fuse_qkv_a_proj=False,
            quant_config=None,
            named_parameters=lambda: params.items(),
            model=SimpleNamespace(decoder=SimpleNamespace(self_attn=None)),
        )
        weights = [(f"model.language_model.layers.45.{k}", v) for k, v in weights]
        Glm5NextForConditionalGenerationNextN.load_weights(model, weights)

    def _param(self):
        param = torch.nn.Parameter(torch.full((1, 2), -1.0), requires_grad=False)
        param.weight_loader = Mock(
            side_effect=lambda p, w, *args, **kwargs: p.data.copy_(w)
        )
        return param

    def test_existing_scale_parameter_takes_priority(self):
        for source, target in (
            ("self_attn.q_b_proj", "self_attn.q_b_proj."),
            ("mlp.experts.0.gate_proj", "mlp.experts.w13_"),
        ):
            with self.subTest(source=source):
                name = f"model.decoder.{target}weight_scale"
                param, unused = self._param(), self._param()
                scale = torch.tensor([[0.25, 0.5]])
                self._load(
                    [(f"{source}.weight_scale", scale)],
                    {name: param, f"{name}_inv": unused},
                )
                torch.testing.assert_close(param, scale)
                unused.weight_loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe import MoeA2ABackend
from sglang.srt.layers.moe.utils import resolve_shared_experts_config
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDeepseekV4SharedExpertFusionPolicy(CustomTestCase):
    """V4 shared-expert fusion requires explicit startup intent."""

    def setUp(self):
        super().setUp()
        cm = get_parallel().override(moe_ep_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)

    def _publish(self, enforce):
        override = get_context().override_server_args(
            enforce_shared_experts_fusion=enforce
        )
        override.install()
        self.addCleanup(override.restore)

    def _valid_config(self):
        return SimpleNamespace(
            n_shared_experts=1,
            n_routed_experts=384,
            num_experts_per_tok=6,
            hidden_size=7168,
            moe_intermediate_size=3072,
            hidden_act="silu",
            dtype=torch.bfloat16,
        )

    def _valid_quant_config(self):
        return SimpleNamespace(
            is_fp4_experts=True,
            is_checkpoint_fp8_serialized=True,
            weight_block_size=[128, 128],
            ignored_layers=[],
            can_fuse_shared_expert=lambda: False,
        )

    def _fhmoe_environment(self):
        stack = ExitStack()
        stack.enter_context(patch.object(deepseek_v4.deepseek_v2, "_is_hip", True))
        stack.enter_context(patch.object(deepseek_v4, "_use_aiter", True))
        stack.enter_context(
            patch.object(deepseek_v4, "is_gfx95_supported", return_value=True)
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "aiter_fused_moe_supports_heterogeneous_shared_expert",
                return_value=True,
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_moe_runner_backend",
                return_value=SimpleNamespace(
                    is_auto=lambda: True, is_aiter=lambda: False
                ),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: True),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=8, moe_tp_size=8, moe_ep_size=1),
            )
        )
        stack.enter_context(
            patch.object(
                deepseek_v4.envs.SGLANG_USE_AITER_MOE_GU_ITLV,
                "get",
                return_value=True,
            )
        )
        return stack

    def _make_dspark_config(self):
        return DeepSeekV4Config(
            architectures=["DeepseekV4ForCausalLMDSpark"],
            quantization_config={},
            rope_scaling={},
            compress_ratios=[],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[],
            engram_num_embeddings=[],
            n_shared_experts=1,
            dspark_markov_rank=1,
            num_nextn_predict_layers=1,
        )

    def test_v41_vision_admits_megamoe_with_dp_attention(self):
        """A vision-capable checkpoint must initialize for text or image serving
        with DP attention and prefill CP, using no A2A or CUDA MegaMoE. PP and
        unsupported A2A paths must fail before constructing the tower.
        """
        self._publish(enforce=False)
        config = DeepSeekV4Config(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v41",
            vision_n_layers=1,
            hidden_size=4,
            tie_word_embeddings=True,
            quantization_config={},
            rope_scaling={},
            compress_ratios=[],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[],
            engram_num_embeddings=[],
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Identity()
        backbone.start_layer = 0
        backbone.end_layer = 0
        cases = (
            (MoeA2ABackend.MEGAMOE, "cuda", 1, 1, True),
            (MoeA2ABackend.NONE, "cuda", 1, 1, True),
            (MoeA2ABackend.MEGAMOE, "other", 1, 1, False),
            (MoeA2ABackend.DEEPEP, "cuda", 1, 1, False),
            (MoeA2ABackend.DEEPEP, "cuda", 2, 1, False),
            (MoeA2ABackend.MEGAMOE, "cuda", 1, 2, False),
        )
        for backend, platform, cp, pp, admitted in cases:
            with self.subTest(backend=backend, platform=platform, cp=cp, pp=pp):
                with (
                    get_parallel().override(
                        tp_size=4,
                        attn_dp_size=2,
                        attn_tp_size=2 // cp,
                        attn_cp_size=cp,
                        moe_ep_size=4,
                        pp_size=pp,
                        pp_group=SimpleNamespace(world_size=pp, is_last_rank=True),
                    ),
                    get_flags().moe.override(a2a_backend=backend),
                    get_model().override(
                        shared_experts=SharedExpertsConfig(fusion_disabled=True)
                    ),
                    patch.object(deepseek_v4, "_is_cuda", platform == "cuda"),
                    patch.object(deepseek_v4, "_is_hip", False),
                    patch.object(deepseek_v4, "_is_gfx1250_supported", False),
                    patch.object(deepseek_v4, "ViT", return_value=nn.Identity()),
                    patch.object(deepseek_v4, "Aligner", return_value=nn.Identity()),
                    patch.object(deepseek_v4, "DeepseekV4Model", return_value=backbone),
                    patch.object(
                        deepseek_v4, "LogitsProcessor", return_value=nn.Identity()
                    ),
                    patch.object(deepseek_v4, "get_attn_tp_context"),
                ):
                    if admitted:
                        model = DeepseekV4ForCausalLM(config)
                        self.assertIsInstance(model.vision, nn.Module)
                        self.assertEqual(model.image_start.shape, (4,))
                    else:
                        with self.assertRaisesRegex(ValueError, "V4.1 vision"):
                            DeepseekV4ForCausalLM(config)

    def test_falls_back_when_aiter_fhmoe_abi_is_missing(self):
        self._publish(enforce=True)
        with (
            self._fhmoe_environment(),
            patch.object(
                deepseek_v4,
                "aiter_fused_moe_supports_heterogeneous_shared_expert",
                return_value=False,
            ),
        ):
            reason = DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                self._valid_config(), self._valid_quant_config()
            )
        self.assertIn("does not expose", reason)

    def test_enforcing_with_more_than_one_shared_expert_is_rejected(self):
        self._publish(enforce=True)
        with self.assertRaisesRegex(ValueError, "exactly one shared"):
            DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                SimpleNamespace(n_shared_experts=2), None
            )

    def test_mixed_precision_quant_vetoes_even_when_enforced(self):
        """Ordinary fusion keeps the generic precision-mismatch veto."""
        self._publish(enforce=True)
        mixed = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: False
        )
        self.assertIn(
            "higher precision",
            DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                SimpleNamespace(n_shared_experts=1), mixed
            ),
        )
        matched = SimpleNamespace(
            get_name=lambda: "quark", can_fuse_shared_expert=lambda: True
        )
        self.assertIsNone(
            DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                SimpleNamespace(n_shared_experts=1), matched
            )
        )

    def test_enables_shared_fusion_when_enforced(self):
        self._publish(enforce=True)
        with self._fhmoe_environment():
            self.assertIsNone(
                DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                    self._valid_config(), self._valid_quant_config()
                )
            )

    def test_fhmoe_falls_back_for_deterministic_inference(self):
        self._publish(enforce=True)
        with (
            self._fhmoe_environment(),
            deepseek_v4.get_exec().deterministic.override(
                enable_deterministic_inference=True
            ),
        ):
            reason = DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
                self._valid_config(), self._valid_quant_config()
            )
        self.assertIn("deterministic", reason)

    def test_dspark_entry_class_uses_the_v4_gate(self):
        """A DSV4 DSpark draft must inherit the target's default fusion policy."""
        self._publish(enforce=False)

        layout = resolve_shared_experts_config(
            DeepseekV4ForCausalLMDSpark, self._valid_config(), None
        )
        self.assertTrue(layout.fusion_disabled)

    def test_dspark_records_explicitly_forced_fusion(self):
        """A forced DSpark build must retain its fused shared-expert count."""
        self._publish(enforce=True)
        with self._fhmoe_environment():
            layout = resolve_shared_experts_config(
                DeepseekV4ForCausalLMDSpark,
                hf_config=self._valid_config(),
                quant_config=self._valid_quant_config(),
            )

        class Stage(nn.Module):
            def __init__(self, **_kwargs):
                super().__init__()

        class MarkovHead(nn.Module):
            def __init__(self, **_kwargs):
                super().__init__()

        with (
            get_model().override(shared_experts=layout),
            patch(
                "sglang.srt.models.deepseek_v4_dspark.DSparkV4Stage",
                Stage,
            ),
            patch(
                "sglang.srt.models.deepseek_v4_dspark.DSparkV4MarkovHead",
                MarkovHead,
            ),
            patch(
                "sglang.srt.models.deepseek_v4_dspark.build_dspark_v4_confidence_head",
                return_value=None,
            ),
        ):
            model = DeepseekV4ForCausalLMDSpark(self._make_dspark_config())

        self.assertEqual(model.num_fused_shared_experts, 1)

    def test_dspark_loads_forced_shared_expert_into_fused_slot(self):
        """Forced DSpark shared tensors must load instead of being skipped."""
        config = self._make_dspark_config()
        loaded = []

        class Param:
            def weight_loader(
                self,
                _param,
                loaded_weight,
                candidate,
                *,
                shard_id,
                expert_id,
            ):
                loaded.append((loaded_weight, candidate, shard_id, expert_id))

        class DraftModel:
            num_fused_shared_experts = 1
            confidence_head = None

            def __init__(self):
                self.config = config

            def named_parameters(self):
                return [("stages.0.mlp.experts.w13_weight", Param())]

            def _remap_dspark_weight_name(self, name):
                return DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name(self, name)

            def _assert_confidence_head_loaded(self, **_kwargs):
                return None

            def post_load_weights(self):
                return None

        weight = torch.ones(1)
        DeepseekV4ForCausalLMDSpark.load_weights(
            DraftModel(),
            [("mtp.0.ffn.shared_experts.w1.weight", weight)],
        )

        self.assertEqual(len(loaded), 1)
        self.assertIs(loaded[0][0], weight)
        self.assertEqual(loaded[0][1], "stages.0.mlp.experts.w13_weight")
        self.assertEqual(loaded[0][2:], ("w1", config.n_routed_experts))


if __name__ == "__main__":
    unittest.main()

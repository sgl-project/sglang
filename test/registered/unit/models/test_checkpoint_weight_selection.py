"""Model-owned MTP checkpoint selection, without allocating model weights."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _without_weights(model_class, **config):
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(**config)
    return model


class TestQwenCheckpointSelection(CustomTestCase):
    def test_qwen3_moe_main_and_draft_filter_their_own_weights(self):
        from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM
        from sglang.srt.models.qwen3_moe_mtp import Qwen3MoeForCausalLMMTP

        main = _without_weights(Qwen3MoeForCausalLM)
        draft = _without_weights(Qwen3MoeForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.layers.0.mlp.gate_proj.weight", False, True),
            ("mtp.layers.0.mlp.gate_proj.weight", True, False),
            ("mtp.fc.weight", True, False),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)

    def test_qwen4_main_skips_draft_weights_without_skipping_vision_shards(self):
        from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        main = _without_weights(Qwen4ExpForConditionalGeneration)
        main.language_model_only = True
        draft = _without_weights(Qwen4ExpForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.language_model.layers.0.self_attn.q_proj.weight", False, True),
            ("mtp.layers.0.self_attn.q_proj.weight", True, False),
            ("model.language_model.embed_tokens.weight", False, False),
            ("model.visual.blocks.0.attn.qkv.weight", False, True),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)

    def test_qwen35_main_and_draft_use_distinct_rules(self):
        from sglang.srt.models.qwen3_5 import (
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeForConditionalGeneration,
        )
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
        from sglang.srt.models.qwen3_5_text import (
            Qwen3_5ForCausalLM as Qwen3_5TextForCausalLM,
        )

        cases = [
            ("model.layers.0.self_attn.q_proj.weight", False, True),
            ("mtp.layers.0.self_attn.q_proj.weight", True, False),
            ("mtp.layers.0.mlp.experts.0.up_proj.weight_scale", True, False),
            ("mtp.fc.weight", True, False),
            ("model.embed_tokens.weight", False, False),
            ("model.language_model.embed_tokens.weight", False, False),
            ("lm_head.weight", False, True),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ]
        for cls in (
            Qwen3_5ForCausalLM,
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForCausalLM,
            Qwen3_5MoeForConditionalGeneration,
            Qwen3_5TextForCausalLM,
        ):
            main = _without_weights(cls)
            draft = _without_weights(Qwen3_5ForCausalLMMTP)
            for name, main_unused, draft_unused in cases:
                with self.subTest(model=cls.__name__, name=name):
                    self.assertEqual(
                        main.is_unused_checkpoint_weight(name), main_unused
                    )
                    self.assertEqual(
                        draft.is_unused_checkpoint_weight(name), draft_unused
                    )

    def test_qwen_next_does_not_inherit_qwen35_embedding_exception(self):
        from sglang.srt.models.qwen3_next import Qwen3NextForCausalLM
        from sglang.srt.models.qwen3_next_mtp import Qwen3NextForCausalLMMTP

        main = _without_weights(Qwen3NextForCausalLM)
        draft = _without_weights(Qwen3NextForCausalLMMTP)
        for name, main_unused, draft_unused in (
            ("model.embed_tokens.weight", False, True),
            ("model.layers.0.mlp.up_proj.weight", False, True),
            ("mtp.pre_fc_norm_embedding.weight", True, False),
            ("mtp.layers.0.mlp.up_proj.weight_scale", True, False),
            ("mtp.layers.0.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(draft.is_unused_checkpoint_weight(name), draft_unused)


class TestCooperativeLoadOptIn(CustomTestCase):
    """--weight-loader-cooperative hands load_weights views of shared GPU shard
    copies, so only a load_weights that streams them may get it."""

    def test_streaming_mark_follows_load_weights_overrides(self):
        from sglang.srt.model_loader.weight_utils import (
            model_streams_checkpoint_weights,
        )
        from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
        from sglang.srt.models.deepseek_v2 import DeepseekV3ForCausalLM
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN
        from sglang.srt.models.glm4_moe import (
            GlmMoeDsaForCausalLM,
            GlmMoeDsaForCausalLMNextN,
        )
        from sglang.srt.models.glm5_next_nextn import (
            Glm5NextForConditionalGenerationNextN,
        )

        class Collecting(DeepseekV3ForCausalLM):
            def load_weights(self, weights, is_nextn=False):
                super().load_weights(list(weights), is_nextn)

        for cls, streams in (
            (DeepseekV3ForCausalLM, True),
            (GlmMoeDsaForCausalLM, True),
            (DeepseekV3ForCausalLMNextN, True),
            (GlmMoeDsaForCausalLMNextN, True),
            (DeepseekV4ForCausalLM, True),
            (DeepseekV4ForCausalLMNextN, True),
            (Glm5NextForConditionalGenerationNextN, False),
            (Collecting, False),
        ):
            model = _without_weights(cls)
            model.quant_config = None
            with self.subTest(model=cls.__name__):
                self.assertEqual(model_streams_checkpoint_weights(model), streams)

    def test_nvfp4_requantization_keeps_the_default_loader(self):
        from sglang.srt.environ import envs
        from sglang.srt.model_loader.weight_utils import (
            model_streams_checkpoint_weights,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV3ForCausalLM

        model = _without_weights(DeepseekV3ForCausalLM)
        model.quant_config = None
        with envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN.override(True):
            self.assertFalse(model_streams_checkpoint_weights(model))


class TestDeepseekCheckpointSelection(CustomTestCase):
    """NextN drafts keep only shards with their MTP layer, by the names their
    load_weights accepts (61 = DeepSeek-V3/R1/V3.2 num_hidden_layers)."""

    def test_v3_style_drafts_keep_only_the_mtp_layer(self):
        from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
        from sglang.srt.models.glm4_moe import GlmMoeDsaForCausalLMNextN
        from sglang.srt.models.glm5_next_nextn import (
            Glm5NextForConditionalGenerationNextN,
        )

        cases = [
            ("model.layers.61.mlp.experts.7.down_proj.weight", False, False),
            ("model.layers.61.eh_proj.weight", False, False),
            ("model.layers.61.shared_head.norm.weight", False, False),
            ("model.layers.6.self_attn.q_a_proj.weight", True, True),
            ("model.layers.60.mlp.experts.7.down_proj.weight", True, True),
            ("model.embed_tokens.weight", True, True),
            ("lm_head.weight", True, True),
            ("model.language_model.layers.61.eh_proj.weight", True, False),
        ]
        for cls, multimodal in (
            (DeepseekV3ForCausalLMNextN, False),
            (GlmMoeDsaForCausalLMNextN, False),
            (Glm5NextForConditionalGenerationNextN, True),
        ):
            draft = _without_weights(cls, num_hidden_layers=61)
            for name, text_unused, multimodal_unused in cases:
                with self.subTest(model=cls.__name__, name=name):
                    self.assertEqual(
                        draft.is_unused_checkpoint_weight(name),
                        multimodal_unused if multimodal else text_unused,
                    )

    def test_v4_draft_maps_native_mtp_names_before_selecting(self):
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

        draft = _without_weights(DeepseekV4ForCausalLMNextN, num_hidden_layers=61)
        for name, unused in (
            ("mtp.0.attn.wq_a.weight", False),
            ("mtp.0.ffn.experts.7.w1.weight", False),
            ("mtp.0.e_proj.weight", False),
            ("mtp.0.hc_head_fn", False),
            ("model.layers.61.self_attn.wq_a.weight", False),
            ("layers.60.ffn.experts.7.w1.weight", True),
            ("layers.6.attn.wq_a.weight", True),
            ("embed.weight", True),
            ("head.weight", True),
            ("hc_head_fn", True),
        ):
            with self.subTest(name=name):
                self.assertEqual(draft.is_unused_checkpoint_weight(name), unused)


if __name__ == "__main__":
    unittest.main()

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


class TestDeepSeekCheckpointSelection(CustomTestCase):
    def test_deepseek_v4_main_nextn_and_dspark_rules(self):
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

        main = _without_weights(
            DeepseekV4ForCausalLM, num_hidden_layers=43, num_nextn_predict_layers=1
        )
        nextn = _without_weights(
            DeepseekV4ForCausalLMNextN,
            num_hidden_layers=43,
            num_nextn_predict_layers=1,
        )
        dspark_main = _without_weights(DeepseekV4ForCausalLM, num_hidden_layers=43)
        cases = (
            ("layers.0.attn.wq_a.weight", False, True, True),
            ("model.layers.42.mlp.experts.0.gate_proj.weight", False, True, True),
            ("embed.weight", False, True, True),
            ("head.weight", False, True, True),
            ("vision.blocks.0.attn.wqkv.weight", False, True, True),
            ("mtp.0.ffn.experts.0.w1.weight", True, False, False),
            ("mtp.0.e_proj.weight", True, False, False),
            ("mtp.0.markov_head.embed.weight", True, False, False),
            ("mtp.0.emb.tok_emb.weight", True, True, False),
            ("mtp.0.head.weight", True, True, False),
            ("model.layers.43.eh_proj.weight", True, False, True),
            ("model.layers.43.embed_tokens.weight", True, True, True),
            ("model.layers.43.shared_head.head.weight", True, True, True),
            ("mtp.0.attn.rotary_emb.inv_freq", True, True, True),
        )
        for name, main_unused, nextn_unused, dspark_unused in cases:
            with self.subTest(name=name):
                self.assertEqual(main.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(nextn.is_unused_checkpoint_weight(name), nextn_unused)
                self.assertEqual(
                    DeepseekV4ForCausalLMDSpark.is_unused_checkpoint_weight(name),
                    dspark_unused,
                )
        # Main model skips bundled DSpark mtp.* weights even without num_nextn_predict_layers.
        self.assertTrue(
            dspark_main.is_unused_checkpoint_weight("mtp.0.markov_head.embed.weight")
        )
        self.assertFalse(
            dspark_main.is_unused_checkpoint_weight("layers.42.attn.wq_a.weight")
        )

    def test_deepseek_v3_and_glm5_nextn_rules(self):
        from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
        from sglang.srt.models.deepseek_v2 import (
            DeepseekV3ForCausalLM,
            DeepseekV32ForCausalLM,
        )
        from sglang.srt.models.glm5_next_nextn import (
            Glm5NextForConditionalGenerationNextN,
        )

        v3 = _without_weights(
            DeepseekV3ForCausalLM, num_hidden_layers=61, num_nextn_predict_layers=1
        )
        v32 = _without_weights(
            DeepseekV32ForCausalLM, num_hidden_layers=61, num_nextn_predict_layers=1
        )
        v3_nextn = _without_weights(
            DeepseekV3ForCausalLMNextN,
            num_hidden_layers=61,
            num_nextn_predict_layers=1,
        )
        glm5_nextn = _without_weights(
            Glm5NextForConditionalGenerationNextN,
            num_hidden_layers=78,
            num_nextn_predict_layers=1,
        )

        for name, main_unused, nextn_unused in (
            ("model.layers.0.self_attn.q_a_proj.weight", False, True),
            ("model.embed_tokens.weight", False, True),
            ("lm_head.weight", False, True),
            ("model.layers.61.eh_proj.weight", True, False),
            ("model.layers.61.mlp.experts.0.gate_proj.weight", True, False),
            ("model.layers.61.embed_tokens.weight", True, True),
            ("model.layers.61.shared_head.head.weight", True, True),
            ("model.layers.61.self_attn.rotary_emb.inv_freq", True, True),
        ):
            with self.subTest(name=name):
                self.assertEqual(v3.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(v32.is_unused_checkpoint_weight(name), main_unused)
                self.assertEqual(
                    v3_nextn.is_unused_checkpoint_weight(name), nextn_unused
                )

        # GLM-5 NextN inherits from DeepseekV3ForCausalLMNextN and must keep
        # both model.layers.<N> and model.language_model.layers.<N>.
        self.assertFalse(
            glm5_nextn.is_unused_checkpoint_weight(
                "model.language_model.layers.78.eh_proj.weight"
            )
        )
        self.assertFalse(
            glm5_nextn.is_unused_checkpoint_weight("model.layers.78.eh_proj.weight")
        )
        self.assertTrue(
            glm5_nextn.is_unused_checkpoint_weight(
                "model.language_model.layers.0.self_attn.q_a_proj.weight"
            )
        )

    def test_deepseek_v4_prefilter_prevents_unpaired_unused_wo_a_in_mixed_shard(self):
        """A mixed shard containing half of an unused target wo_a pair alongside
        kept draft weights must still load through NextN and DSpark load_weights."""
        from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
        from sglang.srt.models.deepseek_v4_nextn import DeepseekV4ForCausalLMNextN

        fp8_ones = torch.ones((2, 64), dtype=torch.float8_e4m3fn)
        expected = torch.full((2, 64), 2.0, dtype=torch.bfloat16)

        nextn = _without_weights(
            DeepseekV4ForCausalLMNextN,
            num_hidden_layers=43,
            num_nextn_predict_layers=1,
            n_routed_experts=0,
            quantization_config={"quant_method": "auto-round", "data_type": "mx_fp"},
        )
        nextn_param = torch.nn.Parameter(
            torch.zeros((2, 64), dtype=torch.bfloat16), requires_grad=False
        )
        nextn.model = SimpleNamespace()
        nextn.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        nextn.quant_config = None
        nextn.wo_a_fp8 = False
        nextn.use_npu_arch35_mxfp8_wo_a = False
        nextn.num_fused_shared_experts = 0
        nextn.post_load_weights = lambda **_: None
        nextn.named_parameters = lambda: [
            ("model.decoder.self_attn.wo_a.weight", nextn_param)
        ]
        # Unpaired target MXFP weight_scale alongside a paired draft wo_a.
        nextn.load_weights(
            [
                (
                    "layers.42.attn.wo_a.weight_scale",
                    torch.full((2, 2), 127, dtype=torch.uint8),
                ),
                ("mtp.0.attn.wo_a.weight", fp8_ones),
                (
                    "mtp.0.attn.wo_a.weight_scale",
                    torch.full((2, 2), 128, dtype=torch.uint8),
                ),
            ]
        )
        torch.testing.assert_close(nextn_param, expected)

        dspark = _without_weights(
            DeepseekV4ForCausalLMDSpark,
            n_routed_experts=0,
        )
        dspark_param = torch.nn.Parameter(
            torch.zeros((2, 64), dtype=torch.bfloat16), requires_grad=False
        )
        dspark.num_fused_shared_experts = 0
        dspark.confidence_head = None
        dspark.stages = []
        dspark.named_parameters = lambda: [
            ("stages.0.self_attn.wo_a.weight", dspark_param)
        ]
        # Unpaired target FP8 wo_a weight alongside a non-MXFP .scale draft pair.
        dspark.load_weights(
            [
                ("layers.42.attn.wo_a.weight", fp8_ones),
                ("mtp.0.attn.wo_a.weight", fp8_ones),
                ("mtp.0.attn.wo_a.scale", torch.full((1, 1), 2.0, dtype=torch.float32)),
            ]
        )
        torch.testing.assert_close(dspark_param, expected)


if __name__ == "__main__":
    unittest.main()

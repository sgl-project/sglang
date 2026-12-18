import copy
import json
import tempfile
import unittest
from pathlib import Path

from sglang.srt.hf_transformers import AutoConfig, get_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_QWEN4_MOE_CONFIG = {
    "architectures": ["Qwen4MoeForConditionalGeneration"],
    "image_token_id": 248056,
    "language_model_only": False,
    "model_type": "qwen4_moe",
    "text_config": {
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "make_ngram_vocab_size_divisible_by": 512,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp_num_hidden_layers": 1,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 4,
        "num_key_value_heads": 2,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
        },
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "vocab_size": 248320,
    },
    "tie_word_embeddings": False,
    "video_token_id": 248057,
    "vision_config": {
        "depth": 27,
        "hidden_size": 1152,
        "model_type": "qwen4_moe_vision",
        "num_heads": 16,
        "out_hidden_size": 2048,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}


class TestQwen4Config(CustomTestCase):
    def _write(self, config: dict) -> str:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        (Path(directory.name) / "config.json").write_text(json.dumps(config))
        return directory.name

    def test_moe_checkpoint_maps_onto_qwen4_exp(self):
        config = get_config(self._write(_QWEN4_MOE_CONFIG), trust_remote_code=False)
        text_config = config.text_config

        self.assertEqual(config.model_type, "qwen4_exp")
        self.assertEqual(config.architectures, ["Qwen4ExpForConditionalGeneration"])
        self.assertEqual(text_config.model_type, "qwen4_exp_text")
        self.assertEqual(text_config.num_experts, 256)
        self.assertEqual(text_config.hc_lowrank, 256)
        self.assertEqual(text_config.ple_layer_ids, [2])
        self.assertTrue(text_config.kv_fp4_quant)
        self.assertEqual(text_config.rope_theta, 10000000)

    def test_dense_checkpoint_has_no_experts(self):
        dense = copy.deepcopy(_QWEN4_MOE_CONFIG)
        dense["model_type"] = "qwen4"
        dense["architectures"] = ["Qwen4ForConditionalGeneration"]
        for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size"):
            dense["text_config"].pop(key)
        dense["text_config"]["ple_layer_ids"] = []
        dense["text_config"]["intermediate_size"] = 9216

        config = get_config(self._write(dense), trust_remote_code=False)
        text_config = config.text_config

        self.assertEqual(config.architectures, ["Qwen4ExpForConditionalGeneration"])
        self.assertIsNone(text_config.num_experts)
        self.assertEqual(text_config.intermediate_size, 9216)
        self.assertEqual(text_config.short_conv_layer_ids, [])
        self.assertTrue(text_config.kv_fp4_quant)

    def test_override_disables_kv_fp4_quant(self):
        config = get_config(
            self._write(_QWEN4_MOE_CONFIG),
            trust_remote_code=False,
            model_override_args={"text_config": {"kv_fp4_quant": False}},
        )
        self.assertFalse(config.text_config.kv_fp4_quant)

    def test_qwen4_exp_checkpoint_keeps_bf16_kv(self):
        exp = copy.deepcopy(_QWEN4_MOE_CONFIG)
        exp["model_type"] = "qwen4_exp"
        exp["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        exp["text_config"]["model_type"] = "qwen4_exp_text"

        config = get_config(self._write(exp), trust_remote_code=False)

        self.assertFalse(config.text_config.kv_fp4_quant)

    def test_auto_config_matches_get_config(self):
        config = AutoConfig.from_pretrained(self._write(_QWEN4_MOE_CONFIG))
        self.assertEqual(config.model_type, "qwen4_exp")
        self.assertEqual(config.architectures, ["Qwen4ExpForConditionalGeneration"])
        self.assertTrue(config.text_config.kv_fp4_quant)


if __name__ == "__main__":
    unittest.main()

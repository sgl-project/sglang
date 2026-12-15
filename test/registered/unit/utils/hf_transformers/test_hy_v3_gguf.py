"""CPU-only regressions for reading HYV3 (Hy-MT3) configs from GGUF metadata."""

import unittest

import tempfile
from pathlib import Path

import gguf
import numpy as np

from sglang.srt.hf_transformers.config import get_config
from sglang.srt.hf_transformers.gguf_native import (
    build_gguf_config,
    build_gguf_tokenizer,
    has_native_gguf_support,
    read_gguf_architecture,
)
from sglang.srt.hf_transformers.hy_v3_gguf import hy_v3_config_kwargs_from_gguf
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def write_hy_v3(path, padding_token_id=0):
    writer = gguf.GGUFWriter(path, "hy_v3")
    for key, value in {
        "block_count": 2,
        "embedding_length": 32,
        "feed_forward_length": 64,
        "expert_count": 4,
        "expert_feed_forward_length": 16,
        "expert_shared_feed_forward_length": 16,
        "expert_used_count": 2,
        "attention.head_count": 4,
        "attention.head_count_kv": 2,
        "attention.key_length": 8,
        "attention.value_length": 8,
        "context_length": 128,
    }.items():
        writer.add_uint32(f"hy_v3.{key}", value)
    writer.add_float32("hy_v3.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_float32("hy_v3.rope.freq_base", 10000.0)
    writer.add_float32("hy_v3.expert_weights_scale", 2.5)
    writer.add_bool("hy_v3.expert_weights_norm", True)
    writer.add_uint32("hy_v3.expert_gating_func", 2)

    writer.add_string("tokenizer.ggml.model", "gpt2")
    writer.add_string("tokenizer.ggml.pre", "hunyuan-dense")
    writer.add_array(
        "tokenizer.ggml.tokens", ["<pad>", "<eos>", "<bos>", "a", "b", "ab", "c", "d"]
    )
    writer.add_array("tokenizer.ggml.token_type", [3, 3, 3, 1, 1, 1, 1, 1])
    writer.add_array("tokenizer.ggml.merges", ["a b"])
    writer.add_uint32("tokenizer.ggml.bos_token_id", 2)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 1)
    if padding_token_id is not None:
        writer.add_uint32("tokenizer.ggml.padding_token_id", padding_token_id)
    writer.add_string("tokenizer.chat_template", "{{ messages }}")

    tensors = {
        "token_embd.weight": np.ones((32, 8), dtype=np.float32),
        "output_norm.weight": np.ones(32, dtype=np.float32),
        "output.weight": np.ones((32, 8), dtype=np.float32),
        "blk.1.ffn_gate_inp.weight": np.ones((4, 32), dtype=np.float32),
        "blk.1.exp_probs_b": np.ones(4, dtype=np.float32),
        "blk.1.ffn_gate_shexp.weight": np.ones((16, 32), dtype=np.float32),
        "blk.1.ffn_up_shexp.weight": np.ones((16, 32), dtype=np.float32),
        "blk.1.ffn_down_shexp.weight": np.ones((32, 16), dtype=np.float32),
    }
    for layer in range(2):
        for name, shape in {
            "attn_norm": (32,),
            "ffn_norm": (32,),
            "attn_q": (32, 32),
            "attn_k": (16, 32),
            "attn_v": (16, 32),
            "attn_output": (32, 32),
            "attn_q_norm": (8,),
            "attn_k_norm": (8,),
        }.items():
            tensors[f"blk.{layer}.{name}.weight"] = np.ones(shape, dtype=np.float32)
    for name, shape in {
        "ffn_gate": (64, 32),
        "ffn_up": (64, 32),
        "ffn_down": (32, 64),
    }.items():
        tensors[f"blk.0.{name}.weight"] = np.ones(shape, dtype=np.float32)
    for name, shape in {
        "ffn_gate": (16, 32, 4),
        "ffn_up": (16, 32, 4),
        "ffn_down": (32, 16, 4),
    }.items():
        tensors[f"blk.1.{name}_exps.weight"] = np.ones(shape, dtype=np.float32)

    for name, values in tensors.items():
        writer.add_tensor(name, values)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


class TestHyV3GGUFConfig(CustomTestCase):
    def test_config_is_reconstructed_from_metadata_and_tensors(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hy-v3.gguf"
            write_hy_v3(path)
            self.assertEqual(read_gguf_architecture(str(path)), "hy_v3")
            self.assertTrue(has_native_gguf_support(str(path)))
            config = build_gguf_config(str(path))
            self.assertEqual(config.model_type, "hy_v3")
            self.assertEqual(config.architectures, ["HYV3ForCausalLM"])
            self.assertEqual(config.hidden_size, 32)
            self.assertEqual(config.intermediate_size, 64)
            self.assertEqual(config.num_hidden_layers, 2)
            self.assertEqual(config.num_attention_heads, 4)
            self.assertEqual(config.num_key_value_heads, 2)
            self.assertEqual(config.head_dim, 8)
            self.assertEqual(config.num_experts, 4)
            self.assertEqual(config.moe_intermediate_size, 16)
            self.assertEqual(config.num_experts_per_tok, 2)
            self.assertEqual(config.num_shared_experts, 1)
            self.assertEqual(config.first_k_dense_replace, 1)
            self.assertEqual(config.mlp_layer_types, ["dense", "sparse"])
            self.assertTrue(config.route_norm)
            self.assertTrue(config.qk_norm)
            self.assertFalse(config.enable_lm_head_fp32)
            self.assertFalse(config.tie_word_embeddings)

    def test_get_config_and_tokenizer_work_without_sidecar_files(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hy-v3.gguf"
            write_hy_v3(path)
            config = get_config(str(path), trust_remote_code=False)
            self.assertEqual(config.model_type, "hy_v3")
            tokenizer = build_gguf_tokenizer(str(path))
            self.assertEqual(tokenizer.chat_template, "{{ messages }}")
            self.assertEqual(tokenizer.encode("ab"), [5])
            self.assertEqual(tokenizer.bos_token, "<bos>")
            self.assertEqual(tokenizer.eos_token, "<eos>")
            self.assertEqual(tokenizer.pad_token, "<pad>")

    def test_config_kwargs_match_public_builder(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hy-v3.gguf"
            write_hy_v3(path)
            kwargs = hy_v3_config_kwargs_from_gguf(str(path))
            self.assertEqual(kwargs["first_k_dense_replace"], 1)
            self.assertEqual(kwargs["num_shared_experts"], 1)

    def test_a_gguf_without_padding_token_leaves_pad_token_id_unset(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "hy-v3.gguf"
            write_hy_v3(path, padding_token_id=None)
            config = get_config(str(path), trust_remote_code=False)
            self.assertEqual(config.model_type, "hy_v3")
            self.assertIsNone(config.pad_token_id)
            self.assertEqual(config.bos_token_id, 2)
            self.assertEqual(config.eos_token_id, 1)
            tokenizer = build_gguf_tokenizer(str(path))
            self.assertIsNone(tokenizer.pad_token)
            self.assertEqual(tokenizer.encode("ab"), [5])


if __name__ == "__main__":
    unittest.main()

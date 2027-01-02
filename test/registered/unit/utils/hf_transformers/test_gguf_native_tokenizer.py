import os
import tempfile
import unittest

import gguf

from sglang.srt.hf_transformers.gguf_native import build_gguf_tokenizer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_NORMAL, _CONTROL = 1, 3


class TestGGUFNativeTokenizer(CustomTestCase):
    def test_control_token_before_normal_tokens_keeps_its_id(self):
        # A CONTROL token in the middle of the vocab, as in Qwen-family GGUFs.
        tokens = ["a", "<|s|>", "b", "<|e|>", "c", "ab"]
        types = [_NORMAL, _CONTROL, _NORMAL, _CONTROL, _NORMAL, _NORMAL]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tok.gguf")
            writer = gguf.GGUFWriter(path, "llama")
            writer.add_string("tokenizer.ggml.model", "gpt2")
            writer.add_string("tokenizer.ggml.pre", "gpt-4o")
            writer.add_array("tokenizer.ggml.tokens", tokens)
            writer.add_array("tokenizer.ggml.token_type", types)
            writer.add_array("tokenizer.ggml.merges", ["a b"])
            writer.add_uint32("tokenizer.ggml.eos_token_id", 3)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.close()
            tokenizer = build_gguf_tokenizer(path)

        self.assertEqual(tokenizer.convert_tokens_to_ids("<|s|>"), 1)
        self.assertEqual(tokenizer.eos_token_id, 3)
        self.assertEqual(
            tokenizer.encode("a<|s|>b<|e|>c", add_special_tokens=False), [0, 1, 2, 3, 4]
        )
        self.assertEqual(tokenizer.encode("ab", add_special_tokens=False), [5])
        self.assertEqual(len(tokenizer), len(tokens))


if __name__ == "__main__":
    unittest.main()

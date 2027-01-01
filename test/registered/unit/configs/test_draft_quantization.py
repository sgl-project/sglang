import json
import unittest
from tempfile import TemporaryDirectory

from transformers import LlamaConfig

from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDraftModelConfig(unittest.TestCase):
    def _args_with_fp8_override(self, draft_quantization=None):
        checkpoint = self.enterContext(TemporaryDirectory())
        LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(checkpoint)
        args = ServerArgs(
            model_path=checkpoint,
            device="cpu",
            speculative_algorithm="EAGLE",
            speculative_draft_model_quantization=draft_quantization,
            json_model_override_args=json.dumps(
                {"quantization_config": {"quant_method": "fp8"}, "vocab_size": 128}
            ),
        )
        handle_missing_default_values(args)
        return args

    def test_explicit_unquant_skips_only_draft_quantization_override(self):
        args = self._args_with_fp8_override("unquant")
        draft = ModelConfig.from_server_args(args, is_draft_model=True)
        self.assertIsNone(draft.quantization)
        self.assertEqual(draft.hf_quant_config, {})
        self.assertEqual(draft.hf_config.vocab_size, 128)
        self.assertEqual(ModelConfig.from_server_args(args).quantization, "fp8")

    def test_draft_inherits_quantization_override_by_default(self):
        args = self._args_with_fp8_override()
        draft = ModelConfig.from_server_args(args, is_draft_model=True)
        self.assertEqual(draft.quantization, "fp8")


if __name__ == "__main__":
    unittest.main()

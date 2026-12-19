import unittest
from types import SimpleNamespace

import msgspec

from sglang.srt.arg_groups.model_hook import handle_language_model_only
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestQwen35LanguageModelOnly(CustomTestCase):
    def test_language_model_only(self):
        for cls in (
            Qwen3_5ForConditionalGeneration,
            Qwen3_5MoeForConditionalGeneration,
        ):
            with self.subTest(architecture=cls.__name__):
                args = ServerArgs(model_path="dummy")
                msgspec.Struct.__setattr__(args, "language_model_only", True)
                args._model_config = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=[cls.__name__])
                )
                handle_language_model_only(args)

                model = cls.__new__(cls)
                model.language_model_only = True
                unused = model.is_unused_checkpoint_weight
                self.assertTrue(unused("model.visual.blocks.0.attn.qkv.weight"))
                self.assertTrue(unused("visual.patch_embed.proj.weight"))
                self.assertTrue(unused("mtp.layers.0.weight"))
                self.assertFalse(unused("model.language_model.embed_tokens.weight"))
                model.language_model_only = False
                self.assertFalse(unused("model.visual.blocks.0.attn.qkv.weight"))


if __name__ == "__main__":
    unittest.main()

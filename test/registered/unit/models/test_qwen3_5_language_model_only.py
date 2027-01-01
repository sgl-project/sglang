import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch.nn as nn

from sglang.srt.arg_groups.model_hook import handle_language_model_only
from sglang.srt.models import qwen3_5, qwen3_vl
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _VisionStub(nn.Module):
    deepstack_visual_indexes = []


class TestQwen35LanguageModelOnly(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(is_last_rank=True, world_size=1)
        )
        self.enterContext(
            patch.object(qwen3_5, "load_joint_head_config", return_value=None)
        )
        self.enterContext(
            patch.object(qwen3_vl, "Qwen3VLMoeVisionModel", return_value=_VisionStub())
        )
        self.enterContext(
            patch.object(qwen3_vl, "ParallelLMHead", return_value=nn.Identity())
        )

    def test_language_model_only(self):
        for cls in (
            qwen3_5.Qwen3_5ForConditionalGeneration,
            qwen3_5.Qwen3_5MoeForConditionalGeneration,
        ):
            for enabled in (True, False):
                with self.subTest(architecture=cls.__name__, enabled=enabled):
                    config = SimpleNamespace(
                        architectures=[cls.__name__],
                        language_model_only=enabled,
                        tie_word_embeddings=False,
                        vision_config=SimpleNamespace(deepstack_visual_indexes=[]),
                        text_config=SimpleNamespace(
                            rope_scaling={"mrope_section": [1, 1, 2]},
                            vocab_size=64,
                            hidden_size=16,
                        ),
                    )
                    args = ServerArgs(model_path="dummy", language_model_only=enabled)
                    args._model_config = SimpleNamespace(hf_config=config)
                    handle_language_model_only(args)

                    model = cls(config, language_model_cls=nn.Identity)
                    self.assertEqual(model.visual is None, enabled)
                    self.assertEqual(model.is_mrope_enabled, not enabled)
                    unused = model.is_unused_checkpoint_weight
                    self.assertEqual(
                        unused("model.visual.blocks.0.attn.qkv.weight"), enabled
                    )
                    self.assertEqual(unused("visual.patch_embed.proj.weight"), enabled)
                    self.assertTrue(unused("mtp.layers.0.weight"))
                    self.assertFalse(unused("model.language_model.embed_tokens.weight"))


if __name__ == "__main__":
    unittest.main()

"""`language_model_only` on GLM5-Next and TokenizerManager media rejection."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.models import glm5_next
from sglang.srt.models.glm5_next import Glm5NextForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ROPE = {"mrope_section": [8, 12, 12], "rope_type": "default"}


def _hf_config(*, language_model_only, language_only=False, with_vision_config=True):
    return SimpleNamespace(
        architectures=["Glm5NextForConditionalGeneration"],
        language_model_only=language_model_only,
        language_only=language_only,
        encoder_only=False,
        vision_config=(
            SimpleNamespace(hidden_size=32, num_heads=4) if with_vision_config else None
        ),
        text_config=SimpleNamespace(
            rope_scaling=dict(_ROPE),
            vocab_size=64,
            hidden_size=16,
            tie_word_embeddings=False,
            q_lora_rank=None,
            mhc=False,
            n_routed_experts=2,
            num_hidden_layers=1,
            num_nextn_predict_layers=0,
        ),
    )


def _forward_batch(input_ids, positions, mrope_positions):
    return SimpleNamespace(
        input_ids=input_ids,
        positions=positions,
        mrope_positions=mrope_positions,
        input_embeds=None,
        forward_mode=SimpleNamespace(
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        ),
        contains_mm_inputs=lambda: False,
    )


class _RecordingTextModel(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = []
        self.start_layer = 0
        self.end_layer = 0
        self.pp_group = get_parallel().pp_group
        self.positions = []

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
    ):
        self.positions.append(positions)
        num_tokens = (
            input_embeds.shape[0] if input_embeds is not None else input_ids.shape[0]
        )
        return torch.zeros(num_tokens, self.embed_tokens.embedding_dim)


class _VisionStub(nn.Module):
    pass


class _TokenizerManagerStub:
    _tokenize_one_request = TokenizerManager._tokenize_one_request

    def __init__(self, *, is_lm_only: bool):
        self.model_config = SimpleNamespace(
            is_lm_only=is_lm_only,
            hf_config=SimpleNamespace(
                architectures=["Glm5NextForConditionalGeneration"]
            ),
        )
        self.mm_processor = None


class TestGlm5NextLanguageModelOnly(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", device="cpu", tp_size=1), role="test")
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
            )
        )
        self.enterContext(patch.object(glm5_next, "Glm5NextModel", _RecordingTextModel))
        for name, value in (
            ("ParallelLMHead", nn.Identity()),
            ("LogitsProcessor", lambda *args: args[1]),
            ("Glm5NextVisionModel", _VisionStub()),
        ):
            self.enterContext(patch.object(glm5_next, name, return_value=value))

    def _build(self, *, language_model_only, language_only=False, with_vision=True):
        return Glm5NextForConditionalGeneration(
            _hf_config(
                language_model_only=language_model_only,
                language_only=language_only,
                with_vision_config=with_vision,
            )
        )

    def test_language_model_only_disables_mrope_and_skips_visual(self):
        model = self._build(language_model_only=True, with_vision=False)
        self.assertIsNone(model.visual)
        self.assertFalse(model.is_mrope_enabled)

        input_ids = torch.arange(4)
        positions = torch.arange(7, 11)
        fb = _forward_batch(input_ids, positions, mrope_positions=None)

        cp_embeds, cp_positions, _ = model.prepare_cp_inputs(fb)
        self.assertEqual(cp_embeds.shape, (4, 16))
        self.assertIs(cp_positions, positions)

        model(input_ids, positions, fb)
        self.assertEqual(len(model.model.positions), 1)
        self.assertIs(model.model.positions[0], positions)

        expected_embed = torch.randn(64, 16)
        model.load_weights(
            [
                ("model.visual.blocks.0.attn.qkv.weight", torch.ones(4, 4)),
                ("visual.patch_embed.proj.weight", torch.ones(4, 4)),
                ("model.language_model.embed_tokens.weight", expected_embed),
            ]
        )
        torch.testing.assert_close(model.model.embed_tokens.weight, expected_embed)

    def test_mrope_stays_enabled_when_not_language_model_only(self):
        model = self._build(language_model_only=False)
        self.assertIsNotNone(model.visual)
        self.assertTrue(model.is_mrope_enabled)
        self.assertEqual(model.mm_config.vision_config.head_dim, 8)
        self.assertEqual(model.mm_config.vision_config.num_dummy_heads, 0)

        input_ids = torch.arange(4)
        positions = torch.arange(4)
        mrope_positions = positions.unsqueeze(0).expand(3, -1).clone()
        fb = _forward_batch(input_ids, positions, mrope_positions=mrope_positions)

        _, cp_positions, _ = model.prepare_cp_inputs(fb)
        self.assertIs(cp_positions, mrope_positions)

        model(input_ids, positions, fb)
        self.assertEqual(len(model.model.positions), 1)
        self.assertIs(model.model.positions[0], mrope_positions)

        epd_lang = self._build(
            language_model_only=False, language_only=True, with_vision=False
        )
        self.assertIsNone(epd_lang.visual)
        self.assertTrue(epd_lang.is_mrope_enabled)

    def test_tokenizer_rejects_mm_input_for_checkpoint_language_model_only(self):
        req = GenerateReqInput(rid="req-lm", input_ids=[1, 2, 3], image_data=["x.png"])
        tm = _TokenizerManagerStub(is_lm_only=True)

        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(language_model_only=False),
        ):
            with self.assertRaisesRegex(ValueError, "language-model-only checkpoint"):
                asyncio.run(tm._tokenize_one_request(req))

        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg",
            return_value=SimpleNamespace(language_model_only=True),
        ):
            with self.assertRaisesRegex(ValueError, "--language-model-only"):
                asyncio.run(tm._tokenize_one_request(req))


if __name__ == "__main__":
    unittest.main()

"""Qwen3-ASR exposes its language model's speculative-decoding hooks (DFlash / EAGLE3)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.qwen3_asr import Qwen3ASRConfig
from sglang.srt.models.qwen3_asr import Qwen3ASRForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# A multiple of 64, so the embedding table carries no padding rows.
_VOCAB_SIZE = 64
_HIDDEN_SIZE = 16


def _build_model() -> Qwen3ASRForConditionalGeneration:
    config = Qwen3ASRConfig(
        thinker_config=dict(
            audio_config=dict(
                num_mel_bins=8,
                encoder_layers=1,
                encoder_attention_heads=2,
                encoder_ffn_dim=32,
                d_model=16,
                output_dim=_HIDDEN_SIZE,
                downsample_hidden_size=8,
            ),
            text_config=dict(
                vocab_size=_VOCAB_SIZE,
                hidden_size=_HIDDEN_SIZE,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                max_position_embeddings=64,
                tie_word_embeddings=False,
            ),
        )
    )
    pp_group = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )
    with get_parallel().override(pp_group=pp_group):
        return Qwen3ASRForConditionalGeneration(config)


class TestQwen3ASRSpeculativeHooks(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(ServerArgs(model_path="dummy", device="cpu"), role="test")

    def test_embed_and_head_are_the_weights_the_checkpoint_fills(self):
        """A draft model shares the embedding and LM head that load_weights fills."""
        model = _build_model()
        embed_weight = torch.arange(_VOCAB_SIZE * _HIDDEN_SIZE).reshape(
            _VOCAB_SIZE, _HIDDEN_SIZE
        )
        head_weight = -embed_weight
        model.load_weights(
            [
                ("thinker.model.embed_tokens.weight", embed_weight),
                ("thinker.lm_head.weight", head_weight),
            ]
        )

        embed, head = model.get_embed_and_head()

        torch.testing.assert_close(embed.float(), embed_weight.float())
        torch.testing.assert_close(head.float(), head_weight.float())
        self.assertIs(model.get_input_embeddings().weight, embed)
        self.assertIs(model.lm_head.weight, head)

    def test_dflash_layer_capture_reaches_the_language_model(self):
        model = _build_model()
        self.assertFalse(model.capture_aux_hidden_states)

        model.set_dflash_layers_to_capture([0, 1])

        self.assertTrue(model.capture_aux_hidden_states)
        self.assertTrue(model.language_model.capture_aux_hidden_states)


if __name__ == "__main__":
    unittest.main()

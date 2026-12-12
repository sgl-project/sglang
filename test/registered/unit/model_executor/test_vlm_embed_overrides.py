"""Token embedding overrides (e.g. /v1/score embed_override_token_id) on
Qwen3-VL-derived models such as Qwen3.5.

The model runner turns a batch's overrides into ``input_embeds`` and passes it
to ``model.forward``. Qwen3VLForConditionalGeneration.forward used to reject that
keyword, so a score request with overrides killed the scheduler with a
TypeError. CPU-only: no engine, GPU or weights.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

VOCAB = 16
HIDDEN = 4
# Multimodal pad values in input_ids are far outside the vocabulary.
IMAGE_PAD_ID = 1 << 30


def _forward_batch(*, contains_mm_inputs, input_ids):
    return SimpleNamespace(
        input_ids=input_ids,
        input_embeds=None,
        replace_embeds=torch.ones(2, HIDDEN),
        replace_positions=torch.tensor([1, 3]),
        contains_mm_inputs=lambda: contains_mm_inputs,
    )


def _qwen3_vl(language_model):
    model = object.__new__(Qwen3VLForConditionalGeneration)
    model.__dict__.update(
        is_mrope_enabled=False,
        language_model_only=False,
        model=language_model,
        capture_aux_hidden_states=False,
        pp_group=SimpleNamespace(is_last_rank=False),
    )
    return model


def _runner(**model_flags):
    runner = object.__new__(ModelRunner)
    torch.manual_seed(0)
    runner.__dict__.update(
        support_pp=False,
        is_generation=True,
        model=SimpleNamespace(
            get_input_embeddings=lambda: nn.Embedding(VOCAB, HIDDEN), **model_flags
        ),
    )
    return runner


class TestVLMEmbedOverrides(CustomTestCase):
    def test_text_only_input_embeds_reach_language_model(self):
        language_model = Mock(return_value="hidden")
        model = _qwen3_vl(language_model)
        forward_batch = _forward_batch(contains_mm_inputs=False, input_ids=None)
        input_embeds = torch.zeros(4, HIDDEN)

        out = model.forward(
            input_ids=torch.arange(4),
            positions=torch.arange(4),
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )

        self.assertEqual(out, "hidden")
        self.assertIs(language_model.call_args.kwargs["input_embeds"], input_embeds)

    def test_input_embeds_with_multimodal_inputs_is_rejected(self):
        """Taking the text-only path for a multimodal batch would drop its image
        features without an error."""
        language_model = Mock(return_value="hidden")
        model = _qwen3_vl(language_model)
        forward_batch = _forward_batch(contains_mm_inputs=True, input_ids=None)

        with self.assertRaises(ValueError):
            model.forward(
                input_ids=torch.arange(4),
                positions=torch.arange(4),
                forward_batch=forward_batch,
                input_embeds=torch.zeros(4, HIDDEN),
            )
        language_model.assert_not_called()

    def test_runner_scatters_overrides_for_text_only_batch(self):
        forward_batch = _forward_batch(
            contains_mm_inputs=False, input_ids=torch.arange(4)
        )

        kwargs = ModelRunner._extend_forward_kwargs(_runner(), forward_batch, None)

        torch.testing.assert_close(
            kwargs["input_embeds"][forward_batch.replace_positions],
            forward_batch.replace_embeds,
        )

    def test_runner_leaves_multimodal_batch_overrides_to_mm_embedding(self):
        """Embedding a multimodal batch's input_ids would index its image pad
        values out of the vocabulary; prepare_mm_inputs applies its overrides."""
        input_ids = torch.tensor([3, IMAGE_PAD_ID, 5, 7])
        forward_batch = _forward_batch(contains_mm_inputs=True, input_ids=input_ids)

        runner = _runner(
            applies_embed_overrides_in_mm_embedding=(
                Qwen3VLForConditionalGeneration.applies_embed_overrides_in_mm_embedding
            )
        )

        kwargs = ModelRunner._extend_forward_kwargs(runner, forward_batch, None)

        self.assertNotIn("input_embeds", kwargs)

    def test_runner_keeps_overrides_for_models_without_mm_override_support(self):
        """A model whose multimodal path does not go through prepare_mm_inputs
        would silently drop the overrides if the runner skipped them."""
        forward_batch = _forward_batch(
            contains_mm_inputs=True, input_ids=torch.arange(4)
        )

        kwargs = ModelRunner._extend_forward_kwargs(_runner(), forward_batch, None)

        torch.testing.assert_close(
            kwargs["input_embeds"][forward_batch.replace_positions],
            forward_batch.replace_embeds,
        )


if __name__ == "__main__":
    unittest.main()

"""Token embedding overrides (e.g. /v1/score embed_override_token_id) on
Qwen3-VL-derived models such as Qwen3.5.

The model runner turns a batch's overrides into ``input_embeds`` and passes it
to ``model.forward``. Qwen3VLForConditionalGeneration.forward used to reject that
keyword, so a score request with overrides killed the scheduler with a
TypeError. CPU-only: no engine, GPU or weights.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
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
        contains_mm_inputs=Mock(return_value=contains_mm_inputs),
    )


def _runner(*, first_rank=True, **model_flags):
    runner = object.__new__(ModelRunner)
    torch.manual_seed(0)
    runner.__dict__.update(
        support_pp=False,
        is_generation=True,
        dtype=torch.float32,
        pp_group=SimpleNamespace(is_first_rank=first_rank),
        model=SimpleNamespace(
            get_input_embeddings=lambda: nn.Embedding(VOCAB, HIDDEN), **model_flags
        ),
    )
    return runner


class TestVLMEmbedOverrides(CustomTestCase):
    def test_plain_token_batch_skips_pipeline_rank_lookup(self):
        runner = _runner()
        del runner.pp_group
        batch = SimpleNamespace(input_embeds=None, replace_embeds=None)

        self.assertEqual(runner._extend_forward_kwargs(batch, None), {})

    def test_text_only_input_embeds_reach_language_model(self):
        for model_cls in (
            Qwen3VLForConditionalGeneration,
            Qwen4ExpForConditionalGeneration,
        ):
            with self.subTest(model_cls=model_cls.__name__):
                language_model = Mock(return_value="hidden")
                language_model.last_hc_hidden_states = None
                model = object.__new__(model_cls)
                model.__dict__.update(
                    is_mrope_enabled=False,
                    language_model_only=False,
                    model=language_model,
                    capture_aux_hidden_states=False,
                    pp_group=SimpleNamespace(is_last_rank=False),
                )
                forward_batch = _forward_batch(contains_mm_inputs=False, input_ids=None)
                input_embeds = torch.zeros(4, HIDDEN)

                out = model.forward(
                    input_ids=torch.arange(4),
                    positions=torch.arange(4),
                    forward_batch=forward_batch,
                    input_embeds=input_embeds,
                )

                self.assertEqual(out, "hidden")
                self.assertIs(
                    language_model.call_args.kwargs["input_embeds"], input_embeds
                )
                forward_batch.contains_mm_inputs.assert_not_called()

    def test_request_with_both_input_embeds_and_media_is_rejected(self):
        manager = TokenizerManager.__new__(TokenizerManager)
        req = GenerateReqInput(input_embeds=[[0.0] * HIDDEN], image_data="image")
        with self.assertRaisesRegex(ValueError, "cannot be combined with multimodal"):
            asyncio.run(manager._tokenize_one_request(req))

    def test_later_pipeline_stage_uses_proxy_without_embedding_tokens(self):
        for full_embeds in (False, True):
            with self.subTest(full_embeds=full_embeds):
                runner = _runner(first_rank=False)
                runner.support_pp = True
                runner.model.get_input_embeddings = Mock(
                    side_effect=AssertionError("pipeline stage has no token embedding")
                )
                forward_batch = _forward_batch(
                    contains_mm_inputs=False, input_ids=torch.arange(4)
                )
                if full_embeds:
                    forward_batch.input_embeds = torch.zeros(4, HIDDEN)
                proxy = object()
                self.assertEqual(
                    runner._extend_forward_kwargs(forward_batch, proxy),
                    {"pp_proxy_tensors": proxy},
                )

    def test_runner_scatters_overrides_for_text_only_batch(self):
        forward_batch = _forward_batch(
            contains_mm_inputs=False, input_ids=torch.arange(4)
        )

        kwargs = ModelRunner._extend_forward_kwargs(_runner(), forward_batch, None)

        torch.testing.assert_close(
            kwargs["input_embeds"][forward_batch.replace_positions],
            forward_batch.replace_embeds,
        )
        forward_batch.contains_mm_inputs.assert_not_called()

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

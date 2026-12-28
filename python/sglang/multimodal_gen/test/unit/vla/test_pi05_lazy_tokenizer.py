# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_preprocess as pi05_preprocess
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_preprocess import (
    Pi05Preprocessor,
)


class _FakeTokenizer:
    pad_token_id = 0
    padding_side = "left"

    def __init__(self):
        self.calls = 0

    def __call__(self, prompts, **kwargs):
        self.calls += 1
        length = kwargs["max_length"]
        ids = torch.full((len(prompts), length), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(prompts), length), dtype=torch.long)
        ids[:, :3] = torch.tensor([5, 6, 7])
        mask[:, :3] = 1
        return {"input_ids": ids, "attention_mask": mask}


def _gated(*args, **kwargs):
    raise OSError(
        "You are trying to access a gated repo. "
        "401 Client Error. Cannot access gated repo."
    )


@pytest.fixture
def gated_loader():
    with mock.patch.object(
        pi05_preprocess.AutoTokenizer, "from_pretrained", side_effect=_gated
    ) as loader:
        yield loader


@pytest.fixture
def fake_loader():
    tokenizer = _FakeTokenizer()
    with mock.patch.object(
        pi05_preprocess.AutoTokenizer, "from_pretrained", return_value=tokenizer
    ) as loader:
        yield loader, tokenizer


def test_construction_does_not_load_gated_tokenizer(gated_loader):
    preprocessor = Pi05Preprocessor(Pi05PipelineConfig())
    assert preprocessor.config.tokenizer_name == "google/paligemma-3b-pt-224"
    gated_loader.assert_not_called()


def test_tokens_with_masks_never_load_tokenizer(gated_loader):
    preprocessor = Pi05Preprocessor(Pi05PipelineConfig())
    for key_tokens, key_masks in (
        ("tokens", "token_masks"),
        ("tokenized_prompt", "tokenized_prompt_mask"),
    ):
        batch = preprocessor(
            {
                "prompt": "pick up the cup",
                key_tokens: [4, 5, 0, 0],
                key_masks: [1, 1, 0, 0],
            }
        )
        assert batch.tokens.tolist() == [[4, 5, 0, 0]]
        assert batch.token_masks.tolist() == [[True, True, False, False]]
    gated_loader.assert_not_called()


def test_text_prompt_loads_tokenizer_once_and_caches(fake_loader):
    loader, tokenizer = fake_loader
    preprocessor = Pi05Preprocessor(Pi05PipelineConfig())
    loader.assert_not_called()

    first = preprocessor({"prompt": "pick up the cup"})
    second = preprocessor({"prompt": "open the drawer"})

    loader.assert_called_once_with("google/paligemma-3b-pt-224")
    assert tokenizer.padding_side == "right"
    assert tokenizer.calls == 2
    assert first.tokens[0, :3].tolist() == [5, 6, 7]
    assert second.token_masks[0, :4].tolist() == [True, True, True, False]
    assert preprocessor.tokenizer is tokenizer


def test_tokens_without_masks_load_tokenizer_once_and_caches(fake_loader):
    loader, tokenizer = fake_loader
    preprocessor = Pi05Preprocessor(Pi05PipelineConfig())
    loader.assert_not_called()

    first = preprocessor({"tokens": [3, 4, 0, 0]})
    second = preprocessor({"tokenized_prompt": [[3, 0, 5, 0]]})

    loader.assert_called_once_with("google/paligemma-3b-pt-224")
    assert first.token_masks.tolist() == [[True, True, False, False]]
    assert second.token_masks.tolist() == [[True, False, True, False]]
    assert preprocessor.tokenizer is tokenizer


def test_tokenizer_setter_overrides_lazy_load(gated_loader):
    preprocessor = Pi05Preprocessor(Pi05PipelineConfig())
    injected = SimpleNamespace(pad_token_id=0)
    preprocessor.tokenizer = injected
    assert preprocessor.tokenizer is injected
    batch = preprocessor({"tokens": [1, 0]})
    assert batch.token_masks.tolist() == [[True, False]]
    gated_loader.assert_not_called()

# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.configs.pipeline_configs.fineart_vla import FineARTVLAConfig
from sglang.multimodal_gen.configs.pipeline_configs.pi05 import Pi05PipelineConfig
from sglang.multimodal_gen.runtime.models.vlas.fineart_vla import (
    _next_token,
    decode_subtask,
)
from sglang.multimodal_gen.runtime.models.vlas.pi05_core import (
    prepare_optional_full_attention_mask,
)
from sglang.multimodal_gen.runtime.pipelines import fineart_vla as pipeline
from sglang.multimodal_gen.runtime.vla.prefix_cache import VLADensePrefixCache


def test_fineart_is_opt_in():
    assert not Pi05PipelineConfig().enable_subtask_decoding
    config = FineARTVLAConfig()
    assert config.enable_subtask_decoding
    assert not config.supports_native_grouped_requests()
    with pytest.raises(ValueError):
        config.load_checkpoint_config({"type": "pi05"})


def test_reserved_fast_range():
    scores = torch.zeros(1, 257152)
    scores[0, 255999] = 2
    scores[0, 255998] = 1
    assert _next_token(scores.clone(), 129) == 255998
    assert _next_token(scores, 128) == 255999


@pytest.mark.parametrize("limit,expected", [(3, [3, 1]), (1, [3])])
def test_decode_commits_final_token_and_masks_missing_camera(limit, expected):
    calls = []

    class Backbone:
        def embed_language_tokens(self, ids):
            return torch.nn.functional.one_hot(ids, 4).float()

        def __call__(
            self,
            *,
            inputs_embeds,
            position_ids,
            attention_mask,
            past_key_values,
            use_cache,
            prefix_kv_cache_only=False,
        ):
            assert use_cache
            cache = (
                past_key_values
                if past_key_values is not None
                else VLADensePrefixCache()
            )
            x = inputs_embeds[0][:, None]
            cache.update(x, x, 0)
            calls.append((position_ids.tolist(), attention_mask, prefix_kv_cache_only))
            hidden = torch.zeros(1, x.shape[-2], 4)
            hidden[0, -1, 3 if len(calls) == 1 else 1] = 1
            return (hidden, None), cache

    def embed(images, masks, tokens, token_masks):
        assert tokens.tolist() == [[2, 3]]
        pad = torch.tensor([[False, True, True]])
        return torch.zeros(1, 3, 4), pad, torch.zeros_like(pad), (1,)

    core = SimpleNamespace(
        paligemma_with_expert=Backbone(),
        embed_prefix=embed,
        prepare_attention_masks_4d=prepare_optional_full_attention_mask,
    )
    head = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.eye_(head.weight)
    result = decode_subtask(
        core,
        head,
        [],
        [],
        torch.tensor([[2, 3, 0]]),
        torch.tensor([[True, True, False]]),
        eos_token_id=1,
        max_new_tokens=limit,
    )
    assert result.token_ids == expected
    prefix = result.joint_prefix
    assert (
        prefix.prefix_len
        == prefix.past_key_values.get_seq_length()
        == 3 + len(expected)
    )
    assert calls[-1][2]
    for i, (pos, mask, _) in enumerate(calls[1:], 1):
        assert pos == [[1 + i]]
        assert mask.shape == (1, 1, 1, 3 + i)
        assert mask[..., 0].item() < 0
        assert (mask[..., 1:] == 0).all()


@pytest.fixture
def processor(monkeypatch):
    tokenizer = Mock(bos_token_id=2, eos_token_id=1, pad_token_id=0)
    tokenizer.encode.return_value = [4, 5]
    tokenizer.decode.return_value = "pick up cup"
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.pi05_preprocess.AutoTokenizer.from_pretrained",
        lambda *a, **kw: tokenizer,
    )
    return pipeline.FineARTPreprocessor(
        FineARTVLAConfig(state_dim=2, image_size=(8, 8))
    )


@pytest.mark.parametrize("mode", ["action", "predict", "joint"])
def test_stage_reuses_only_unchanged_prefix(processor, monkeypatch, mode):
    model = Mock(device="cpu")
    result = SimpleNamespace(token_ids=[4, 1], joint_prefix=object())
    decode = Mock(return_value=result)
    monkeypatch.setattr(pipeline, "decode_subtask", decode)
    raw = {"subtask_mode": mode, "prompt": "sort dishes"}
    if mode != "joint":
        raw["state"] = [0.0, -1.0]
    state = {"observation": raw}
    batch = SimpleNamespace(extra={"vla": state}, is_warmup=False, prompt="")
    pipeline.FineARTPrefixStage(model, processor).forward(batch, None)
    assert decode.call_count == int(mode != "action")
    assert model.encode_prefix.call_count == int(mode != "joint")
    if mode == "joint":
        assert state["prefix_context"] is result.joint_prefix
        assert (
            processor.tokenizer.encode.call_args.args[0]
            == "User: sort dishes\nAssistant:"
        )
    else:
        instruction = "pick up cup" if mode == "predict" else "sort dishes"
        assert (
            processor.tokenizer.encode.call_args.args[0]
            == f"User: {instruction}, State: 128 0;\n"
        )


@pytest.mark.parametrize(
    "tokens,mask",
    [([1, 2], [0, 1]), ([1, 2], [1]), ([257152], [1]), ([-1], [1]), ([0], [0])],
)
def test_invalid_token_inputs(processor, tokens, mask):
    with pytest.raises(ValueError):
        processor({"tokens": tokens, "token_masks": mask})

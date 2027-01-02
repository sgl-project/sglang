# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch import nn
from transformers import Qwen2_5_VLConfig, Qwen3VLConfig

from sglang.multimodal_gen.runtime.cache.conditioning import ConditioningCache
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import Qwen2_5_VLModel
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import Qwen3VLModel


@pytest.fixture(params=[Qwen2_5_VLConfig, Qwen3VLConfig])
def model(request, srt_runtime):
    config = request.param(
        image_token_id=2,
        video_token_id=3,
        text_config=dict(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            # srt's Qwen3-VL language model needs a layer
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=1,
        ),
        vision_config=dict(
            hidden_size=16,
            intermediate_size=24,
            depth=0,
            num_heads=2,
            patch_size=2,
            temporal_patch_size=1,
            spatial_merge_size=2,
            out_hidden_size=16,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        ),
    )
    if request.param is Qwen3VLConfig:
        # Use the three-axis rotary layout from the Qwen3-VL checkpoint.
        config.text_config.rope_parameters = {
            "rope_type": "default",
            "rope_theta": 5_000_000.0,
            "mrope_section": [24, 20, 20],
            "mrope_interleaved": True,
        }
    yield (
        Qwen2_5_VLModel(config, enable_image_understanding=True)
        if isinstance(config, Qwen2_5_VLConfig)
        else Qwen3VLModel(config)
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen_vl_placeholder_masks(model, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    model.to(device=device, dtype=dtype)
    weight = model.get_input_embeddings().weight
    with torch.no_grad():
        weight.copy_(torch.arange(weight.shape[0], device=device)[:, None])
    ids = torch.tensor([[1, 2, 2, 3], [3, 3, 4, 1]], device=device)
    embeds = model.get_input_embeddings()(ids)
    features = {"image_features": embeds[ids == 2], "video_features": embeds[ids == 3]}
    for input_ids in (ids.cpu(), None):
        masks = model.get_placeholder_mask(input_ids, embeds, **features)
        for token_id, mask in zip((2, 3), masks):
            expected = (ids == token_id).unsqueeze(-1).expand_as(embeds)
            torch.testing.assert_close(mask, expected)
        for kind, message in (("image", "Image"), ("video", "Videos")):
            invalid = dict(features)
            invalid[f"{kind}_features"] = features[f"{kind}_features"][:-1]
            with pytest.raises(ValueError, match=f"{message} features and .* tokens"):
                model.get_placeholder_mask(input_ids, embeds, **invalid)
        empty = model.get_placeholder_mask(input_ids, embeds)
        assert all(
            torch.equal(actual, expected) for actual, expected in zip(empty, masks)
        )
    no_media = model.get_placeholder_mask(ids.new_ones(2, 4), embeds)
    assert not any(mask.any() for mask in no_media)


def test_qwen_vl_embedding_and_decoder_accessors(model):
    keys = set(model.state_dict())
    replacement = nn.Embedding(32, 16)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert model.get_decoder().embed_tokens is replacement
    assert set(model.state_dict()) == keys
    assert (
        dict(model.named_parameters())["language_model.embed_tokens.weight"]
        is replacement.weight
    )
    decoder = nn.Module()
    decoder.embed_tokens = replacement
    model.set_decoder(decoder)
    assert model.get_decoder() is decoder
    assert model.get_input_embeddings() is replacement
    assert set(model.state_dict()) == {
        "language_model.embed_tokens.weight",
        *(f"visual.{name}" for name in model.visual.state_dict()),
    }


@pytest.mark.parametrize("model", [Qwen2_5_VLConfig], indirect=True)
@torch.no_grad()
def test_qwen_edit_reference_order_and_grid(model):
    """Only unique misses are encoded, but each occurrence keeps its own position."""
    model.eval()
    generator = torch.Generator().manual_seed(42)
    for parameter in model.visual.parameters():
        parameter.normal_(std=0.1, generator=generator)
    # B and C have the same packed pixels and patch count, but different grids.
    a = torch.randn(4, 12, generator=generator)
    b = torch.randn(8, 12, generator=generator)
    grid = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 4, 2]])
    pixels = torch.cat([b, a, b, a])
    reordered = grid[[1, 0, 2, 0]]
    expected = model.get_image_features(pixels, reordered)
    cache = ConditioningCache(1 << 20)
    with cache.scope():
        model.get_image_features(torch.cat([a, b]), grid[:2], cache_per_image=True)
        actual = model.get_image_features(pixels, reordered, cache_per_image=True)
        assert cache.hits == 2 and cache.misses == 3
        torch.testing.assert_close(actual, expected)
        # The exact path must not consume results from the smaller batches.
        model.get_image_features(pixels, reordered)
        assert cache.misses == 4


@pytest.mark.parametrize("model", [Qwen3VLConfig], indirect=True)
@torch.no_grad()
def test_qwen3vl_precomputed_image_features_match_pixel_inputs(model):
    model.eval()
    # Inference layers normally populate their empty parameters from a checkpoint.
    generator = torch.Generator().manual_seed(42)
    for parameter in model.parameters():
        parameter.normal_(std=0.1, generator=generator)
    # SRT selects its rotary kernel for the platform at initialization.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    # Two distinct references, each merged into one language-model token.
    grid = torch.tensor([[1, 2, 2], [1, 2, 2]], device=device)
    pixels = (
        torch.arange(8 * 12, dtype=torch.float32, device=device).reshape(8, 12) / 96
    )
    features = model._get_flat_visual_features(pixels, grid)
    assert not torch.equal(features[0][0], features[0][1])
    for last_token in (4, 5):
        ids = torch.tensor([[1, 2, 6, 2, last_token]], device=device)
        kwargs = dict(
            input_ids=ids,
            image_grid_thw=grid,
            use_cache=False,
            return_dict=True,
            position_ids=torch.arange(ids.shape[1], device=device).expand(3, 1, -1),
        )
        expected = model(pixel_values=pixels, **kwargs).last_hidden_state
        actual = model(image_features=features, **kwargs).last_hidden_state
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

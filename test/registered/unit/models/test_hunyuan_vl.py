"""HunyuanOCR against the transformers reference on a random tiny checkpoint."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import HunYuanVLConfig
from transformers import HunYuanVLForConditionalGeneration as ReferenceModel
from transformers.models.hunyuan_vl.modeling_hunyuan_vl import (
    HunYuanVLRotaryEmbedding as ReferenceRotary,
)

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import base as rope_base
from sglang.srt.layers.rotary_embedding import factory
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models import hunyuan, hunyuan_vl
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.hunyuan_vl import get_hunyuan_vl_mrope_positions
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IMAGE_START, IMAGE_END, IMAGE = 118, 119, 120
PATCH = 16
# [t, h, w] in patches: a wide and a tall image, so width and height rows differ.
GRIDS = [[1, 4, 6], [1, 8, 4]]


def _tiny_config() -> HunYuanVLConfig:
    return HunYuanVLConfig(
        text_config=dict(
            vocab_size=200,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=512,
            # The released config.json spells XD-RoPE with these keys.
            rope_parameters={
                "rope_type": "xdrope",
                "type": "xdrope",
                "rope_theta": 10000.0,
                "alpha": 1000.0,
                "factor": 1.0,
                "xdrope_section": [4, 4, 4, 4],
            },
        ),
        vision_config=dict(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            patch_size=PATCH,
            max_image_size=256,
            out_hidden_size=64,
            text_hidden_size=64,
        ),
        image_token_id=IMAGE,
        im_start_id=IMAGE_START,
        im_end_id=IMAGE_END,
    )


def _randomize(model: torch.nn.Module) -> None:
    # The default init leaves logits almost independent of positions.
    for name, param in model.named_parameters():
        if param.ndim < 2:
            param.copy_(0.2 * torch.randn_like(param) + float("norm" in name))
        elif "embed" in name:
            param.copy_(torch.randn_like(param))
        else:
            param.copy_(3.0 * torch.randn_like(param) / param[0].numel() ** 0.5)


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    torch.manual_seed(0)
    model = ReferenceModel(_tiny_config()).eval()
    with torch.no_grad():
        _randomize(model)
    # save_pretrained writes the released checkpoint's weight names.
    path = tmp_path_factory.mktemp("hunyuan_vl")
    model.save_pretrained(path)
    return model, load_file(path / "model.safetensors")


def _prompt() -> tuple[torch.Tensor, list[tuple[int, int]]]:
    merge = _tiny_config().vision_config.spatial_merge_size
    ids, spans = [0, 7, 8], []
    for _, grid_h, grid_w in GRIDS:
        count = (grid_h // merge) * (grid_w // merge + 1) + 2
        ids.append(IMAGE_START)
        spans.append((len(ids), len(ids) + count - 1))
        ids += [IMAGE] * count + [IMAGE_END, 31, 32]
    return torch.tensor(ids), spans


def _image_item(spans, grids) -> MultimodalDataItem:
    item = MultimodalDataItem(modality=Modality.IMAGE, offsets=spans)
    item.image_grid_thw = torch.tensor(grids)
    return item


def _mrope_positions(num_tokens: int, mm_items: list[MultimodalDataItem]):
    return get_hunyuan_vl_mrope_positions(
        num_tokens=num_tokens,
        mm_items=mm_items,
        spatial_merge_size=_tiny_config().vision_config.spatial_merge_size,
    )


def _paired_recomposition(self, freq: torch.Tensor) -> torch.Tensor:
    # Tencent's XD-RoPE layout: both halves of a rotation pair read one row.
    axes = len(self.mrope_section)
    chunks = torch.cat((freq, freq), dim=-1).split(list(self.mrope_section) * 2, dim=-1)
    return torch.cat([chunk[i % axes] for i, chunk in enumerate(chunks)], dim=-1)


def _dense_causal_attention(self, q, k, v, forward_batch, **kwargs):
    tokens = forward_batch.num_tokens
    # The runtime layer takes q.shape[0] for the row count of the batch.
    assert q.shape[0] == tokens
    groups = self.tp_q_head_num // self.tp_k_head_num
    q = q.reshape(tokens, -1, self.head_dim).transpose(0, 1)
    k = (
        k.reshape(tokens, -1, self.head_dim)
        .transpose(0, 1)
        .repeat_interleave(groups, 0)
    )
    v = (
        v.reshape(tokens, -1, self.head_dim)
        .transpose(0, 1)
        .repeat_interleave(groups, 0)
    )
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return out.transpose(0, 1).reshape(tokens, -1)


class _HiddenStates(torch.nn.Module):
    def forward(self, input_ids, hidden_states, lm_head, forward_batch):
        return hidden_states


@pytest.fixture
def runtime():
    with (
        torch.inference_mode(),
        get_context().override_server_args(mm_attention_backend="sdpa"),
        get_parallel().override(
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_tp_group=None,
        ),
        patch.dict(factory._ROPE_DICT, clear=True),
        patch.object(rope_base, "_is_cpu", True),
        patch.object(hunyuan, "create_sampler", lambda: None),
        patch.object(RadixAttention, "forward", _dense_causal_attention),
    ):
        yield


def test_logits_match_transformers(reference, runtime):
    """Checkpoint weight names, the image span layout and the XD-RoPE rows together."""
    reference_model, checkpoint = reference
    model = hunyuan_vl.HunYuanVLForConditionalGeneration(_tiny_config()).eval()
    model.load_weights(checkpoint.items())

    input_ids, spans = _prompt()
    is_image = input_ids == IMAGE
    torch.manual_seed(1)
    pixel_values = torch.randn(sum(h * w for _, h, w in GRIDS), 3 * PATCH * PATCH)
    # transformers 5.x splits rotation pairs across rows; compare with Tencent's layout.
    with patch.object(
        ReferenceRotary, "recomposition_frequencies", _paired_recomposition
    ):
        expected = reference_model(
            input_ids=input_ids[None],
            attention_mask=torch.ones_like(input_ids)[None],
            pixel_values=pixel_values,
            image_grid_thw=torch.tensor(GRIDS),
            mm_token_type_ids=is_image.long()[None],
        ).logits[0]

    image_item = _image_item(spans, GRIDS)
    image_item.feature = pixel_values
    mrope_positions, _ = _mrope_positions(len(input_ids), [image_item])
    input_embeds = model.get_input_embeddings()(input_ids)
    input_embeds[is_image] = model.get_image_feature([image_item])
    forward_batch = SimpleNamespace(
        num_tokens=len(input_ids),
        forward_mode=SimpleNamespace(is_decode=lambda: False),
        mrope_positions=mrope_positions,
    )
    # The runtime logits processor needs a scheduled batch.
    model.logits_processor = _HiddenStates()
    hidden_states = model(
        input_ids, torch.arange(len(input_ids)), forward_batch, input_embeds
    )
    vocab_size = _tiny_config().text_config.vocab_size
    logits = hidden_states @ model.lm_head.weight[:vocab_size].T

    torch.testing.assert_close(logits, expected, rtol=1e-4, atol=1e-4)


def test_mrope_rows_do_not_depend_on_item_grouping(reference):
    """One item per image in any order, or one item for all images, gives the same rows."""
    reference_model, _ = reference
    input_ids, spans = _prompt()
    expected, expected_delta = reference_model.model.get_rope_index(
        input_ids[None], (input_ids == IMAGE).long()[None], torch.tensor(GRIDS)
    )

    per_image = [
        _image_item([spans[1]], [GRIDS[1]]),
        _image_item([spans[0]], [GRIDS[0]]),
    ]
    for mm_items in (per_image, [_image_item(spans, GRIDS)]):
        positions, delta = _mrope_positions(len(input_ids), mm_items)
        # transformers row 0 is the sequence position, which the runtime carries apart.
        assert torch.equal(positions, expected[1:, 0])
        assert torch.equal(delta, expected_delta)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

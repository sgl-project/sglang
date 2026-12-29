"""Regression tests for pipeline and model-helper bugs (CPU only)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.sana_video import (
    SANA_VIDEO_COMPACT_PROMPT_LENGTH,
    SANA_VIDEO_DEFAULT_PROMPT_LENGTH,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.geometry.mesh import MeshRender
from sglang.multimodal_gen.runtime.pipelines.diffusers_pipeline import (
    DiffusersExecutionStage,
    DiffusersPipeline,
)
from sglang.multimodal_gen.runtime.pipelines.ernie_image import ErnieImagePipeline
from sglang.multimodal_gen.runtime.pipelines.sana_video import (
    SanaVideoTextEncodingStage,
    _compact_sana_video_text_outputs,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.hunyuan3d.preprocessing import (
    ImageProcessorV2,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.text_encoding import (
    TextEncodingStage,
)


def _sana_text_outputs(
    valid_tokens: int | list[int],
    sequence_length: int = SANA_VIDEO_DEFAULT_PROMPT_LENGTH,
):
    token_counts = [valid_tokens] if isinstance(valid_tokens, int) else valid_tokens
    batch_size = len(token_counts)
    embeddings = torch.arange(
        sequence_length * batch_size * 2, dtype=torch.float32
    ).reshape(batch_size, sequence_length, 2)
    attention_mask = torch.zeros(batch_size, sequence_length, dtype=torch.long)
    hidden_states_mask = torch.zeros(batch_size, sequence_length, dtype=torch.bool)
    for row, count in enumerate(token_counts):
        attention_mask[row, :count] = 1
        hidden_states_mask[row, :count] = True
    return [
        [embeddings],
        [attention_mask],
        [torch.arange(1, batch_size + 1, dtype=torch.float32)],
        [hidden_states_mask],
        [token_counts],
    ]


def _sana_text_stage(positive_outputs, negative_outputs):
    stage = SanaVideoTextEncodingStage.__new__(SanaVideoTextEncodingStage)
    stage.tokenizers = [SimpleNamespace(encode=lambda _: [1, 2, 3])]
    stage.text_encoders = [object()]
    stage.encode_text = lambda text, *_args, **_kwargs: (
        positive_outputs if isinstance(text, list) else negative_outputs
    )
    return stage


def _sana_text_batch(max_sequence_length=None, *, do_cfg=True):
    return SimpleNamespace(
        prompt="A moving scene",
        negative_prompt="Blurry",
        max_sequence_length=max_sequence_length,
        do_classifier_free_guidance=do_cfg,
        prompt_embeds=[],
        pooled_embeds=[],
        prompt_attention_mask=None,
        prompt_embeds_mask=None,
        prompt_seq_lens=None,
        negative_prompt_embeds=[],
        neg_pooled_embeds=[],
        negative_attention_mask=None,
        negative_prompt_embeds_mask=None,
        negative_prompt_seq_lens=None,
    )


def test_default_texture_follows_width_height_texture_size():
    """texture_size is (width, height); the blank default texture was built as
    (width, height, 3) instead of the (height, width, 3) of a loaded texture."""
    render = MeshRender.__new__(MeshRender)
    render.tex = None
    render.texture_size = (64, 32)

    assert render.get_texture().shape == (32, 64, 3)


@pytest.mark.parametrize("channels", [3, 4])
def test_image_processor_accepts_ndarray_like_pil(channels):
    """An ndarray input fell through to an UnboundLocalError on `mask`."""
    array = np.zeros((6, 10, channels), dtype=np.uint8)
    array[1:5, 2:8] = 200
    processor = ImageProcessorV2(size=8)

    actual = processor.load_image(array)
    expected = processor.load_image(Image.fromarray(array))

    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e)


def test_image_processor_rejects_unsupported_input_type():
    with pytest.raises(TypeError, match="Unsupported image type"):
        ImageProcessorV2(size=8).load_image(torch.zeros(3, 8, 8))


# Distinct value per sample, frame and channel, so swapped axes change the result.
_VALUES = np.fromfunction(lambda b, t, c: 100 * b + 30 * t + 10 * c, (2, 3, 3))
_VIDEOS = torch.from_numpy(_VALUES / 255).float().permute(0, 2, 1)[..., None, None]


@pytest.mark.parametrize(
    "attr, data, expected",
    [
        (
            "frames",
            np.broadcast_to(_VALUES[:, :, None, None] / 255, (2, 3, 2, 4, 3)).copy(),
            _VIDEOS.expand(2, 3, 3, 2, 4),
        ),
        (
            "frames",
            [
                [Image.new("RGB", (4, 2), tuple(map(int, frame))) for frame in video]
                for video in _VALUES
            ],
            _VIDEOS.expand(2, 3, 3, 2, 4),
        ),
        (
            "images",
            [Image.new("RGB", (4, 2), tuple(map(int, video[0]))) for video in _VALUES],
            _VIDEOS[:, :, 0].expand(2, 3, 2, 4),
        ),
    ],
    ids=["np-videos", "pil-videos", "pil-images"],
)
def test_diffusers_output_layout_is_channels_first(attr, data, expected):
    """Video outputs were permuted twice (np), PIL video lists lost all but the
    first sample, and several PIL images were stacked as video frames."""
    stage = DiffusersExecutionStage.__new__(DiffusersExecutionStage)

    output = stage._postprocess_output(
        stage._extract_output(SimpleNamespace(**{attr: data}))
    )

    torch.testing.assert_close(output, expected)


def test_sana_video_negative_prompt_uses_requested_sequence_length():
    """The negative prompt was always encoded at 300 tokens, so a custom
    max_sequence_length gave positive and negative embeddings different lengths."""
    stage = SanaVideoTextEncodingStage.__new__(SanaVideoTextEncodingStage)
    captured = {}
    stage.encode_text = lambda *args, **kwargs: captured.update(kwargs)

    stage._encode_negative_text(
        SimpleNamespace(negative_prompt="Blurry", max_sequence_length=128), None, [0]
    )
    assert captured["max_length"] == 128

    stage._encode_negative_text(
        SimpleNamespace(negative_prompt="Blurry", max_sequence_length=None), None, [0]
    )
    assert captured["max_length"] == SANA_VIDEO_DEFAULT_PROMPT_LENGTH


@pytest.mark.parametrize(
    "valid_tokens,expected_width",
    [
        (18, SANA_VIDEO_COMPACT_PROMPT_LENGTH),
        (SANA_VIDEO_COMPACT_PROMPT_LENGTH, SANA_VIDEO_COMPACT_PROMPT_LENGTH),
        (SANA_VIDEO_COMPACT_PROMPT_LENGTH + 1, SANA_VIDEO_DEFAULT_PROMPT_LENGTH),
    ],
)
def test_sana_video_compacts_only_a_fully_masked_default_suffix(
    valid_tokens, expected_width
):
    outputs = _sana_text_outputs(valid_tokens, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
    compacted = _compact_sana_video_text_outputs(
        outputs, SANA_VIDEO_DEFAULT_PROMPT_LENGTH
    )

    assert compacted[0][0].shape == (1, expected_width, 2)
    assert compacted[1][0].shape == (1, expected_width)
    assert compacted[3][0].shape == (1, expected_width)
    torch.testing.assert_close(compacted[0][0], outputs[0][0][:, :expected_width])
    torch.testing.assert_close(compacted[1][0], outputs[1][0][:, :expected_width])
    torch.testing.assert_close(compacted[3][0], outputs[3][0][:, :expected_width])
    assert compacted[4] == outputs[4]
    torch.testing.assert_close(compacted[2][0], outputs[2][0])


@pytest.mark.parametrize(
    "valid_tokens,expected_width",
    [
        ([40, 100], SANA_VIDEO_DEFAULT_PROMPT_LENGTH),
        ([40, 60], SANA_VIDEO_COMPACT_PROMPT_LENGTH),
    ],
)
def test_sana_video_compaction_uses_batch_wide_mask_validity(
    valid_tokens, expected_width
):
    outputs = _sana_text_outputs(valid_tokens)
    compacted = _compact_sana_video_text_outputs(
        outputs, SANA_VIDEO_DEFAULT_PROMPT_LENGTH
    )

    assert compacted[0][0].shape == (2, expected_width, 2)
    assert compacted[1][0].shape == (2, expected_width)
    assert compacted[3][0].shape == (2, expected_width)
    torch.testing.assert_close(compacted[0][0], outputs[0][0][:, :expected_width])


@pytest.mark.parametrize(
    "mask_index,value",
    [(1, 1), (3, True)],
    ids=["attention-mask", "hidden-states-mask"],
)
def test_sana_video_preserves_noncontiguous_suffix_validity(mask_index, value):
    outputs = _sana_text_outputs(18, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
    outputs[mask_index][0][0, 70] = value
    assert (
        _compact_sana_video_text_outputs(outputs, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
        is outputs
    )


def test_sana_video_preserves_incompatible_mask_shape():
    outputs = _sana_text_outputs(18, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
    outputs[1][0] = outputs[1][0].unsqueeze(-1)
    assert (
        _compact_sana_video_text_outputs(outputs, SANA_VIDEO_DEFAULT_PROMPT_LENGTH)
        is outputs
    )


@pytest.mark.parametrize("sequence_length", [64, 128])
def test_sana_video_text_stage_preserves_explicit_sequence_length(sequence_length):
    encoded_length = sequence_length + 1
    positive_outputs = _sana_text_outputs(encoded_length, encoded_length)
    stage = _sana_text_stage(positive_outputs, None)
    batch = _sana_text_batch(sequence_length, do_cfg=False)

    stage.forward(batch, None)

    assert batch.prompt_embeds[0].shape[1] == sequence_length
    assert batch.prompt_attention_mask[0].shape[1] == sequence_length
    assert batch.prompt_embeds_mask[0].shape[1] == sequence_length


@pytest.mark.parametrize(
    "positive_tokens,negative_tokens",
    [(163, 18), (18, 163)],
)
def test_sana_video_compacts_cfg_branches_independently(
    positive_tokens, negative_tokens
):
    positive_outputs = _sana_text_outputs(positive_tokens)
    negative_outputs = _sana_text_outputs(negative_tokens)
    stage = _sana_text_stage(positive_outputs, negative_outputs)
    batch = _sana_text_batch(do_cfg=True)

    stage.forward(batch, None)

    positive_width = (
        SANA_VIDEO_COMPACT_PROMPT_LENGTH
        if positive_tokens <= SANA_VIDEO_COMPACT_PROMPT_LENGTH
        else SANA_VIDEO_DEFAULT_PROMPT_LENGTH
    )
    negative_width = (
        SANA_VIDEO_COMPACT_PROMPT_LENGTH
        if negative_tokens <= SANA_VIDEO_COMPACT_PROMPT_LENGTH
        else SANA_VIDEO_DEFAULT_PROMPT_LENGTH
    )
    assert batch.prompt_embeds[0].shape == (1, positive_width, 2)
    assert batch.negative_prompt_embeds[0].shape == (1, negative_width, 2)
    assert batch.prompt_attention_mask[0].shape == (1, positive_width)
    assert batch.prompt_embeds_mask[0].shape == (1, positive_width)
    assert batch.negative_attention_mask[0].shape == (1, negative_width)
    assert batch.negative_prompt_embeds_mask[0].shape == (1, negative_width)
    assert batch.prompt_seq_lens == [[positive_tokens]]
    assert batch.negative_prompt_seq_lens == [[negative_tokens]]
    assert int(batch.prompt_attention_mask[0].sum()) == positive_tokens
    assert int(batch.negative_attention_mask[0].sum()) == negative_tokens


def test_negative_prompt_uses_requested_sequence_length():
    """The shared stage encoded the negative prompt at the tokenizer default, so a
    custom max_sequence_length gave the CFG branches different text lengths."""
    stage = TextEncodingStage.__new__(TextEncodingStage)
    captured = {}
    stage.encode_text = lambda *args, **kwargs: captured.update(kwargs)

    stage.get_or_compute_negative_text_embedding(
        SimpleNamespace(negative_prompt="Blurry", max_sequence_length=128), None, [0]
    )
    assert captured["max_length"] == 128


@pytest.mark.parametrize(
    "pe_entry, expected",
    [([None, None], False), (["transformers", "Mistral3Model"], True)],
)
def test_ernie_absent_pe_component_is_not_detected(monkeypatch, pe_entry, expected):
    """model_index.json records an absent component as [null, null]; that was
    treated as a real prompt-enhancement model and loading then failed."""
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.pipelines.ernie_image.maybe_download_model_index",
        lambda path: {"pe": pe_entry},
    )
    pipeline = ErnieImagePipeline.__new__(ErnieImagePipeline)

    assert (
        pipeline._has_pe_in_model_index(SimpleNamespace(model_path="org/ernie"))
        is expected
    )


def test_diffusers_kwargs_do_not_override_validated_batch_fields():
    """diffusers_kwargs must not replace validated batch values.

    The HTTP layer rejects these keys, but the pipeline stage is the last
    line of defense for other ingress paths (e.g. the CLI): validated
    fields win, genuine pipeline extras still pass through, and a
    non-dict payload is ignored instead of crashing.
    """
    stage = DiffusersExecutionStage.__new__(DiffusersExecutionStage)
    batch = SimpleNamespace(
        prompt="a red cube",
        negative_prompt=None,
        num_inference_steps=1,
        guidance_scale=5.0,
        true_cfg_scale=None,
        height=256,
        width=256,
        num_frames=9,
        generator=None,
        seed=42,
        generator_device="cpu",
        condition_image=None,
        pixel_values=None,
        image_path=None,
        num_outputs_per_prompt=1,
        extra={
            "diffusers_kwargs": {
                "num_inference_steps": 30,
                "width": 8192,
                "height": 8192,
                "max_sequence_length": 512,
            }
        },
    )

    kwargs = stage._build_pipeline_kwargs(batch)

    assert kwargs["num_inference_steps"] == 1
    assert kwargs["width"] == 256
    assert kwargs["height"] == 256
    assert kwargs["max_sequence_length"] == 512

    batch.extra = {"diffusers_kwargs": "not-a-dict"}
    kwargs = stage._build_pipeline_kwargs(batch)
    assert kwargs["num_inference_steps"] == 1
    assert "max_sequence_length" not in kwargs


@pytest.mark.parametrize("legacy_order", [False, True])
def test_diffusers_pipeline_add_stage_accepts_both_argument_orders(legacy_order):
    pipeline = DiffusersPipeline.__new__(DiffusersPipeline)
    pipeline.modules = {}
    pipeline._disagg_role = RoleType.MONOLITHIC
    pipeline._stages = []
    pipeline._stage_name_mapping = {}
    stage = DiffusersExecutionStage(None)
    if legacy_order:
        pipeline.add_stage("diffusers_execution", stage)
    else:
        pipeline.add_stage(stage, "diffusers_execution")
    assert pipeline._stage_name_mapping == {"diffusers_execution": stage}
    assert pipeline._stages == [stage]


def test_unknown_sta_mode_reports_the_configured_name():
    """An unknown STA mode must surface as the enum lookup error that names the
    configured mode."""
    stage = DenoisingStage.__new__(DenoisingStage)
    server_args = SimpleNamespace(
        attention_backend_config=SimpleNamespace(STA_mode="STA_BOGUS")
    )

    with pytest.raises(KeyError, match="STA_BOGUS"):
        stage.prepare_sta_param(SimpleNamespace(), server_args)

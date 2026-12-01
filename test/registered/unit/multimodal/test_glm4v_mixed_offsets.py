import asyncio
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.encoder.receiver import (
    EmbeddingData,
    MultiModalEmbeddingData,
)
from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _glm_video_metadata,
    _merge_glm_video_configs,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _processor():
    processor = Glm4vImageProcessor.__new__(Glm4vImageProcessor)
    processor.IM_TOKEN_ID = 99
    processor.VIDEO_START_TOKEN_ID = 101
    processor.VIDEO_END_TOKEN_ID = 102
    return processor


def test_glm4v_partitions_shared_image_and_video_token_offsets():
    processor = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor(
        [
            1,
            99,
            99,  # image 1
            2,
            99,
            99,
            99,  # image 2
            3,
            101,  # begin video
            4,
            99,
            99,  # frame 1
            5,
            99,
            99,
            99,  # frame 2
            6,
            102,  # end video
            7,
        ]
    )

    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (1, 2),
        (4, 6),
    ]
    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (10, 11),
        (13, 15),
    ]


def test_glm4v_keeps_interleaved_media_offsets_in_their_modalities():
    processor = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor(
        [
            101,
            99,
            99,
            102,  # video 1
            8,
            99,  # image
            9,
            101,
            99,
            10,
            99,
            102,  # video 2
        ]
    )

    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (5, 5)
    ]
    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (1, 2),
        (8, 8),
        (10, 10),
    ]


def test_glm5next_epd_preserves_video_timestamps_and_positions():
    from transformers.models.glm5_next.processing_glm5_next import Glm5NextProcessor

    processor = _processor()
    processor.VIDEO_TOKEN_ID = 98
    processor.IM_START_TOKEN_ID = 103
    processor.IM_END_TOKEN_ID = 104
    processor.hf_config = SimpleNamespace(
        model_type="glm5_next",
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    processor._processor = Glm5NextProcessor.__new__(Glm5NextProcessor)
    processor._processor.video_processor = SimpleNamespace(merge_size=2)
    processor._processor.image_token = "<|image|>"
    token_ids = {
        "<|begin_of_image|>": 103,
        "<|image|>": 99,
        "<|end_of_image|>": 104,
        "1.0": 201,
        "5.0": 202,
        "2.0": 203,
        "seconds": 204,
    }

    def encode(text, add_special_tokens=False):
        assert not add_special_tokens
        return [token_ids[part] for part in re.findall(r"<\|[^|]+\|>|[^<\s]+", text)]

    processor._tokenizer = SimpleNamespace(encode=encode)
    image_grid = torch.tensor([[1, 2, 4]])
    video_grids = torch.tensor([[2, 2, 4], [1, 4, 2]])
    first = EmbeddingData(
        "request",
        3,
        0,
        video_grids[:1],
        Modality.VIDEO,
        torch.arange(8).reshape(4, 2).to(torch.bfloat16),
        glm_video_metadata=[_glm_video_metadata(180, 30, 6, [30, 31, 150, 151])],
    )
    image = EmbeddingData(
        "request",
        3,
        1,
        image_grid,
        Modality.IMAGE,
        torch.ones(2, 2, dtype=torch.bfloat16),
    )
    last = EmbeddingData(
        "request",
        3,
        2,
        video_grids[1:],
        Modality.VIDEO,
        torch.full((2, 2), 10, dtype=torch.bfloat16),
        glm_video_metadata=[_glm_video_metadata(90, 30, 3, [60])],
    )
    # Independent encoders need not complete in prompt order.
    parts = MultiModalEmbeddingData.from_embedding_data(last, model_type="glm5_next")
    parts.add(first)
    parts.add(image)
    prompt = [101, 98, 102, 7, 103, 99, 104, 8, 101, 98, 102]
    metadata = parts.get_mm_extra_meta()
    embeddings = parts.get_embedding(is_concat=True)
    output = processor.get_validated_mm_data(prompt, embeddings, **metadata)

    expected_ids = [
        101,
        103,
        99,
        99,
        104,
        201,
        204,
        103,
        99,
        99,
        104,
        202,
        204,
        102,
        7,
        103,
        99,
        99,
        104,
        8,
        101,
        103,
        99,
        99,
        104,
        203,
        204,
        102,
    ]
    assert output.input_ids == expected_ids
    assert [item.offsets for item in output.mm_items] == [
        [(2, 3), (8, 9)],
        [(16, 17)],
        [(22, 23)],
    ]
    for item, part in zip(output.mm_items, (first, image, last)):
        torch.testing.assert_close(item.precomputed_embeddings, part.embedding)
    positions, delta = MRotaryEmbedding.get_rope_index_glm4v(
        torch.tensor([expected_ids]), processor.hf_config, image_grid, video_grids, None
    )
    torch.testing.assert_close(output.mrope_positions, positions.squeeze(1))
    torch.testing.assert_close(output.mrope_position_delta, delta)

    video_metadata = metadata.pop("glm_video_metadata")
    legacy_output = processor.get_validated_mm_data(prompt, embeddings, **metadata)
    assert all(len(item.offsets) == 1 for item in legacy_output.mm_items)

    metadata["glm_video_metadata"] = video_metadata[:1]
    with pytest.raises(ValueError, match="requires sampling metadata for each video"):
        processor.get_validated_mm_data(prompt, embeddings, **metadata)


def test_glm5next_epd_encoder_exports_sampled_metadata():
    from sglang.srt.disaggregation.encoder.preprocessor import EncoderPreprocessor

    preprocessor = EncoderPreprocessor.__new__(EncoderPreprocessor)
    preprocessor.model_type = "glm5_next"
    preprocessor.preproc_executor = None
    metadata = [_glm_video_metadata(180, 30, 6, [30, 31, 150, 151])]

    async def load_videos(_):
        return [object()], {"video_metadata": metadata}

    preprocessor._flatten_and_load_videos = load_videos
    preprocessor.video_processor = lambda **_: {"video_grid_thw": [[2, 2, 4]]}
    result = asyncio.run(preprocessor._process_video_items(["video"], None))
    assert result["glm_video_metadata"] == metadata


class _Glm5NextLikeVideoProcessor:
    fps = 2
    max_frames = 2048
    max_duration = 0
    max_image_tokens = 16384
    patch_size = 14
    merge_size = 2
    temporal_patch_size = 2


class _Glm4vLikeVideoProcessor:
    """GLM-4.1V/4.6V shape: no max_frames, HF sampler stops at max_duration * fps."""

    fps = 2
    max_duration = 300

    def sample_frames(self, metadata, fps=None):
        duration = min(metadata.duration, self.max_duration)
        count = int(duration * (fps or self.fps))
        return np.linspace(0, metadata.total_num_frames - 1, count, dtype=int)


class _FakeVideoReader:
    avg_fps = 30.0

    def __init__(self, seconds):
        self._num_frames = int(seconds * self.avg_fps)

    def __len__(self):
        return self._num_frames

    def get_frames_at(self, indices):
        return np.zeros((len(indices), 2, 2, 3), dtype=np.uint8)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_glm5next_epd_dp_encoder_exports_global_frame_metadata(monkeypatch, tp_rank):
    from sglang.srt.disaggregation.encoder import preprocessor as preprocessor_module

    preprocessor = preprocessor_module.EncoderPreprocessor.__new__(
        preprocessor_module.EncoderPreprocessor
    )
    preprocessor.model_type = "glm5_next"
    preprocessor.preproc_executor = None
    preprocessor.io_executor = None
    parallel = SimpleNamespace(
        attn_tp_rank=tp_rank,
        attn_tp_size=2,
        attn_tp_group=SimpleNamespace(cpu_group=object()),
    )
    monkeypatch.setattr(preprocessor_module, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        preprocessor_module.torch.distributed, "all_reduce", lambda *_, **__: None
    )

    video = _FakeVideoReader(seconds=2)
    global_indices = [2, 3, 10, 11, 22, 23, 50, 51]

    async def load_videos(_):
        return await preprocessor._dp_sharded_decode_single_video(
            video,
            {},
            video_processor_kwargs={},
            precomputed_indices=global_indices,
        )

    preprocessor._flatten_and_load_videos = load_videos
    preprocessor.video_processor = lambda **_: {"video_grid_thw": [[2, 2, 4]]}
    result = asyncio.run(preprocessor._process_video_items(["video"], None))
    assert result["glm_video_metadata"] == [
        _glm_video_metadata(60, 30.0, 2.0, global_indices)
    ]


def _video_defaults(processor, **server_video_config):
    return {**glm_processor_video_config(processor), **server_video_config}


def _merge_one(defaults, request):
    return _merge_glm_video_configs(defaults, [request])[0]


def test_glm_video_merge_does_not_inject_omitted_max_frames():
    """Any max_frames bypasses the HF sampler, so an fps-only request must not gain one."""
    defaults = _video_defaults(_Glm4vLikeVideoProcessor())
    assert _merge_one(defaults, {}) == defaults
    assert "max_frames" not in _merge_one(defaults, {"fps": 1})


@pytest.mark.parametrize(
    "server, request_config, key, expected",
    [
        ({}, {"fps": 60}, "fps", 2.0),
        ({}, {"max_frames": 1_000_000}, "max_frames", 2048),
        ({}, {"max_frames": 10**400}, "max_frames", 2048),
        ({}, {"max_image_tokens": 10**9}, "max_image_tokens", 16384),
        ({"max_frames": 4096}, {"max_frames": 10**6}, "max_frames", 4096),
        (
            {"max_tokens_per_frame": 512},
            {"max_tokens_per_frame": 10**6},
            "max_tokens_per_frame",
            512,
        ),
    ],
)
def test_glm_video_merge_clamps_request_to_deployment_limit(
    server, request_config, key, expected
):
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor(), **server)
    assert _merge_one(defaults, request_config)[key] == expected


@pytest.mark.parametrize("server", [{}, {"fps": 3}])
def test_glm4v_request_cannot_sample_more_frames_than_default(server):
    """A request max_frames switches to the fallback sampler; it must not exceed the HF default count."""
    processor = _Glm4vLikeVideoProcessor()
    defaults = _video_defaults(processor, **server)
    video = _FakeVideoReader(seconds=3600)

    def frame_count(request):
        frames, _ = glm_sample_and_decode_sync(
            video, _merge_one(defaults, request), processor
        )
        return len(frames)

    default_count = frame_count({})
    assert frame_count({"fps": 60, "max_frames": 1_000_000}) <= default_count


def _patch_glm_resizers(monkeypatch):
    monkeypatch.setattr(
        glm4v_module,
        "_resize_frames_to_max_tokens",
        lambda frames, max_tokens_per_frame: ("per_frame", max_tokens_per_frame),
    )
    monkeypatch.setattr(
        glm4v_module,
        "_pre_resize_frames_for_processor",
        lambda frames, **budget: ("presize",),
    )


def test_glm_decode_drops_request_per_frame_cap_over_pixel_budget(monkeypatch):
    """A request per-frame cap is kept only while its total pixels fit the shared budget.

    Per-frame resize counts 784 px per token and presize counts 1568, so 16384 tokens
    x 2 frames fits a 16384-token video budget exactly.
    """
    _patch_glm_resizers(monkeypatch)
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor())
    config = _merge_one(defaults, {"max_tokens_per_frame": 16384})
    video = _FakeVideoReader(seconds=1)

    assert glm_decode_frames_at(video, [0, 1], config) == ("per_frame", 16384)
    assert glm_decode_frames_at(video, [0, 1, 2], config) == ("presize",)
    # A DP shard decides on the full clip length, not its own slice.
    assert glm_decode_frames_at(video, [0], config, budget_frame_count=3) == (
        "presize",
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

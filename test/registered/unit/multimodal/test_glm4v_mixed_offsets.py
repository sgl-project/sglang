from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _merge_glm_video_configs,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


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


def test_glm4v_encoder_disaggregated_prompt_keeps_image_grid_positions():
    processor = _processor()
    processor.IM_START_TOKEN_ID = 97
    processor.IM_END_TOKEN_ID = 96
    processor.VIDEO_TOKEN_ID = 100
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        rope_scaling={"mrope_section": [8, 12, 12]},
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    output = processor.get_mm_data(
        [5, 97, 99, 96, 7],
        {Modality.IMAGE: torch.zeros(6, 8)},
        img_grid_thw=torch.tensor([[1, 4, 6]]),
    )

    assert output.input_ids == [5, 97, 99, 99, 99, 99, 99, 99, 96, 7]
    assert torch.equal(
        output.mrope_positions,
        torch.tensor(
            [
                [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
                [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
                [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
            ],
            dtype=torch.long,
        ),
    )
    assert torch.equal(output.mrope_position_delta, torch.tensor([[-3]]))


def test_glm4v_encoder_disaggregated_prompt_skips_mrope_when_disabled(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("get_rope_index_glm4v should not be called without mRoPE")

    monkeypatch.setattr(
        glm4v_module.MRotaryEmbedding, "get_rope_index_glm4v", staticmethod(_fail)
    )

    processor = _processor()
    processor.IM_START_TOKEN_ID = 97
    processor.IM_END_TOKEN_ID = 96
    processor.VIDEO_TOKEN_ID = 100
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        rope_scaling=None,
        rope_parameters=None,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    output = processor.get_mm_data(
        [5, 97, 99, 96, 7],
        {Modality.IMAGE: torch.zeros(6, 8)},
        img_grid_thw=torch.tensor([[1, 4, 6]]),
    )

    assert output.input_ids == [5, 97, 99, 99, 99, 99, 99, 99, 96, 7]
    assert output.mrope_positions is None
    assert output.mrope_position_delta is None

    # Nested text_config.rope_parameters with mrope_section enables M-RoPE.
    assert Glm4vImageProcessor._uses_mrope(
        SimpleNamespace(
            text_config=SimpleNamespace(rope_parameters={"mrope_section": [8, 12, 12]})
        )
    )
    assert not Glm4vImageProcessor._uses_mrope(
        SimpleNamespace(
            text_config=SimpleNamespace(rope_parameters={"mrope_section": None}),
            rope_scaling={"rope_type": "default"},
        )
    )


def test_glm4v_prefers_tokenized_epd_input_only():
    assert Glm4vImageProcessor.prefer_tokenized_input is False
    assert Glm4vImageProcessor.prefer_tokenized_epd_input is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

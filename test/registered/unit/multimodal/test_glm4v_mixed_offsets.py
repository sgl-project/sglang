import asyncio
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import Glm4vImageProcessor as HfGlm4vImageProcessor
from transformers import Glm4vProcessor, Glm4vVideoProcessor, PreTrainedTokenizerFast

from sglang.srt.multimodal.media_budget import MediaThreadPool
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.mrope_rope_index import _glm4v_uses_mrope
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _merge_glm_video_configs,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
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


def _tiny_glm4v_hf_processor():
    words = ["[UNK]", "[PAD]", "describe", "the", "screen", "then", "click"]
    backend = Tokenizer(
        models.WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]"
    )
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|image|>",
                "<|video|>",
                "<|begin_of_image|>",
                "<|end_of_image|>",
                "<|begin_of_video|>",
                "<|end_of_video|>",
            ]
        }
    )
    return Glm4vProcessor(
        image_processor=HfGlm4vImageProcessor(),
        tokenizer=tokenizer,
        video_processor=Glm4vVideoProcessor(),
    )


def _image_prompt_processor(hf_processor):
    processor = _processor()
    processor._image_prompt_tokenizer = hf_processor.tokenizer
    processor._tokenizer_auto_adds_specials = False
    processor._pixel_values_dtype = None
    processor._feature_transport = MultimodalFeatureTransport(
        "cpu", base_gpu_id=0, skip_mm_pool=True
    )
    processor.FEATURE_NAMES = ["pixel_values"]
    processor.mm_tokens = MultimodalSpecialTokens(
        image_token="<|image|>",
        image_token_id=hf_processor.tokenizer.convert_tokens_to_ids("<|image|>"),
    )
    return processor


def _done(value):
    future = Future()
    future.set_result(value)
    return future


_IMAGE = "<|begin_of_image|><|image|><|end_of_image|>"


@pytest.mark.parametrize(
    "encoded_prompt",
    [
        f"describe {_IMAGE} the screen then {_IMAGE} click",
        # One placeholder for two images: the HF processor is called instead.
        f"describe {_IMAGE} the screen",
    ],
)
def test_glm4v_image_prompt_tokenized_apart_matches_the_hf_processor(encoded_prompt):
    """Tokenizing the prompt apart and repeating each image token gives the ids of
    one HF processor call: the image token is a special token, so the text around
    it tokenizes the same either way."""
    hf_processor = _tiny_glm4v_hf_processor()
    processor = _image_prompt_processor(hf_processor)
    prompt = f"describe {_IMAGE} the screen then {_IMAGE} click"
    generator = torch.Generator().manual_seed(0)
    images = [
        torch.randint(0, 256, (3, 56, 84), dtype=torch.uint8, generator=generator),
        torch.randint(0, 256, (3, 112, 56), dtype=torch.uint8, generator=generator),
    ]
    expected = hf_processor(
        text=[prompt], images=images, padding=True, return_tensors="pt"
    )

    actual = processor._call_processor(
        hf_processor,
        prompt,
        None,
        {
            "images": images,
            "prompt_ids_future": _done(processor._encode_image_prompt(encoded_prompt)),
        },
    )

    assert torch.equal(actual["input_ids"], expected["input_ids"])
    assert torch.equal(actual["image_grid_thw"], expected["image_grid_thw"])
    assert torch.equal(actual["pixel_values"], expected["pixel_values"])


class _CombineReached(Exception):
    pass


def _image_request_processor(*, encode, load_mm_data, prompt_ids_futures):
    async def combine(base_output, mm_tokens, **kwargs):
        prompt_ids_futures.append(kwargs.get("prompt_ids_future"))
        raise _CombineReached

    processor = _processor()
    processor._processor = None
    processor.video_config = {}
    processor.mm_tokens = MultimodalSpecialTokens(image_token="<|image|>")
    processor.io_executor = MediaThreadPool(max_workers=1)
    processor._encode_image_prompt = encode
    processor.load_mm_data = load_mm_data
    processor.process_and_combine_mm_data_async = combine
    return processor


def _process_image_request(processor):
    return processor.process_mm_data_async(
        image_data=["image"],
        input_text=f"describe {_IMAGE}",
        request_obj=SimpleNamespace(video_data=None),
    )


def test_glm4v_image_prompt_is_tokenized_while_the_images_load():
    """A multi-turn prompt takes tens of milliseconds to tokenize; tokenized after
    the images are loaded, it adds that time to every image request."""
    encoded_during_image_work = []
    prompt_ids_futures = []

    async def run():
        loop = asyncio.get_running_loop()
        encode_started = asyncio.Event()
        image_work_running = threading.Event()

        def encode(text):
            loop.call_soon_threadsafe(encode_started.set)
            encoded_during_image_work.append(image_work_running.wait(timeout=5))
            return [7, 99, 8]

        async def load_mm_data(**kwargs):
            await asyncio.wait_for(encode_started.wait(), timeout=5)
            image_work_running.set()
            return SimpleNamespace(images=["image"], videos=None)

        processor = _image_request_processor(
            encode=encode,
            load_mm_data=load_mm_data,
            prompt_ids_futures=prompt_ids_futures,
        )
        try:
            await _process_image_request(processor)
        finally:
            processor.io_executor.shutdown(wait=True)

    with pytest.raises(_CombineReached):
        asyncio.run(run())
    assert [future.result() for future in prompt_ids_futures] == [[7, 99, 8]]
    assert encoded_during_image_work == [True]


def test_glm4v_queued_tokenization_is_dropped_when_image_loading_fails():
    encoded = []
    pool_released = threading.Event()

    async def load_mm_data(**kwargs):
        raise ValueError("bad image")

    processor = _image_request_processor(
        encode=encoded.append, load_mm_data=load_mm_data, prompt_ids_futures=[]
    )
    processor.io_executor.submit(pool_released.wait, 5)
    try:
        with pytest.raises(ValueError, match="bad image"):
            asyncio.run(_process_image_request(processor))
    finally:
        pool_released.set()
        processor.io_executor.shutdown(wait=True)

    assert encoded == []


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
    # Scheduler._maybe_compute_mrope_positions() must also stay a no-op when
    # mrope_section is unset.
    assert processor.compute_mrope_positions(output.input_ids, output.mm_items) == (
        None,
        None,
    )

    # Nested text_config.rope_parameters with mrope_section enables M-RoPE.
    assert _glm4v_uses_mrope(
        SimpleNamespace(
            text_config=SimpleNamespace(rope_parameters={"mrope_section": [8, 12, 12]})
        )
    )
    assert not _glm4v_uses_mrope(
        SimpleNamespace(
            text_config=SimpleNamespace(rope_parameters={"rope_theta": 10000}),
            rope_scaling={"rope_type": "default"},
        )
    )


def test_glm4v_encoder_disaggregated_video_matches_ordinary_layout_and_mrope():
    """EPD video rebuilds must expand into GLM per-frame IM_TOKEN_ID blocks so
    both embedding offsets and get_rope_index_glm4v() match ordinary video
    processing (negative decode delta rather than plain text positions)."""
    ts_token_map = {
        "0": [50],
        "1": [51],
        "0.0 seconds": [60, 61],
        "1.0 seconds": [62, 63],
    }

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return list(ts_token_map[text])

    class _FakeGlm4vHFProcessor:
        def replace_frame_token_id(self, timestamp_sec, num_image_tokens=1):
            return f"<|begin_of_image|>{'<|image|>' * num_image_tokens}<|end_of_image|>{int(timestamp_sec)}"

    processor = _processor()
    processor.IM_START_TOKEN_ID = 97
    processor.IM_END_TOKEN_ID = 96
    processor.VIDEO_TOKEN_ID = 100
    processor._tokenizer = _FakeTokenizer()
    processor._processor = _FakeGlm4vHFProcessor()
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        rope_scaling={"mrope_section": [8, 12, 12]},
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    # Video-only EPD prompt: 2 frames x (4x4 / 2^2 = 4 tokens/frame) = 8 tokens.
    video_grid = torch.tensor([[2, 4, 4]], dtype=torch.long)
    video_emb = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    epd_video_only = processor.get_validated_mm_data(
        [5, 101, 100, 102, 7],
        {Modality.VIDEO: video_emb},
        video_grid_thw=video_grid,
        video_timestamps=[[0.0, 1.0]],
    )

    # Ordinary HF GLM-4V expanded sequence for the same 2-frame video:
    # [5, VIDEO_START, IM_START, IM*4, IM_END, ts("0"), IM_START, IM*4, IM_END, ts("1"), VIDEO_END, 7]
    ordinary_video_ids = [
        5,
        101,
        97,
        99,
        99,
        99,
        99,
        96,
        50,
        97,
        99,
        99,
        99,
        99,
        96,
        51,
        102,
        7,
    ]
    assert epd_video_only.input_ids == ordinary_video_ids
    assert epd_video_only.video_token_id == 99
    assert len(epd_video_only.mm_items) == 1
    assert epd_video_only.mm_items[0].offsets == [(3, 6), (10, 13)]
    assert torch.equal(
        epd_video_only.mm_items[0].model_specific_data["video_grid_thw"], video_grid
    )
    assert torch.equal(epd_video_only.mm_items[0].precomputed_embeddings, video_emb)

    ref_pos, ref_delta = glm4v_module.MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=torch.tensor(ordinary_video_ids, dtype=torch.long).unsqueeze(0),
        hf_config=processor.hf_config,
        image_grid_thw=None,
        video_grid_thw=video_grid,
        attention_mask=None,
    )
    assert torch.equal(epd_video_only.mrope_positions, ref_pos.squeeze(1))
    assert torch.equal(epd_video_only.mrope_position_delta, ref_delta)
    # Each 2x2 frame takes 4 sequence tokens but advances max position by 2 -> delta = -4.
    assert epd_video_only.mrope_position_delta.item() == -4

    # Mixed image + video with GLM-5.3-Flash timestamp style ("0.0 seconds").
    class _FakeGlm5NextHFProcessor:
        def replace_frame_token_id(self, timestamp_sec, num_image_tokens=1):
            return f"<|begin_of_image|>{'<|image|>' * num_image_tokens}<|end_of_image|>{timestamp_sec:.1f} seconds"

    processor._processor = _FakeGlm5NextHFProcessor()
    img_grid = torch.tensor([[1, 4, 6]], dtype=torch.long)
    img_emb = torch.zeros(6, 4)
    epd_mixed = processor.get_validated_mm_data(
        [5, 97, 99, 96, 6, 101, 100, 102, 7],
        {Modality.IMAGE: img_emb, Modality.VIDEO: video_emb},
        img_grid_thw=img_grid,
        video_grid_thw=video_grid,
        video_timestamps=[[0.0, 1.0]],
    )
    ordinary_mixed_ids = (
        [5, 97]
        + [99] * 6
        + [96, 6, 101, 97]
        + [99] * 4
        + [96, 60, 61, 97]
        + [99] * 4
        + [96, 62, 63, 102, 7]
    )
    assert epd_mixed.input_ids == ordinary_mixed_ids
    assert len(epd_mixed.mm_items) == 2
    assert epd_mixed.mm_items[0].modality == Modality.IMAGE
    assert epd_mixed.mm_items[1].modality == Modality.VIDEO
    assert epd_mixed.mm_items[1].offsets == [(12, 15), (20, 23)]
    ref_mixed_pos, ref_mixed_delta = glm4v_module.MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=torch.tensor(ordinary_mixed_ids, dtype=torch.long).unsqueeze(0),
        hf_config=processor.hf_config,
        image_grid_thw=img_grid,
        video_grid_thw=video_grid,
        attention_mask=None,
    )
    assert torch.equal(epd_mixed.mrope_positions, ref_mixed_pos.squeeze(1))
    assert torch.equal(epd_mixed.mrope_position_delta, ref_mixed_delta)

    # second_per_grid_ts fallback when video_timestamps is omitted.
    epd_spg = processor.get_validated_mm_data(
        [5, 101, 100, 102, 7],
        {Modality.VIDEO: video_emb},
        video_grid_thw=video_grid,
        second_per_grid_ts=[torch.tensor(1.0)],
    )
    assert epd_spg.input_ids == (
        [5, 101, 97] + [99] * 4 + [96, 60, 61, 97] + [99] * 4 + [96, 62, 63, 102, 7]
    )
    assert len(epd_spg.mm_items) == 1
    assert epd_spg.mm_items[0].offsets == [(3, 6), (11, 14)]


def test_glm4v_prefers_tokenized_epd_input_only():
    assert Glm4vImageProcessor.prefer_tokenized_input is False
    assert Glm4vImageProcessor.prefer_tokenized_epd_input is True


def test_glm4v_epd_two_videos_missing_first_timestamps_does_not_shift_second_clip():
    from sglang.srt.disaggregation.encoder.receiver import (
        EmbeddingData,
        MultiModalEmbeddingData,
    )

    ts_token_map = {
        "5.0 seconds": [70, 71],
        "6.0 seconds": [72, 73],
    }

    class _FakeTokenizer:
        def encode(self, text, add_special_tokens=True):
            return list(ts_token_map[text])

    class _FakeGlm5NextHFProcessor:
        def replace_frame_token_id(self, timestamp_sec, num_image_tokens=1):
            return (
                f"<|begin_of_image|>{'<|image|>' * num_image_tokens}"
                f"<|end_of_image|>{timestamp_sec:.1f} seconds"
            )

    processor = _processor()
    processor.IM_START_TOKEN_ID = 97
    processor.IM_END_TOKEN_ID = 96
    processor.VIDEO_TOKEN_ID = 100
    processor._tokenizer = _FakeTokenizer()
    processor._processor = _FakeGlm5NextHFProcessor()
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        rope_scaling={"mrope_section": [8, 12, 12]},
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    part0 = EmbeddingData(
        req_id="rollout",
        num_parts=2,
        part_idx=0,
        grid_dim=torch.tensor([[2, 4, 4]], dtype=torch.long),
        modality=Modality.VIDEO,
        embedding=torch.ones(8, 4),
    )
    part1 = EmbeddingData(
        req_id="rollout",
        num_parts=2,
        part_idx=1,
        grid_dim=torch.tensor([[2, 4, 4]], dtype=torch.long),
        modality=Modality.VIDEO,
        embedding=torch.full((8, 4), 2.0),
        video_timestamps=[[5.0, 6.0]],
    )
    agg = MultiModalEmbeddingData.from_embedding_data(part0, model_type="glm4v")
    agg.add(part1)

    output = processor.get_validated_mm_data(
        [5, 101, 100, 102, 6, 101, 100, 102, 7],
        agg.get_embedding(is_concat=True),
        **agg.get_mm_extra_meta(),
    )

    expected_ids = (
        # First clip: no timestamp tokens after IM_END (96)
        [5, 101, 97]
        + [99] * 4
        + [96, 97]
        + [99] * 4
        + [96, 102, 6]
        # Second clip: preserves its own 5.0s / 6.0s timestamp tokens
        + [101, 97]
        + [99] * 4
        + [96, 70, 71, 97]
        + [99] * 4
        + [96, 72, 73, 102, 7]
    )
    assert output.input_ids == expected_ids
    assert len(output.mm_items) == 2
    assert torch.equal(output.mm_items[0].precomputed_embeddings, torch.ones(8, 4))
    assert torch.equal(
        output.mm_items[1].precomputed_embeddings, torch.full((8, 4), 2.0)
    )


@pytest.mark.parametrize(
    "hf_config, expected",
    [
        (SimpleNamespace(rope_scaling={"mrope_section": [8, 12, 12]}), True),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(rope_scaling={"mrope_section": [8, 12, 12]})
            ),
            True,
        ),
        (SimpleNamespace(rope_parameters={"mrope_section": [8, 12, 12]}), True),
        (
            SimpleNamespace(
                rope_parameters={}, rope_scaling={"mrope_section": [8, 12, 12]}
            ),
            True,
        ),
        (SimpleNamespace(rope_parameters={"mrope_section": None}), True),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(rope_parameters={"mrope_section": None})
            ),
            True,
        ),
        (SimpleNamespace(rope_scaling=None, rope_parameters=None), False),
        (SimpleNamespace(rope_scaling={"rope_type": "default"}), False),
        (
            SimpleNamespace(
                text_config=SimpleNamespace(
                    rope_parameters={"rope_theta": 10000},
                    rope_scaling={"mrope_section": [8, 12, 12]},
                )
            ),
            False,
        ),
    ],
)
def test_glm4v_uses_mrope_detects_v4_and_v5_configs(hf_config, expected):
    assert _glm4v_uses_mrope(hf_config) is expected


class _AsyncGlm4vProcessorStub:
    IMAGE_TOKEN = "<|image|>"
    compute_mrope_positions = Glm4vImageProcessor.compute_mrope_positions
    process_mm_data_async = Glm4vImageProcessor.process_mm_data_async

    def __init__(self, hf_config):
        self.hf_config = hf_config
        self._processor = SimpleNamespace(video_processor=None)
        self.video_config = {}
        self.mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)

    async def load_mm_data(self, **kwargs):
        return SimpleNamespace(images=[], videos=[])

    async def process_and_combine_mm_data_async(self, base_output, mm_tokens, **kwargs):
        return [], torch.tensor([[1, 99, 2]], dtype=torch.long), SimpleNamespace()


def _make_async_processor(hf_config):
    return _AsyncGlm4vProcessorStub(hf_config)


def test_glm4v_skips_mrope_computation_when_disabled(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("get_rope_index_glm4v should not be called without mRoPE")

    monkeypatch.setattr(
        glm4v_module.MRotaryEmbedding, "get_rope_index_glm4v", staticmethod(_fail)
    )

    processor = _make_async_processor(
        SimpleNamespace(rope_scaling=None, rope_parameters=None)
    )
    assert processor.compute_mrope_positions([1, 99, 2], []) == (None, None)

    out = asyncio.run(
        processor.process_mm_data_async(
            image_data=[],
            input_text="hello <|image|>",
            request_obj=SimpleNamespace(video_data=None),
        )
    )
    assert out.input_ids == [1, 99, 2]
    assert out.mrope_positions is None
    assert out.mrope_position_delta is None


def test_glm4v_computes_mrope_positions_when_enabled(monkeypatch):
    calls = []

    def _fake_rope_index(**kwargs):
        calls.append(kwargs)
        return torch.zeros((3, 1, 3), dtype=torch.long), torch.tensor([[0]])

    monkeypatch.setattr(
        glm4v_module.MRotaryEmbedding,
        "get_rope_index_glm4v",
        staticmethod(_fake_rope_index),
    )

    processor = _make_async_processor(
        SimpleNamespace(rope_scaling={"mrope_section": [8, 12, 12]})
    )
    pos, delta = processor.compute_mrope_positions([1, 99, 2], [])
    assert pos.shape == (3, 3)
    assert delta.shape == (1, 1)

    out = asyncio.run(
        processor.process_mm_data_async(
            image_data=[],
            input_text="hello <|image|>",
            request_obj=SimpleNamespace(video_data=None),
        )
    )
    assert len(calls) == 2
    assert out.mrope_positions.shape == (3, 3)
    assert out.mrope_position_delta.shape == (1, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

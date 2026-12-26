import asyncio
import itertools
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
from sglang.srt.multimodal.mrope_rope_index import (
    _glm4v_uses_mrope,
    get_rope_index_glm4v,
)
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


def test_glm4v_build_input_ids_mixed_modalities_and_boundaries():
    processor = _processor()
    processor.hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=2)
    )
    processor.VIDEO_TOKEN_ID = 100
    processor.audio_token_id = 103

    # Empty, single-token, and index-0 placeholder prompts.
    assert processor.build_input_ids([]) == ([], [], [])
    assert processor.build_input_ids([99]) == ([99], [], [])
    assert processor.build_input_ids([99, 1, 2]) == ([99, 1, 2], [], [])

    # Mixed video, audio, and image placeholders out of scan order.
    prompt = [1, 10, 100, 11, 2, 12, 103, 13, 3, 14, 99, 15, 4]
    input_ids, offsets, modality_list = processor.build_input_ids(
        prompt,
        img_grid_thw=torch.tensor([[1, 4, 4]]),
        video_grid_thw=torch.tensor([[1, 2, 4]]),
        audio_seq_lens=torch.tensor([3]),
    )
    assert input_ids == [
        1,
        10,
        100,
        100,
        11,
        2,
        12,
        103,
        103,
        103,
        13,
        3,
        14,
        99,
        99,
        99,
        99,
        15,
        4,
    ]
    assert offsets == [(2, 3), (7, 9), (13, 16)]
    assert modality_list == [Modality.VIDEO, Modality.AUDIO, Modality.IMAGE]

    # Shared token ID precedence: IMAGE > VIDEO > AUDIO.
    processor.IM_TOKEN_ID = 99
    processor.VIDEO_TOKEN_ID = 99
    processor.audio_token_id = 99
    ids_img, off_img, mod_img = processor.build_input_ids(
        [10, 99, 11],
        img_grid_thw=torch.tensor([[1, 2, 4]]),
    )
    assert ids_img == [10, 99, 99, 11]
    assert off_img == [(1, 2)]
    assert mod_img == [Modality.IMAGE]

    processor.IM_TOKEN_ID = None
    ids_vid, off_vid, mod_vid = processor.build_input_ids(
        [10, 99, 11],
        video_grid_thw=torch.tensor([[1, 2, 4]]),
    )
    assert ids_vid == [10, 99, 99, 11]
    assert off_vid == [(1, 2)]
    assert mod_vid == [Modality.VIDEO]

    # Adjacent media tokens violate cur_idx <= mm_start_idx.
    processor.IM_TOKEN_ID = 99
    processor.VIDEO_TOKEN_ID = 100
    processor.audio_token_id = None
    with pytest.raises(AssertionError):
        processor.build_input_ids(
            [10, 99, 99, 11],
            img_grid_thw=torch.tensor([[1, 2, 2], [1, 2, 2]]),
        )


def _reference_get_rope_index_glm4v(
    input_ids,
    hf_config,
    image_grid_thw,
    video_grid_thw,
    attention_mask=None,
):
    image_token_id = hf_config.image_token_id
    video_start_token_id = hf_config.video_start_token_id
    video_end_token_id = hf_config.video_end_token_id
    spatial_merge_size = hf_config.vision_config.spatial_merge_size

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    attention_mask = attention_mask.to(input_ids.device)
    position_ids = torch.ones(
        3,
        input_ids.shape[0],
        input_ids.shape[1],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    mrope_position_deltas = []
    image_index, video_index, video_group_index = 0, 0, 0

    for i, ids in enumerate(input_ids):
        curr_mask = attention_mask[i]
        ids_masked = ids[curr_mask == 1]
        input_tokens = ids_masked.tolist()
        input_token_type = [""] * len(input_tokens)
        video_check_flg = False
        for j, token in enumerate(input_tokens):
            if token == video_start_token_id:
                video_check_flg = True
            elif token == video_end_token_id:
                video_check_flg = False

            if token == image_token_id and not video_check_flg:
                input_token_type[j] = "image"
            elif token == image_token_id and video_check_flg:
                input_token_type[j] = "video"
            else:
                input_token_type[j] = "text"

        input_type_group = []
        for key, group in itertools.groupby(
            enumerate(input_token_type), lambda x: x[1]
        ):
            group = list(group)
            input_type_group.append((key, group[0][0], group[-1][0] + 1))

        llm_pos_ids_list = []
        video_frame_num = 1
        for modality_type, start_idx, end_idx in input_type_group:
            st_idx = llm_pos_ids_list[-1].max().item() + 1 if llm_pos_ids_list else 0
            if modality_type == "image":
                t, h, w = (
                    int(image_grid_thw[image_index][0]),
                    int(image_grid_thw[image_index][1]),
                    int(image_grid_thw[image_index][2]),
                )
                llm_grid_t = t
                llm_grid_h = h // spatial_merge_size
                llm_grid_w = w // spatial_merge_size
                t_index = (
                    torch.arange(llm_grid_t, device=position_ids.device)
                    .view(-1, 1)
                    .expand(llm_grid_t, llm_grid_h * llm_grid_w)
                    .reshape(-1)
                )
                h_index = (
                    torch.arange(llm_grid_h, device=position_ids.device)
                    .view(1, -1, 1)
                    .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                    .reshape(-1)
                )
                w_index = (
                    torch.arange(llm_grid_w, device=position_ids.device)
                    .view(1, 1, -1)
                    .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                    .reshape(-1)
                )
                llm_pos_ids_list.append(
                    torch.stack([t_index, h_index, w_index]) + st_idx
                )
                image_index += 1
                video_frame_num = 1
            elif modality_type == "video":
                t = video_frame_num
                llm_grid_h = int(video_grid_thw[video_index][1]) // spatial_merge_size
                llm_grid_w = int(video_grid_thw[video_index][2]) // spatial_merge_size
                for t_idx in range(t):
                    t_index = (
                        torch.tensor(t_idx, device=position_ids.device)
                        .view(-1, 1)
                        .expand(1, llm_grid_h * llm_grid_w)
                        .reshape(-1)
                    )
                    h_index = (
                        torch.arange(llm_grid_h, device=position_ids.device)
                        .view(1, -1, 1)
                        .expand(1, llm_grid_h, llm_grid_w)
                        .reshape(-1)
                    )
                    w_index = (
                        torch.arange(llm_grid_w, device=position_ids.device)
                        .view(1, 1, -1)
                        .expand(1, llm_grid_h, llm_grid_w)
                        .reshape(-1)
                    )
                    llm_pos_ids_list.append(
                        torch.stack([t_index, h_index, w_index]) + st_idx
                    )
                video_group_index += 1
                if video_group_index >= video_grid_thw[video_index][0]:
                    video_index += 1
                    video_group_index = 0
                video_frame_num += 1
            else:
                text_len = end_idx - start_idx
                text_pos = (
                    torch.arange(text_len, device=position_ids.device)
                    .view(1, -1)
                    .expand(3, text_len)
                    + st_idx
                )
                llm_pos_ids_list.append(text_pos)
                video_frame_num = 1

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        position_ids[..., i, curr_mask == 1] = llm_positions.to(position_ids.device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(input_ids[i]))

    mrope_position_deltas = torch.tensor(
        mrope_position_deltas, device=input_ids.device
    ).unsqueeze(1)
    return position_ids, mrope_position_deltas


def test_get_rope_index_glm4v_matches_reference_for_mixed_images_videos_and_masks():
    hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    # Batch with left-padded row 0 and right-padded row 1, mixing images and multi-frame videos.
    row0 = (
        [0, 0] + [1, 2] + [99] * 6 + [3, 101, 4] + [99] * 4 + [5] + [99] * 4 + [102, 6]
    )
    mask0 = [0, 0] + [1] * 22
    row1 = (
        [101, 7]
        + [99] * 2
        + [8]
        + [99] * 2
        + [102, 9, 10]
        + [99] * 2
        + [11, 12, 13, 14, 15, 16, 17, 18, 19]
        + [0, 0, 0]
    )
    mask1 = [1] * 21 + [0, 0, 0]
    input_ids = torch.tensor([row0, row1], dtype=torch.long)
    attention_mask = torch.tensor([mask0, mask1], dtype=torch.long)
    image_grid_thw = torch.tensor([[1, 4, 6], [1, 2, 4]], dtype=torch.long)
    video_grid_thw = torch.tensor([[2, 4, 4], [2, 2, 4]], dtype=torch.long)

    pos, delta = get_rope_index_glm4v(
        input_ids=input_ids,
        hf_config=hf_config,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    ref_pos, ref_delta = _reference_get_rope_index_glm4v(
        input_ids=input_ids,
        hf_config=hf_config,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    assert torch.equal(pos, ref_pos)
    assert torch.equal(delta, ref_delta)

    # Unmasked (attention_mask=None) matches reference.
    unmasked_ids = torch.tensor(
        [[1] + [99] * 6 + [2, 101, 3] + [99] * 4 + [4] + [99] * 4 + [102, 5]],
        dtype=torch.long,
    )
    unmasked_img = torch.tensor([[1, 4, 6]], dtype=torch.long)
    unmasked_vid = torch.tensor([[2, 4, 4]], dtype=torch.long)
    pos_none, delta_none = get_rope_index_glm4v(
        input_ids=unmasked_ids,
        hf_config=hf_config,
        image_grid_thw=unmasked_img,
        video_grid_thw=unmasked_vid,
        attention_mask=None,
    )
    ref_pos_none, ref_delta_none = _reference_get_rope_index_glm4v(
        input_ids=unmasked_ids,
        hf_config=hf_config,
        image_grid_thw=unmasked_img,
        video_grid_thw=unmasked_vid,
        attention_mask=None,
    )
    assert torch.equal(pos_none, ref_pos_none)
    assert torch.equal(delta_none, ref_delta_none)

    # Single-token edge cases (text-only token and single-token image).
    single_text = torch.tensor([[42]], dtype=torch.long)
    pos_st, delta_st = get_rope_index_glm4v(
        input_ids=single_text,
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=None,
    )
    ref_pos_st, ref_delta_st = _reference_get_rope_index_glm4v(
        input_ids=single_text,
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=None,
    )
    assert torch.equal(pos_st, ref_pos_st)
    assert torch.equal(delta_st, ref_delta_st)

    single_img = torch.tensor([[99]], dtype=torch.long)
    pos_si, delta_si = get_rope_index_glm4v(
        input_ids=single_img,
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=None,
    )
    ref_pos_si, ref_delta_si = _reference_get_rope_index_glm4v(
        input_ids=single_img,
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=None,
    )
    assert torch.equal(pos_si, ref_pos_si)
    assert torch.equal(delta_si, ref_delta_si)

    # All-masked row edge case.
    all_masked_ids = torch.tensor([[1, 99, 99, 2], [3, 99, 99, 4]], dtype=torch.long)
    all_masked_mask = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.long)
    pos_am, delta_am = get_rope_index_glm4v(
        input_ids=all_masked_ids,
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 4]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=all_masked_mask,
    )
    assert torch.equal(pos_am[:, 0, :], torch.ones((3, 4), dtype=torch.long))
    assert delta_am[0, 0].item() == 1 - 4
    ref_pos_row1, ref_delta_row1 = _reference_get_rope_index_glm4v(
        input_ids=all_masked_ids[1:2],
        hf_config=hf_config,
        image_grid_thw=torch.tensor([[1, 2, 4]], dtype=torch.long),
        video_grid_thw=None,
        attention_mask=all_masked_mask[1:2],
    )
    assert torch.equal(pos_am[:, 1:2, :], ref_pos_row1)
    assert torch.equal(delta_am[1:2], ref_delta_row1)

    # Stray video_end, nested video_start, and unclosed trailing video_start.
    marker_ids = torch.tensor(
        [[102, 1, 101, 2, 101, 99, 99, 102, 3, 99, 99, 4, 101, 99, 99, 5]],
        dtype=torch.long,
    )
    marker_img = torch.tensor([[1, 2, 4]], dtype=torch.long)
    marker_vid = torch.tensor([[1, 2, 4], [1, 2, 4]], dtype=torch.long)
    pos_mk, delta_mk = get_rope_index_glm4v(
        input_ids=marker_ids,
        hf_config=hf_config,
        image_grid_thw=marker_img,
        video_grid_thw=marker_vid,
        attention_mask=None,
    )
    ref_pos_mk, ref_delta_mk = _reference_get_rope_index_glm4v(
        input_ids=marker_ids,
        hf_config=hf_config,
        image_grid_thw=marker_img,
        video_grid_thw=marker_vid,
        attention_mask=None,
    )
    assert torch.equal(pos_mk, ref_pos_mk)
    assert torch.equal(delta_mk, ref_delta_mk)

    # Degenerate config where video_end_token_id == video_start_token_id.
    same_marker_cfg = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=101,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    same_marker_ids = torch.tensor([[1, 101, 99, 99, 101, 99, 99, 2]], dtype=torch.long)
    same_marker_vid = torch.tensor([[2, 2, 4]], dtype=torch.long)
    pos_sm, delta_sm = get_rope_index_glm4v(
        input_ids=same_marker_ids,
        hf_config=same_marker_cfg,
        image_grid_thw=None,
        video_grid_thw=same_marker_vid,
        attention_mask=None,
    )
    ref_pos_sm, ref_delta_sm = _reference_get_rope_index_glm4v(
        input_ids=same_marker_ids,
        hf_config=same_marker_cfg,
        image_grid_thw=None,
        video_grid_thw=same_marker_vid,
        attention_mask=None,
    )
    assert torch.equal(pos_sm, ref_pos_sm)
    assert torch.equal(delta_sm, ref_delta_sm)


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

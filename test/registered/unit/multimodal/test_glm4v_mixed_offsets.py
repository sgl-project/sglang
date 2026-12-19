import asyncio
import pickle
import threading
from array import array
from concurrent.futures import Future
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BatchFeature
from transformers import Glm4vImageProcessor as HfGlm4vImageProcessor
from transformers import Glm4vProcessor, Glm4vVideoProcessor, PreTrainedTokenizerFast

from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers import io_struct, mm_utils, req_types
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import estimate_shm_bytes
from sglang.srt.multimodal.media_budget import MediaThreadPool
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _glm4v_uses_mrope,
    _merge_glm_video_configs,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
)
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session, SessionController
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


_NS, _I, _V = SimpleNamespace, Modality.IMAGE, Modality.VIDEO
_ITEM = req_types.MultimodalDataItem
_MM_IN, _MM_OUT = req_types.MultimodalInputs, req_types.MultimodalProcessorOutput


@pytest.fixture(autouse=True)
def _default_glm5_next_split_env(monkeypatch):
    monkeypatch.delenv("SGLANG_GLM5_NEXT_VISION_MAX_PATCHES", raising=False)
    monkeypatch.delenv("SGLANG_VLM_CACHE_SIZE_MB", raising=False)


def _glm5_next_processor(pixel_dtype=None, out_hidden_size=1 << 26):
    proc, vc = _processor(), _NS(spatial_merge_size=2, out_hidden_size=out_hidden_size)
    cfg = _NS(
        **dict(model_type="glm5_next", image_token_id=99, video_start_token_id=101),
        video_end_token_id=102,
        rope_scaling={"mrope_section": [8, 12, 12]},
        vision_config=vc,
    )
    proc.hf_config, proc.processor_fingerprint = cfg, "sha256:" + "12" * 32
    proc.mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    proc._processor, proc._tokenizer, proc.mm_processor_executor = _NS(), None, None
    proc.video_config, proc._pixel_values_dtype = {}, pixel_dtype
    proc.precompute_hash_before_cpu_transfer = False
    proc._feature_transport = _NS(prepare_mm_items_for_transport=lambda items: items)
    proc.ATTR_NAME_TO_MODALITY = dict(image_grid_thw=_I, pixel_values=_I) | dict(
        video_grid_thw=_V, pixel_values_videos=_V
    )
    proc.FEATURE_NAMES = ["pixel_values", "pixel_values_videos"]
    return proc


def _glm5_next_hf_fixture(proc, media):
    ids, frames, grids, offsets = [1], [], {_I: [], _V: []}, {_I: [], _V: []}

    def add_span(mod, n_toks):
        s = len(ids)
        ids.extend([99] * n_toks)
        offsets[mod].append((s, len(ids) - 1))

    for mod, t, h, w, n_frames in media:
        grids[mod].append((t, h, w))
        if mod == _V:
            frames.append(torch.zeros((n_frames, 2, 2, 3), dtype=torch.uint8))
            ids.append(101)
            for idx in range(t):
                ids.extend([11] * (idx + 1))  # Non-uniform timestamp lengths.
                add_span(mod, h * w // 4)
            ids.append(102)
        else:
            ids.append(103)
            add_span(mod, t * h * w // 4)
            ids.append(104)
        ids.append(12)

    ret = BatchFeature({"input_ids": torch.tensor([ids])})
    ret["attention_mask"] = torch.ones_like(ret.input_ids)
    for mod, field in ((_I, "pixel_values"), (_V, "pixel_values_videos")):
        if grids[mod]:
            grid_t = torch.tensor(grids[mod], dtype=torch.int32)
            ret[f"{mod.name.lower()}_grid_thw"] = grid_t
            rows = sum(t * h * w for t, h, w in grids[mod])
            ret[field] = torch.arange(rows * 3, dtype=torch.float32).reshape(rows, 3)
    images = [object() for _ in grids[_I]]
    mm_out = BaseMultiModalProcessorOutput("prompt", images=images, videos=frames)
    proc.load_mm_data = AsyncMock(return_value=mm_out)
    proc._encode_image_prompt = Mock(return_value=ids)
    proc.process_mm_data = Mock(return_value=ret)
    req = _NS(video_data=["fixture"] * len(frames))
    with MediaThreadPool(max_workers=1) as proc.io_executor:
        out = asyncio.run(proc.process_mm_data_async(images, "prompt", req))
    return out, ret, offsets


def _rope(proc, input_ids, ret, mask=None):
    return MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=input_ids,
        hf_config=proc.hf_config,
        image_grid_thw=ret.get("image_grid_thw"),
        video_grid_thw=ret.get("video_grid_thw"),
        attention_mask=mask,
    )


def _item(modality, **kw):
    return req_types.MultimodalDataItem(modality=modality, **kw)


def _split_video(n, h=2, w=2, pixel_dtype=None):
    proc, toks = _glm5_next_processor(pixel_dtype=pixel_dtype), h * w // 4
    src = torch.arange(n * h * w * 3, dtype=torch.float32).reshape(n * h * w, 3)
    offs = [((toks + 1) * i + 1, (toks + 1) * i + toks) for i in range(n)]
    grid = {"video_grid_thw": torch.tensor([[n, h, w]])}
    parent = _item(_V, feature=src, offsets=offs, model_specific_data=grid)
    return proc._postprocess_mm_items_before_transport([parent], images=[]), src


def _tok_req(items):
    return io_struct.TokenizedGenerateReqInput(
        **dict(input_text="", input_ids=array("q", [1]), input_embeds=None),
        **dict(mm_inputs=_MM_OUT(mm_items=items), token_type_ids=None),
        **dict(sampling_params=SamplingParams(), return_logprob=False),
        **dict(logprob_start_len=0, top_logprobs_num=0, token_ids_logprob=None),
        stream=False,
    )


@pytest.mark.parametrize(
    "media",
    [
        [(_V, 1, 2, 4, 1)],  # One temporal patch from a one-frame clip.
        [(_V, 3, 4, 2, 6)],
        [(_V, 2, 2, 4, 4), (_I, 1, 2, 2, 0), (_V, 3, 4, 4, 6), (_I, 1, 4, 2, 0)],
        [(_I, 1, 2, 2, 0), (_I, 1, 2, 4, 0)],
    ],
)
def test_glm5_next_video_items_and_mrope_match_hf_layout(media):
    proc = _glm5_next_processor()
    out, ret, offs = _glm5_next_hf_fixture(proc, media)
    assert out.input_ids == ret.input_ids[0].tolist()
    imgs = [i for i in out.mm_items if i.is_image()]
    vids = [i for i in out.mm_items if i.is_video()]
    assert [i.offsets for i in imgs] == [[o] for o in offs[_I]]
    assert [i.offsets for i in vids] == [[o] for o in offs[_V]]
    if imgs:
        assert torch.equal(torch.cat([i.feature for i in imgs]), ret.pixel_values)
        ig = torch.cat([i.image_grid_thw for i in imgs])
        assert torch.equal(ig, ret.image_grid_thw)
    if vids:
        vgrid = ret.video_grid_thw.tolist()
        exp_grids = [[1, h, w] for t, h, w in vgrid for _ in range(t)]
        assert [i.video_grid_thw[0].tolist() for i in vids] == exp_grids
        assert all(i.video_grid_thw.dtype == ret.video_grid_thw.dtype for i in vids)
        vcat = torch.cat([i.feature for i in vids])
        assert torch.equal(vcat, ret.pixel_values_videos)
        assert [len(i.feature) for i in vids] == [h * w for _, h, w in exp_grids]
        labels = [f"video-{idx}" for idx in range(len(vgrid))]
        attach_mm_routing_labels(out.mm_items, {"video": labels})
        exp_lbls = [lbl for lbl, (t, _, _) in zip(labels, vgrid) for _ in range(t)]
        assert [i.routing_label for i in vids] == exp_lbls
    n_img = sum(e - s + 1 for s, e in offs[_I])
    n_vid = sum(e - s + 1 for s, e in offs[_V])
    counts = _MM_IN.from_processor_output(out).compute_mm_token_counts()
    assert counts == (n_img, 0, n_vid)

    expected, delta = _rope(proc, ret.input_ids, ret, ret.attention_mask)
    assert torch.equal(out.mrope_positions, expected.squeeze(1))
    assert torch.equal(out.mrope_position_delta, delta)
    # Reversed items check prompt ordering; legacy model_type="glm4v" stays identical.
    pos, d = proc.compute_mrope_positions(out.input_ids, out.mm_items[::-1])
    assert torch.equal(pos, out.mrope_positions) and torch.equal(d, delta)
    proc.hf_config.model_type = "glm4v"
    legacy, _, _ = _glm5_next_hf_fixture(proc, media)
    pos, d = proc.compute_mrope_positions(legacy.input_ids, legacy.mm_items)
    assert torch.equal(pos, out.mrope_positions) and torch.equal(d, delta)


def test_scheduler_mrope_recompute_uses_unpadded_or_expanded_padded_ids():
    proc = _glm5_next_processor()
    out, ret, _ = _glm5_next_hf_fixture(proc, [(_V, 2, 2, 4, 4)])
    pfx, orig = array("q", [55, 56, 57]), array("q", out.input_ids)
    ids_pfx, mm = pfx + orig, _MM_IN.from_processor_output(out)
    mm.mrope_positions = mm.mrope_position_delta = None
    padded = pfx + mm_utils.pad_mm_tokens(orig, mm)
    SessionController.adjust_mm_offsets(len(pfx), mm, padded)
    req = _NS(
        origin_input_ids=padded, origin_input_ids_unpadded=ids_pfx, multimodal_inputs=mm
    )
    assert req.origin_input_ids != req.origin_input_ids_unpadded
    assert len(req.origin_input_ids) == len(req.origin_input_ids_unpadded)
    Scheduler._maybe_compute_mrope_positions(_NS(_mm_processor=proc), req)
    expected, delta = _rope(proc, torch.tensor([list(ids_pfx)]), ret)
    assert torch.equal(mm.mrope_positions, expected.squeeze(1))
    assert torch.equal(mm.mrope_position_delta, delta)

    # Expanded padding must pass padded IDs to compute_mrope_positions.
    pad_ids, unpad_ids = array("q", [1, 1001, 1002, 2]), array("q", [1, 99, 2])
    pos = torch.arange(len(pad_ids)).expand(3, -1)
    d = torch.zeros(1, 1, dtype=torch.long)
    mproc = Mock(compute_mrope_positions=Mock(return_value=(pos, d)))
    emm = _NS(mm_items=[object()], mrope_positions=None)
    ereq = _NS(origin_input_ids=pad_ids, origin_input_ids_unpadded=unpad_ids)
    ereq.multimodal_inputs = emm
    Scheduler._maybe_compute_mrope_positions(_NS(_mm_processor=mproc), ereq)
    mproc.compute_mrope_positions.assert_called_once_with(pad_ids, emm.mm_items)
    assert emm.mrope_positions is pos and emm.mrope_position_delta is d


def _raw_video(**overrides):
    grid = {"video_grid_thw": torch.tensor([[2, 2, 4]])}
    feat = torch.arange(48).reshape(16, 3)
    base = dict(modality=_V, feature=feat, offsets=[(1, 2), (5, 6)])
    return _ITEM(**(base | {"model_specific_data": grid} | overrides))


def test_glm5_next_unproven_layout_and_slice_identity():
    proc = _glm5_next_processor()

    def split(item):
        return proc._postprocess_mm_items_before_transport([item], images=[])

    sharded = {"video_grid_thw": torch.tensor([[2, 2, 4]]), "dp_decode_sharded": True}
    fmt = MultimodalInputFormat
    unproven = [
        *[dict(offsets=o) for o in ([(1, 2)], [(1, 2), (5, 7)], [(1, 2), (2, 3)])],
        dict(feature=torch.zeros(15, 3)),
        dict(format=fmt.PRECOMPUTED_EMBEDDING),
        dict(format=fmt.PROCESSOR_OUTPUT),
        dict(feature=None, precomputed_embeddings=torch.zeros(4, 3)),
        dict(model_specific_data=sharded),
    ]
    for overrides in unproven:
        parent = _raw_video(**overrides)
        exp_offsets, exp_emb = list(parent.offsets), parent.precomputed_embeddings
        (item,) = split(parent)
        assert item is parent and item.offsets == exp_offsets
        assert item.precomputed_embeddings is exp_emb

    parent = _raw_video()
    old_key, slices = parent.cache_key, split(parent)
    assert all((i.identity, i.hash, i.pad_values) == (None, None, None) for i in slices)
    assert all(i.processor_fingerprint == proc.processor_fingerprint for i in slices)
    assert slices[0].model_specific_data is not slices[1].model_specific_data
    base = [i.cache_key for i in slices]
    assert old_key not in base and base == [i.cache_key for i in split(_raw_video())]
    pixels = parent.feature.clone()
    pixels[0, 0] += 1
    changed = [i.cache_key for i in split(_raw_video(feature=pixels))]
    assert changed[0] != base[0] and changed[1] == base[1]
    t_grid = {"video_grid_thw": torch.tensor([[2, 4, 2]])}
    turned = split(_raw_video(model_specific_data=t_grid))
    assert all(i.cache_key != k for i, k in zip(turned, base))
    proc.processor_fingerprint = "sha256:" + "34" * 32
    assert all(i.cache_key != k for i, k in zip(split(_raw_video()), base))


@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("pixel_dtype", [None, torch.bfloat16])
def test_glm5_next_split_video_uses_one_shm_segment_and_reconstructs_views(
    monkeypatch, pickle_ipc, pixel_dtype
):
    slices, src = _split_video(1024, 2, 2, pixel_dtype=pixel_dtype)
    exp = src.to(pixel_dtype) if pixel_dtype is not None else src
    assert len(slices) == 1024
    req = _tok_req(slices)
    monkeypatch.setattr(mm_utils, "_get_is_default_transport", lambda: False)
    monkeypatch.setattr(mm_utils, "get_serving", lambda: _NS(skip_tokenizer_init=False))
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", pickle_ipc)

    handles = []
    try:
        mm_utils.wrap_shm_features(req, pending_handles=handles)
        assert len(handles) == 1 and mm_utils.has_shm_features([req])
        shm_name = handles[0].shm_name
        assert estimate_shm_bytes(req) == exp.numel() * exp.element_size()

        req.wrap_pickle_fields()
        wire = pickle.dumps(req) if pickle_ipc else io_struct.msgpack_encode(req)
        opens, real_shm = [0], shared_memory.SharedMemory

        def counted_shm(*a, **kw):
            opens[0] += 1
            return real_shm(*a, **kw)

        monkeypatch.setattr(mm_utils.shared_memory, "SharedMemory", counted_shm)
        recv = pickle.loads(wire) if pickle_ipc else io_struct.msgpack_decode(wire)
        recv.unwrap_pickle_fields()
        assert opens[0] == 1 and mm_utils.has_shm_features([recv])

        mm_utils.unwrap_shm_features(recv)
        restored = [i.feature for i in recv.mm_inputs.mm_items]
        assert len(restored) == 1024
        assert all(
            isinstance(t, torch.Tensor) and t.dtype == exp.dtype for t in restored
        )
        assert torch.equal(torch.cat(restored, dim=0), exp)
        with pytest.raises(FileNotFoundError):
            real_shm(name=shm_name)
    finally:
        for h in handles:
            h.close_and_unlink()


def test_pp_relay_and_tp_broadcast_avoid_shared_storage_amplification(monkeypatch):
    # PP relay compacts unhashed shared-storage slices while keeping stage-0 intact.
    pp_slices, pp_src = _split_video(16, 16, 16)
    assert len(pp_slices) == 16 and all(i.hash is None for i in pp_slices)
    (relayed,) = mm_utils.strip_mm_features_for_pp_relay([_tok_req(pp_slices)])
    wire = pickle.dumps(relayed, -1)
    assert len(wire) < pp_src.numel() * pp_src.element_size() * 2 + 16384
    recv = pickle.loads(wire)
    cat_pp = torch.cat([i.feature for i in recv.mm_inputs.mm_items], dim=0)
    assert torch.equal(cat_pp, pp_src)
    p0_ptr = pp_slices[0].feature.untyped_storage().data_ptr()
    assert p0_ptr == pp_src.untyped_storage().data_ptr()

    # TP broadcast strips locally-unwrapped CPU slices and compacts fallback linearly.
    s0, src = _split_video(64, 8, 16)
    s1, _ = _split_video(64, 8, 16)
    wires = []

    def fake_bcast(obj_list, src, group):
        if obj_list[0] is not None:
            wires.append(pickle.dumps(obj_list[0], -1))
        else:
            obj_list[0] = pickle.loads(wires[-1])

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", fake_bcast)

    def run_rank(rank, items):
        grp = _NS(rank_in_group=rank, first_rank=0)
        cfg = _NS(requires_mm_token_modalities=False)
        sched = _NS(dp_tp_cpu_group=object(), dp_tp_group=grp, model_config=cfg)
        return Scheduler._process_and_broadcast_mm_inputs(
            sched, _MM_OUT(mm_items=items)
        )

    out0, out1 = run_rank(0, s0), run_rank(1, s1)
    nbytes = src.numel() * src.element_size()
    assert len(wires[0]) < nbytes
    for out in (out0, out1):
        assert torch.equal(torch.cat([i.feature for i in out.mm_items]), src)
    assert [i.cache_key for i in out0.mm_items] == [i.cache_key for i in out1.mm_items]
    p0 = [i.padding_values() for i in out0.mm_items]
    assert p0 == [i.padding_values() for i in out1.mm_items]
    compacted = mm_utils.prepare_mm_inputs_for_tp_broadcast(out0)
    assert len(pickle.dumps(compacted, -1)) < nbytes * 2 + 32768


def test_session_cuts_media_rejects_mid_split_video_and_preserves_turn_boundaries():
    def turn_video(spans):
        items = [_item(_V, offsets=[s], routing_group_index=0) for s in spans]
        return _MM_IN(mm_items=items)

    mm1, mm2 = turn_video([(2, 3), (6, 7)]), turn_video([(12, 13), (16, 17)])
    mm1.merge(mm2)
    assert [i.routing_group_index for i in mm1.mm_items] == [0, 0, 1, 1]
    assert [i.routing_group_index for i in mm2.mm_items] == [0, 0]
    assert all(Session._cuts_media(mm1, c) for c in (3, 4, 5, 6, 7, 13, 14, 15, 16, 17))
    assert not any(Session._cuts_media(mm1, c) for c in (2, 8, 10, 12, 18))


def test_glm5_next_split_respects_cache_and_patch_budgets(monkeypatch):
    def run(budget, cache_mb, t=2, out_hidden=4096):
        monkeypatch.setenv("SGLANG_GLM5_NEXT_VISION_MAX_PATCHES", str(budget))
        monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", str(cache_mb))
        proc = _glm5_next_processor(out_hidden_size=out_hidden)
        src = torch.zeros((t * 8, 3), dtype=torch.bfloat16)
        offs = [(3 * i + 1, 3 * i + 2) for i in range(t)]
        item = _item(_V, feature=src, offsets=offs, model_specific_data={"video_grid_thw": torch.tensor([[t, 2, 4]])})
        return item, proc._postprocess_mm_items_before_transport([item], images=[])

    # Fits both one tower pass and embedding cache -> stays whole & ungrouped.
    whole, out = run(budget=16, cache_mb=1)
    assert out == [whole] and whole.routing_group_index is None
    # Exceeds patch budget, cache_mb=0, or positive cache limit -> splits by slice.
    _, by_patch = run(budget=8, cache_mb=1)
    _, by_zero_cache = run(budget=16, cache_mb=0)
    _, by_cache_cap = run(budget=16, cache_mb=1, out_hidden=1 << 20)
    assert len(by_patch) == len(by_zero_cache) == len(by_cache_cap) == 2
    assert all(i.routing_group_index == 0 for i in by_patch + by_zero_cache + by_cache_cap)
    # Patch budget == 0 disables splitting completely (even when cache_mb == 0).
    bypass, out0 = run(budget=0, cache_mb=0, t=2)
    single0, out1 = run(budget=0, cache_mb=0, t=1)
    assert out0 == [bypass] and bypass.routing_group_index is None
    assert out1 == [single0] and single0.routing_group_index is None
    # Request-wide combined budget: two clips that fit individually (16 <= 24)
    # but exceed combined max_patches (32 > 24) both split.
    monkeypatch.setenv("SGLANG_GLM5_NEXT_VISION_MAX_PATCHES", "24")
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "1")
    proc2 = _glm5_next_processor(out_hidden_size=4096)
    g2 = {"video_grid_thw": torch.tensor([[2, 2, 4]])}
    v0 = _item(_V, feature=torch.zeros((16, 3), dtype=torch.bfloat16), offsets=[(1, 2), (4, 5)], model_specific_data=g2)
    v1 = _item(_V, feature=torch.zeros((16, 3), dtype=torch.bfloat16), offsets=[(10, 11), (13, 14)], model_specific_data=g2)
    both_split = proc2._postprocess_mm_items_before_transport([v0, v1], images=[])
    assert len(both_split) == 4 and [i.routing_group_index for i in both_split] == [0, 0, 1, 1]


def test_session_second_video_turn_tracks_rebased_items():
    from sglang.srt.managers.req import Req

    def make_turn(offs, val):
        items = [_item(_V, offsets=[o], feature=torch.full((4, 2), float(val + i)), routing_group_index=0) for i, o in enumerate(offs)]
        return _MM_IN(mm_items=items)

    req = object.__new__(Req)
    req.rid = "r-session-turn"
    req.session, req.multimodal_inputs, req._session_mm_items = object(), None, []
    req.origin_input_ids, req.full_untruncated_fill_ids = array("q"), array("q")
    t1, t2 = make_turn([(1, 2), (4, 5)], 1), make_turn([(10, 11), (13, 14)], 10)
    req._extend_session_image_inputs(t1)
    req._extend_session_image_inputs(t2)
    rebased = req.multimodal_inputs.mm_items[2:]
    assert [i.routing_group_index for i in rebased] == [1, 1] and req._session_mm_items[2:] == rebased
    assert all(s is r and s is not orig for s, r, orig in zip(req._session_mm_items[2:], rebased, t2.mm_items))
    req.release_mm_inputs_on_abort()
    assert all(r.feature is None for r in rebased) and t2.mm_items[0].feature is not None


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

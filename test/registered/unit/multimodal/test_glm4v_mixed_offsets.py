import asyncio
import pickle
from array import array
from multiprocessing import shared_memory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from transformers import BatchFeature

from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers import io_struct, mm_utils
from sglang.srt.managers.io_struct import (
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.mm_utils import pad_mm_tokens
from sglang.srt.managers.req_types import (
    MultimodalDataItem,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.events import attach_mm_routing_labels
from sglang.srt.models.unlimited_ocr_v2_support.async_shm import estimate_shm_bytes
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultiModalProcessorOutput,
    MultimodalSpecialTokens,
)
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _merge_glm_video_configs,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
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


def _glm5_next_processor():
    processor = _processor()
    processor.hf_config = SimpleNamespace(
        model_type="glm5_next",
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    processor.processor_fingerprint = "sha256:" + "12" * 32
    processor.mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    processor._processor = SimpleNamespace()
    processor._tokenizer = None
    processor.mm_processor_executor = None
    processor.video_config = {}
    processor._pixel_values_dtype = None
    processor.precompute_hash_before_cpu_transfer = False
    processor._feature_transport = SimpleNamespace(
        prepare_mm_items_for_transport=lambda items: items
    )
    processor.ATTR_NAME_TO_MODALITY = {
        "image_grid_thw": Modality.IMAGE,
        "pixel_values": Modality.IMAGE,
        "video_grid_thw": Modality.VIDEO,
        "pixel_values_videos": Modality.VIDEO,
    }
    processor.FEATURE_NAMES = ["pixel_values", "pixel_values_videos"]
    return processor


def _glm5_next_hf_fixture(processor, media):
    ids = [1]
    grids = {Modality.IMAGE: [], Modality.VIDEO: []}
    offsets = {Modality.IMAGE: [], Modality.VIDEO: []}
    frames = []
    for modality, t, h, w, num_frames in media:
        grids[modality].append((t, h, w))
        if modality == Modality.VIDEO:
            frames.append(torch.zeros((num_frames, 2, 2, 3), dtype=torch.uint8))
            ids.append(101)
            for index in range(t):
                ids.extend([11] * (index + 1))  # Non-uniform timestamp token lengths.
                start = len(ids)
                ids.extend([99] * (h * w // 4))
                offsets[modality].append((start, len(ids) - 1))
            ids.append(102)
        else:
            ids.append(103)
            start = len(ids)
            ids.extend([99] * (t * h * w // 4))
            offsets[modality].append((start, len(ids) - 1))
            ids.append(104)
        ids.append(12)

    ret = BatchFeature({"input_ids": torch.tensor([ids])})
    ret["attention_mask"] = torch.ones_like(ret.input_ids)
    for modality, feature_field in [
        (Modality.IMAGE, "pixel_values"),
        (Modality.VIDEO, "pixel_values_videos"),
    ]:
        if grids[modality]:
            ret[f"{modality.name.lower()}_grid_thw"] = torch.tensor(
                grids[modality], dtype=torch.int32
            )
            patch_rows = sum(t * h * w for t, h, w in grids[modality])
            ret[feature_field] = torch.arange(
                patch_rows * 3, dtype=torch.float32
            ).reshape(patch_rows, 3)
    images = [object() for _ in grids[Modality.IMAGE]]
    processor.load_mm_data = AsyncMock(
        return_value=BaseMultiModalProcessorOutput(
            input_text="prompt", images=images, videos=frames
        )
    )
    processor.process_mm_data = Mock(return_value=ret)
    request = SimpleNamespace(video_data=["fixture"] * len(frames))
    output = asyncio.run(processor.process_mm_data_async(images, "prompt", request))
    return output, ret, offsets


@pytest.mark.parametrize(
    "media",
    [
        [
            (Modality.VIDEO, 1, 2, 4, 1)
        ],  # HF yields one temporal patch from a one-frame clip.
        [(Modality.VIDEO, 3, 4, 2, 6)],
        [
            (Modality.VIDEO, 2, 2, 4, 4),
            (Modality.IMAGE, 1, 2, 2, 0),
            (Modality.VIDEO, 3, 4, 4, 6),
            (Modality.IMAGE, 1, 4, 2, 0),
        ],
        [(Modality.IMAGE, 1, 2, 2, 0), (Modality.IMAGE, 1, 2, 4, 0)],
    ],
)
def test_glm5_next_video_items_and_mrope_match_hf_layout(media):
    processor = _glm5_next_processor()
    output, ret, offsets = _glm5_next_hf_fixture(processor, media)
    assert output.input_ids == ret.input_ids[0].tolist()
    images = [item for item in output.mm_items if item.is_image()]
    videos = [item for item in output.mm_items if item.is_video()]
    assert [item.offsets for item in images] == [
        [offset] for offset in offsets[Modality.IMAGE]
    ]
    assert [item.offsets for item in videos] == [
        [offset] for offset in offsets[Modality.VIDEO]
    ]
    if images:
        assert torch.equal(
            torch.cat([item.feature for item in images]), ret.pixel_values
        )
        assert torch.equal(
            torch.cat([item.image_grid_thw for item in images]), ret.image_grid_thw
        )
    if videos:
        expected_grids = [
            [1, h, w] for t, h, w in ret.video_grid_thw.tolist() for _ in range(t)
        ]
        assert [item.video_grid_thw[0].tolist() for item in videos] == expected_grids
        assert all(
            item.video_grid_thw.dtype == ret.video_grid_thw.dtype for item in videos
        )
        assert torch.equal(
            torch.cat([item.feature for item in videos]), ret.pixel_values_videos
        )
        assert [len(item.feature) for item in videos] == [
            h * w for _, h, w in expected_grids
        ]
        labels = [f"video-{index}" for index in range(len(ret.video_grid_thw))]
        attach_mm_routing_labels(output.mm_items, {"video": labels})
        assert [item.routing_label for item in videos] == [
            label
            for label, (t, _, _) in zip(labels, ret.video_grid_thw.tolist())
            for _ in range(t)
        ]
    assert MultimodalInputs.from_processor_output(output).compute_mm_token_counts() == (
        sum(end - start + 1 for start, end in offsets[Modality.IMAGE]),
        0,
        sum(end - start + 1 for start, end in offsets[Modality.VIDEO]),
    )

    expected, delta = MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=ret.input_ids,
        hf_config=processor.hf_config,
        image_grid_thw=ret.get("image_grid_thw"),
        video_grid_thw=ret.get("video_grid_thw"),
        attention_mask=ret.attention_mask,
    )
    assert torch.equal(output.mrope_positions, expected.squeeze(1))
    assert torch.equal(output.mrope_position_delta, delta)
    # Reversed items check prompt ordering within each modality.
    positions, actual_delta = processor.compute_mrope_positions(
        output.input_ids, output.mm_items[::-1]
    )
    assert torch.equal(positions, output.mrope_positions)
    assert torch.equal(actual_delta, delta)
    processor.hf_config.model_type = "glm4v"
    legacy, _, _ = _glm5_next_hf_fixture(processor, media)
    positions, actual_delta = processor.compute_mrope_positions(
        legacy.input_ids, legacy.mm_items
    )
    assert torch.equal(positions, output.mrope_positions)
    assert torch.equal(actual_delta, delta)


def test_glm5_next_scheduler_recomputes_from_unpadded_ids_with_session_prefix():
    processor = _glm5_next_processor()
    output, ret, _ = _glm5_next_hf_fixture(processor, [(Modality.VIDEO, 2, 2, 4, 4)])
    prefix = array("q", [55, 56, 57])
    original_ids = array("q", output.input_ids)
    ids_with_prefix = prefix + original_ids
    mm_inputs = MultimodalInputs.from_processor_output(output)
    mm_inputs.mrope_positions = mm_inputs.mrope_position_delta = None
    padded_prompt = prefix + pad_mm_tokens(original_ids, mm_inputs)
    SessionController.adjust_mm_offsets(len(prefix), mm_inputs, padded_prompt)
    req = SimpleNamespace(
        origin_input_ids=padded_prompt,
        origin_input_ids_unpadded=ids_with_prefix,
        multimodal_inputs=mm_inputs,
    )
    assert req.origin_input_ids != req.origin_input_ids_unpadded
    assert len(req.origin_input_ids) == len(req.origin_input_ids_unpadded)
    Scheduler._maybe_compute_mrope_positions(
        SimpleNamespace(_mm_processor=processor), req
    )
    expected, delta = MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=torch.tensor([list(ids_with_prefix)]),
        hf_config=processor.hf_config,
        video_grid_thw=ret.video_grid_thw,
        image_grid_thw=None,
        attention_mask=None,
    )
    assert torch.equal(mm_inputs.mrope_positions, expected.squeeze(1))
    assert torch.equal(mm_inputs.mrope_position_delta, delta)


def test_scheduler_recomputes_mrope_from_padded_ids_when_padding_expands():
    padded_ids = array("q", [1, 1001, 1002, 2])
    unpadded_ids = array("q", [1, 99, 2])
    positions = torch.arange(len(padded_ids)).expand(3, -1)
    delta = torch.zeros(1, 1, dtype=torch.long)
    processor = Mock()
    processor.compute_mrope_positions.return_value = (positions, delta)
    mm_inputs = SimpleNamespace(mm_items=[object()], mrope_positions=None)
    req = SimpleNamespace(
        origin_input_ids=padded_ids,
        origin_input_ids_unpadded=unpadded_ids,
        multimodal_inputs=mm_inputs,
    )

    Scheduler._maybe_compute_mrope_positions(
        SimpleNamespace(_mm_processor=processor), req
    )

    processor.compute_mrope_positions.assert_called_once_with(
        padded_ids, mm_inputs.mm_items
    )
    assert mm_inputs.mrope_positions is positions
    assert mm_inputs.mrope_position_delta is delta


def _raw_video(**overrides):
    fields = dict(
        modality=Modality.VIDEO,
        feature=torch.arange(48).reshape(16, 3),
        offsets=[(1, 2), (5, 6)],
        model_specific_data={"video_grid_thw": torch.tensor([[2, 2, 4]])},
    )
    return MultimodalDataItem(**(fields | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"offsets": [(1, 2)]},
        {"offsets": [(1, 2), (5, 7)]},
        {"offsets": [(1, 2), (2, 3)]},
        {"feature": torch.zeros(15, 3)},
        {"format": MultimodalInputFormat.PRECOMPUTED_EMBEDDING},
        {"format": MultimodalInputFormat.PROCESSOR_OUTPUT},
        {
            "model_specific_data": {
                "video_grid_thw": torch.tensor([[2, 2, 4]]),
                "dp_decode_sharded": True,
            }
        },
    ],
)
def test_glm5_next_keeps_unproven_video_layout(overrides):
    processor = _glm5_next_processor()
    parent = _raw_video(**overrides)
    assert (
        processor._postprocess_mm_items_before_transport([parent], images=[])[0]
        is parent
    )


def test_glm5_next_keeps_precomputed_video_as_one_item():
    processor = _glm5_next_processor()
    embeddings = torch.zeros(4, 3)
    # A precomputed video can have one span per slice without raw patches.
    parent = _raw_video(feature=None, precomputed_embeddings=embeddings)

    (item,) = processor._postprocess_mm_items_before_transport([parent], images=[])

    assert item is parent
    assert item.precomputed_embeddings is embeddings
    assert item.offsets == [(1, 2), (5, 6)]


def test_glm5_next_slice_identity_is_local_to_patch_grid_and_processor():
    processor = _glm5_next_processor()

    def split(item):
        return processor._postprocess_mm_items_before_transport([item], images=[])

    parent = _raw_video()
    old_key = parent.cache_key
    slices = split(parent)
    assert all(
        item.identity is None and item.hash is None and item.pad_values is None
        for item in slices
    )
    assert all(
        item.processor_fingerprint == processor.processor_fingerprint for item in slices
    )
    assert slices[0].model_specific_data is not slices[1].model_specific_data
    base = [item.cache_key for item in slices]
    assert old_key not in base
    assert base == [item.cache_key for item in split(_raw_video())]
    pixels = parent.feature.clone()
    pixels[0, 0] += 1
    changed = [item.cache_key for item in split(_raw_video(feature=pixels))]
    assert changed[0] != base[0] and changed[1] == base[1]
    turned = split(
        _raw_video(model_specific_data={"video_grid_thw": torch.tensor([[2, 4, 2]])})
    )
    assert all(item.cache_key != key for item, key in zip(turned, base))
    processor.processor_fingerprint = "sha256:" + "34" * 32
    assert all(item.cache_key != key for item, key in zip(split(_raw_video()), base))


@pytest.mark.parametrize("pickle_ipc", [False, True])
@pytest.mark.parametrize("pixel_dtype", [None, torch.bfloat16])
def test_glm5_next_split_video_uses_one_shm_segment_and_reconstructs_views(
    monkeypatch, pickle_ipc, pixel_dtype
):
    num_slices = 1024
    processor = _glm5_next_processor()
    processor._pixel_values_dtype = pixel_dtype
    source = torch.arange(num_slices * 4 * 3, dtype=torch.float32).reshape(
        num_slices * 4, 3
    )
    expected = source.to(pixel_dtype) if pixel_dtype is not None else source
    offsets = [(2 * i + 1, 2 * i + 1) for i in range(num_slices)]
    parent = MultimodalDataItem(
        modality=Modality.VIDEO,
        feature=source,
        offsets=offsets,
        model_specific_data={"video_grid_thw": torch.tensor([[num_slices, 2, 2]])},
    )
    slices = processor._postprocess_mm_items_before_transport([parent], images=[])
    assert len(slices) == num_slices

    req = TokenizedGenerateReqInput(
        input_text="",
        input_ids=array("q", [1]),
        input_embeds=None,
        mm_inputs=MultimodalProcessorOutput(mm_items=slices),
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=0,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )
    monkeypatch.setattr(mm_utils, "_get_is_default_transport", lambda: False)
    monkeypatch.setattr(
        mm_utils, "get_serving", lambda: SimpleNamespace(skip_tokenizer_init=False)
    )
    monkeypatch.setattr(io_struct, "_USE_PICKLE_IPC", pickle_ipc)

    handles = []
    try:
        mm_utils.wrap_shm_features(req, pending_handles=handles)
        assert len(handles) == 1
        shm_name = handles[0].shm_name
        assert mm_utils.has_shm_features([req])
        assert estimate_shm_bytes(req) == expected.numel() * expected.element_size()

        req.wrap_pickle_fields()
        wire = pickle.dumps(req) if pickle_ipc else msgpack_encode(req)

        open_count = 0
        real_shm = shared_memory.SharedMemory

        def counted_shm(*args, **kwargs):
            nonlocal open_count
            open_count += 1
            return real_shm(*args, **kwargs)

        monkeypatch.setattr(mm_utils.shared_memory, "SharedMemory", counted_shm)
        received = pickle.loads(wire) if pickle_ipc else msgpack_decode(wire)
        received.unwrap_pickle_fields()
        assert open_count == 1
        assert mm_utils.has_shm_features([received])

        mm_utils.unwrap_shm_features(received)
        restored = [item.feature for item in received.mm_inputs.mm_items]
        assert len(restored) == num_slices
        assert all(
            isinstance(t, torch.Tensor) and t.dtype == expected.dtype for t in restored
        )
        assert torch.equal(torch.cat(restored, dim=0), expected)
        with pytest.raises(FileNotFoundError):
            real_shm(name=shm_name)
    finally:
        for handle in handles:
            handle.close_and_unlink()


def test_pp_relay_compacts_unhashed_shared_storage_video_slices():
    num_slices = 16
    processor = _glm5_next_processor()
    source = torch.arange(num_slices * 256 * 3, dtype=torch.float32).reshape(
        num_slices * 256, 3
    )
    offsets = [(65 * i + 1, 65 * i + 64) for i in range(num_slices)]
    parent = MultimodalDataItem(
        modality=Modality.VIDEO,
        feature=source,
        offsets=offsets,
        model_specific_data={"video_grid_thw": torch.tensor([[num_slices, 16, 16]])},
    )
    slices = processor._postprocess_mm_items_before_transport([parent], images=[])
    assert len(slices) == num_slices
    assert all(item.hash is None for item in slices)
    req = TokenizedGenerateReqInput(
        input_text="",
        input_ids=array("q", [1]),
        input_embeds=None,
        mm_inputs=MultimodalProcessorOutput(mm_items=slices),
        token_type_ids=None,
        sampling_params=SamplingParams(),
        return_logprob=False,
        logprob_start_len=0,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )

    (relayed,) = mm_utils.strip_mm_features_for_pp_relay([req])
    wire = pickle.dumps(relayed, protocol=pickle.HIGHEST_PROTOCOL)
    logical_bytes = source.numel() * source.element_size()
    assert len(wire) < logical_bytes * 2 + 16384
    received = pickle.loads(wire)
    restored = [item.feature for item in received.mm_inputs.mm_items]
    assert torch.equal(torch.cat(restored, dim=0), source)
    # Original slices remain intact on the first stage.
    assert (
        slices[0].feature.untyped_storage().data_ptr()
        == source.untyped_storage().data_ptr()
    )


def test_tp_broadcast_mm_inputs_avoids_shared_storage_amplification(monkeypatch):
    num_slices = 64
    processor = _glm5_next_processor()

    def build_raw():
        source = torch.arange(num_slices * 128 * 3, dtype=torch.float32).reshape(
            num_slices * 128, 3
        )
        offsets = [(33 * i + 1, 33 * i + 32) for i in range(num_slices)]
        parent = MultimodalDataItem(
            modality=Modality.VIDEO,
            feature=source,
            offsets=offsets,
            model_specific_data={"video_grid_thw": torch.tensor([[num_slices, 8, 16]])},
        )
        slices = processor._postprocess_mm_items_before_transport([parent], images=[])
        return MultimodalProcessorOutput(mm_items=slices), source

    raw_rank0, source = build_raw()
    raw_rank1, _ = build_raw()
    wire_bytes = []

    def fake_broadcast(obj_list, src, group):
        if obj_list[0] is not None:
            wire_bytes.append(
                pickle.dumps(obj_list[0], protocol=pickle.HIGHEST_PROTOCOL)
            )
        else:
            obj_list[0] = pickle.loads(wire_bytes[-1])

    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(torch.distributed, "broadcast_object_list", fake_broadcast)

    def fake_sched(rank):
        return SimpleNamespace(
            dp_tp_cpu_group=object(),
            dp_tp_group=SimpleNamespace(rank_in_group=rank, first_rank=0),
            model_config=SimpleNamespace(requires_mm_token_modalities=False),
        )

    out0 = Scheduler._process_and_broadcast_mm_inputs(fake_sched(0), raw_rank0)
    out1 = Scheduler._process_and_broadcast_mm_inputs(fake_sched(1), raw_rank1)

    logical_bytes = source.numel() * source.element_size()
    # Locally-unwrapped CPU slices are stripped to a sentinel on the wire.
    assert len(wire_bytes[0]) < logical_bytes
    assert torch.equal(torch.cat([i.feature for i in out0.mm_items]), source)
    assert torch.equal(torch.cat([i.feature for i in out1.mm_items]), source)
    assert [i.cache_key for i in out0.mm_items] == [i.cache_key for i in out1.mm_items]
    assert [i.padding_values() for i in out0.mm_items] == [
        i.padding_values() for i in out1.mm_items
    ]
    # Fallback compaction without local-tensor stripping stays linear, never O(N^2).
    compacted = mm_utils.prepare_mm_inputs_for_tp_broadcast(out0)
    compacted_wire = pickle.dumps(compacted, protocol=pickle.HIGHEST_PROTOCOL)
    assert len(compacted_wire) < logical_bytes * 2 + 32768


def test_session_cuts_media_rejects_mid_split_video_and_preserves_turn_boundaries():
    def make_turn_video(offsets):
        return MultimodalInputs(
            mm_items=[
                MultimodalDataItem(
                    modality=Modality.VIDEO,
                    offsets=[span],
                    routing_group_index=0,
                )
                for span in offsets
            ]
        )

    mm1 = make_turn_video([(2, 3), (6, 7)])
    mm2 = make_turn_video([(12, 13), (16, 17)])
    mm1.merge(mm2)

    assert [item.routing_group_index for item in mm1.mm_items] == [0, 0, 1, 1]
    assert [item.routing_group_index for item in mm2.mm_items] == [0, 0]

    for cut in (3, 4, 5, 6, 7, 13, 14, 15, 16, 17):
        assert Session._cuts_media(mm1, cut) is True
    for cut in (2, 8, 10, 12, 18):
        assert Session._cuts_media(mm1, cut) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Unit tests for per-item DataEmbeddingFunc results in the chunked mm path.

A DataEmbeddingFunc may return either one combined [tokens, hidden] tensor or
one tensor per item (see mm_schedule.DataEmbeddingFunc). These tests assert the
two forms produce bitwise-identical chunked-prefill embeddings, and that the
per-item form yields cache entries that own their storage (a torch.split view
of the combined tensor pins the whole concatenated buffer).

CPU-only: exercises mm_schedule internals directly, no engine or GPU.
"""

from unittest.mock import Mock

import pytest
import torch

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def publish_config_and_parallel_state():
    """Applied to every test in this module (``autouse``), named by none of them.

    The embedding path reads the config namespaces and the attention-TP rank —
    process state a served engine establishes at startup. Without this the
    accessors raise instead of answering.
    """
    override = get_context().override_server_args(tp_size=1)
    override.install()
    try:
        with get_parallel().override(attn_tp_rank=0, attn_tp_size=1, tp_size=1):
            yield
    finally:
        override.restore()


HIDDEN = 16


@pytest.fixture(autouse=True)
def single_process_runtime_context():
    # Exercise the embedding path without starting an engine.
    server_args_override = get_context().override_server_args(tp_size=1)
    server_args_override.install()
    try:
        with get_parallel().override(attn_tp_rank=0, attn_tp_size=1):
            yield
    finally:
        server_args_override.restore()


# Three items with text gaps between their placeholder runs; offsets are
# (start, end) inclusive, mirroring processor output.
ITEM_OFFSETS = [(2, 5), (9, 14), (20, 24)]
TOTAL_LEN = 30

# Chunk windows (prefix_len, extend_len) covering the sequence, sized so item
# boundaries fall both inside and across chunks.
CHUNKS = [(0, 8), (8, 8), (16, 8), (24, 6)]

_CPU = torch.device("cpu")


def _num_tokens(item: MultimodalDataItem) -> int:
    start, end = item.offsets[0]
    return end - start + 1


def _item_embedding(item: MultimodalDataItem) -> torch.Tensor:
    gen = torch.Generator().manual_seed(item.hash)
    return torch.randn(_num_tokens(item), HIDDEN, generator=gen)


def _encoder_tensor(items):
    return torch.cat([_item_embedding(item) for item in items], dim=0)


def _encoder_list(items):
    return [_item_embedding(item) for item in items]


def _make_items():
    return [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=1000 + i,
            feature=torch.zeros(1),
            offsets=[offset],
        )
        for i, offset in enumerate(ITEM_OFFSETS)
    ]


def _run_by_item_chunks(encoder):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    return [
        torch.cat(
            mm_schedule._get_chunked_embedding_by_item(
                encoder, items, prefix_len, extend_len, _CPU
            ),
            dim=0,
        )
        for prefix_len, extend_len in CHUNKS
    ]


def _run_full_chunks(encoder):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    input_ids = torch.zeros(TOTAL_LEN, dtype=torch.long)
    outs = []
    for prefix_len, extend_len in CHUNKS:
        chunk, _ = mm_schedule._get_chunked_embedding_full(
            encoder, items, ITEM_OFFSETS, prefix_len, extend_len, input_ids, _CPU
        )
        outs.append(chunk)
    return outs


def _assert_chunks_equal(chunks_a, chunks_b):
    assert len(chunks_a) == len(chunks_b)
    for a, b in zip(chunks_a, chunks_b):
        if a is None or b is None:
            assert a is None and b is None
            continue
        assert a.shape == b.shape
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_by_item_list_matches_tensor():
    _assert_chunks_equal(
        _run_by_item_chunks(_encoder_tensor), _run_by_item_chunks(_encoder_list)
    )


def test_full_list_matches_tensor():
    _assert_chunks_equal(
        _run_full_chunks(_encoder_tensor), _run_full_chunks(_encoder_list)
    )


def test_full_matches_by_item():
    # The two chunked strategies agree with each other for single-offset items.
    _assert_chunks_equal(
        _run_full_chunks(_encoder_tensor), _run_by_item_chunks(_encoder_list)
    )


def test_list_cache_entries_own_storage():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    mm_schedule._get_chunked_embedding_by_item(_encoder_list, items, 0, TOTAL_LEN, _CPU)
    for item in items:
        emb = mm_schedule.embedding_cache.get_single(item.cache_key).embedding
        own_bytes = emb.numel() * emb.element_size()
        assert emb.untyped_storage().nbytes() == own_bytes


@pytest.mark.parametrize("per_request", [False, True])
def test_tensor_cache_entries_own_storage(per_request):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    if per_request:
        chunks = mm_schedule._get_chunked_embedding_by_item(
            _encoder_tensor, items, 0, TOTAL_LEN, _CPU
        )
    else:
        request = mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=items,
            items_offset=ITEM_OFFSETS,
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        )
        embeddings = mm_schedule._batch_encode_per_image_misses(
            _encoder_tensor, [request], _CPU
        )
        chunks = mm_schedule._assemble_per_image_chunk(
            request.overlapping, embeddings, 0, TOTAL_LEN
        )
    for item, chunk in zip(items, chunks):
        emb = mm_schedule.embedding_cache.get_single(item.cache_key).embedding
        assert emb.untyped_storage().nbytes() == emb.numel() * emb.element_size()
        assert chunk.untyped_storage().data_ptr() == emb.untyped_storage().data_ptr()


@pytest.mark.parametrize("per_request", [False, True])
@pytest.mark.parametrize("cache_bytes", [0, 6 * HIDDEN * 4])
def test_tensor_encoder_chunks_survive_cache_pressure(
    monkeypatch, per_request, cache_bytes
):
    monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    items = _make_items()
    chunk, _ = mm_schedule._get_chunked_prefill_embedding(
        _encoder_tensor,
        items,
        [0, len(items)],
        [0],
        [TOTAL_LEN],
        [ITEM_OFFSETS],
        torch.zeros(TOTAL_LEN, dtype=torch.long),
    )
    assert torch.equal(chunk, _encoder_tensor(items))
    assert mm_schedule.embedding_cache.current_size <= cache_bytes


def test_by_item_mismatched_cache_entry_is_reencoded():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    first_item = items[0]
    mm_schedule.embedding_cache.set(
        first_item.cache_key,
        mm_schedule.EmbeddingResult(embedding=torch.zeros(1, HIDDEN)),
    )
    encoder = Mock(side_effect=_encoder_list)

    chunks = mm_schedule._get_chunked_embedding_by_item(
        encoder, items, 0, TOTAL_LEN, _CPU
    )

    assert sum(chunk.shape[0] for chunk in chunks) == sum(
        _num_tokens(item) for item in items
    )
    encoder.assert_called_once()
    assert mm_schedule.embedding_cache.get_single(first_item.cache_key).embedding.shape[
        0
    ] == _num_tokens(first_item)


def test_batched_colliding_hashes_with_different_lengths_are_not_deduplicated():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    # Simulate the compact-hash collision that motivated the cache guard.
    items[1].hash = items[0].hash
    requests = [
        mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=items[:2],
            items_offset=ITEM_OFFSETS[:2],
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        )
    ]
    encoder = Mock(side_effect=_encoder_list)

    embeddings = mm_schedule._batch_encode_per_image_misses(encoder, requests, _CPU)

    first_key = (items[0].cache_key, _num_tokens(items[0]))
    second_key = (items[1].cache_key, _num_tokens(items[1]))
    assert embeddings[first_key].shape == (_num_tokens(items[0]), HIDDEN)
    assert embeddings[second_key].shape == (_num_tokens(items[1]), HIDDEN)
    encoder.assert_called_once()


@pytest.mark.parametrize("per_request", [False, True])
def test_multi_offset_audio_item_is_chunked_and_cached_per_item(
    monkeypatch, per_request
):
    monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
    mm_schedule.init_mm_embedding_cache(1 << 30)
    history_offsets = [(2, 3), (6, 7), (10, 11)]
    new_offsets = [(14, 15), (18, 19)]
    input_ids = torch.zeros(22, dtype=torch.long)

    def audio_item(hash_, offsets):
        return MultimodalDataItem(
            modality=Modality.AUDIO, hash=hash_, feature=torch.zeros(1), offsets=offsets
        )

    def audio_embedding(item):
        n = sum(end - start + 1 for start, end in item.offsets)
        return torch.randn(
            n, HIDDEN, generator=torch.Generator().manual_seed(item.hash)
        )

    def run(items, prefix_len, extend_len):
        chunk, _ = mm_schedule._get_chunked_prefill_embedding(
            encoder,
            items,
            [0, len(items)],
            [prefix_len],
            [extend_len],
            [[offset for item in items for offset in item.offsets]],
            input_ids,
        )
        return chunk

    encoder = Mock(side_effect=lambda items: [audio_embedding(i) for i in items])
    history = audio_item(7, history_offsets)
    expected = audio_embedding(history)

    # Turn 1, two prefill chunks split inside the item: tokens {2,3,6} | {7,10,11}.
    torch.testing.assert_close(run([history], 0, 7), expected[:3], rtol=0, atol=0)
    torch.testing.assert_close(run([history], 7, 6), expected[3:], rtol=0, atol=0)
    encoder.assert_called_once()

    # Turn 2 replays the history item (same hash); only the new item is encoded.
    new = audio_item(8, new_offsets)
    chunk = run([audio_item(7, history_offsets), new], 0, 22)
    torch.testing.assert_close(
        chunk, torch.cat([expected, audio_embedding(new)]), rtol=0, atol=0
    )
    assert encoder.call_count == 2
    assert encoder.call_args.args[0] == [new]


@pytest.mark.parametrize("per_request", [False, True])
@pytest.mark.parametrize("num_requests", [1, 2])
@pytest.mark.parametrize("num_items", [1, 2])
def test_cached_audio_items_concatenate_once_in_request_order(
    monkeypatch, per_request, num_requests, num_items
):
    monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = []
    expected_slices = []
    offsets_per_item = [[(2, 3), (6, 7)], [(10, 11), (14, 15)]][:num_items]
    for req_idx in range(num_requests):
        for item_idx, offsets in enumerate(offsets_per_item):
            item = MultimodalDataItem(
                modality=Modality.AUDIO,
                hash=100 + 2 * req_idx + item_idx,
                offsets=offsets,
            )
            emb = torch.full((4, HIDDEN), item.hash, dtype=torch.bfloat16)
            mm_schedule.embedding_cache.set(
                item.cache_key, mm_schedule.EmbeddingResult(embedding=emb)
            )
            items.append(item)
            expected_slices.append(emb[1:] if item_idx == 0 else emb[:3])
    expected = torch.cat(expected_slices)
    cat = Mock(wraps=torch.cat)
    concat = Mock(wraps=torch.concat)
    monkeypatch.setattr(torch, "cat", cat)
    monkeypatch.setattr(torch, "concat", concat)
    encoder = Mock(side_effect=AssertionError("cached items should not be reencoded"))
    input_ids = torch.zeros(12 * num_requests, dtype=torch.long)

    chunk, returned_input_ids = mm_schedule._get_chunked_prefill_embedding(
        encoder,
        items,
        list(range(0, num_items * num_requests + 1, num_items)),
        [3] * num_requests,
        [12] * num_requests,
        [[offset for item_offsets in offsets_per_item for offset in item_offsets]]
        * num_requests,
        input_ids,
    )

    assert torch.equal(chunk, expected)
    assert returned_input_ids is input_ids
    encoder.assert_not_called()
    assert cat.call_count + concat.call_count == (num_items * num_requests > 1)


@pytest.mark.parametrize(
    "prefix, length, rows", [(3, 12, [1, 2, 3, 4, 5, 6]), (0, 0, []), (16, 4, [])]
)
def test_precomputed_audio_slices_concatenate_once(monkeypatch, prefix, length, rows):
    embeddings = torch.arange(8 * HIDDEN, dtype=torch.float32).reshape(8, HIDDEN)
    offsets = [[(2, 3), (6, 7)], [(10, 11), (14, 15)]]
    items = [
        MultimodalDataItem(
            modality=Modality.AUDIO,
            offsets=item_offsets,
            precomputed_embeddings=emb.reshape(2, 2, HIDDEN),
        )
        for item_offsets, emb in zip(offsets, embeddings.split(4))
    ]
    expected = torch.cat([embeddings[rows], embeddings[rows]])
    concat = Mock(wraps=torch.concat)
    monkeypatch.setattr(torch, "concat", concat)
    result = mm_schedule._get_precomputed_embedding(
        items * 2,
        [0, 2, 4],
        [prefix] * 2,
        [length] * 2,
        [[offset for item_offsets in offsets for offset in item_offsets]] * 2,
    )
    assert torch.equal(result, expected)
    concat.assert_called_once()
    singleton = mm_schedule._get_precomputed_embedding(
        items[:1],
        [0, 1],
        [prefix],
        [length],
        [offsets[0]],
    )
    assert torch.equal(singleton, embeddings[[row for row in rows if row < 4]])
    assert (
        singleton.untyped_storage().data_ptr()
        == embeddings.untyped_storage().data_ptr()
    )
    concat.assert_called_once()


@pytest.mark.parametrize(
    "n_ids,n_placeholders,ids_dtype",
    [
        (1, 1, torch.int64),
        (64, 3, torch.int64),
        (4096, 800, torch.int64),
        (16384, 800, torch.int32),
    ],
)
def test_multimodal_mask_matches_broadcast_compare(n_ids, n_placeholders, ids_dtype):
    gen = torch.Generator().manual_seed(n_ids)
    pad_values = torch.randperm(4 * n_placeholders + 8, generator=gen)[
        :n_placeholders
    ].tolist()
    # Host-sorted placeholders with a repeat, as embed_mm_inputs builds them; ids
    # below, between and above them.
    placeholders = torch.tensor(sorted(pad_values + pad_values[:1]))
    input_ids = torch.randint(-2, 4 * n_placeholders + 10, (n_ids,), generator=gen).to(
        ids_dtype
    )

    mask = mm_schedule._get_multimodal_mask(input_ids, placeholders)

    broadcast = (input_ids.unsqueeze(-1) == placeholders).any(-1).unsqueeze(-1)
    assert torch.equal(mask, broadcast)
    assert torch.equal(mask, torch.isin(input_ids, placeholders).unsqueeze(-1))


# A long video: frame groups of GROUP_ROWS patch rows (4 patches per token), each
# preceded by a two-token timestamp, as Qwen3-VL lays them out.
GROUPS = 6
GROUP_ROWS = 16
GROUP_TOKENS = GROUP_ROWS // 4
VIDEO_OFFSETS = [(2 + 6 * k, 5 + 6 * k) for k in range(GROUPS)]
VIDEO_LEN = 2 + 6 * GROUPS
VIDEO_CHUNKS = [(p, min(8, VIDEO_LEN - p)) for p in range(0, VIDEO_LEN, 8)]


class _FrameGroupEncoder:
    """Rows map to tokens locally, so any frame-group split is exact."""

    encodes_video_frame_groups_independently = True

    def __init__(self):
        self.call_rows = []

    def video_embedding_bytes_per_token(self):
        return HIDDEN * 4

    def get_video_feature(self, items):
        self.call_rows.append(sum(item.feature.shape[0] for item in items))
        return torch.cat(
            [item.feature.reshape(-1, 4, HIDDEN).sum(dim=1) for item in items]
        )


def _make_video():
    gen = torch.Generator().manual_seed(7)
    return MultimodalDataItem(
        modality=Modality.VIDEO,
        hash=4242,
        feature=torch.randn(GROUPS * GROUP_ROWS, HIDDEN, generator=gen),
        offsets=list(VIDEO_OFFSETS),
        model_specific_data={"video_grid_thw": torch.tensor([[GROUPS, 4, 4]])},
    )


def _expected_chunk(video, prefix_len, extend_len):
    tokens = video.feature.reshape(-1, 4, HIDDEN).sum(dim=1)
    rows = [
        tokens[k * GROUP_TOKENS + (pos - start)]
        for k, (start, end) in enumerate(VIDEO_OFFSETS)
        for pos in range(start, end + 1)
        if prefix_len <= pos < prefix_len + extend_len
    ]
    return torch.stack(rows) if rows else None


def _run_video_chunks(encoder, video):
    outs = []
    for prefix_len, extend_len in VIDEO_CHUNKS:
        chunk, _ = mm_schedule._get_chunked_prefill_embedding(
            encoder.get_video_feature,
            [video],
            [0, 1],
            [prefix_len],
            [extend_len],
            [VIDEO_OFFSETS],
            torch.zeros(extend_len, dtype=torch.long),
        )
        outs.append(chunk)
    return outs


# The whole video's embedding takes 1536 bytes, a frame group's 256.
@pytest.mark.parametrize("per_request", [False, True])
@pytest.mark.parametrize("cache_bytes", [0, 1024])
def test_long_video_encodes_only_the_frame_groups_each_chunk_touches(
    monkeypatch, per_request, cache_bytes
):
    """A video longer than a chunk whose embedding the cache rejects must not be
    re-encoded whole for every chunk."""
    monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    encoder = _FrameGroupEncoder()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(encoder, video)

    _assert_chunks_equal(outs, [_expected_chunk(video, p, n) for p, n in VIDEO_CHUNKS])
    # A chunk of 8 tokens touches at most three frame groups.
    assert max(encoder.call_rows) <= 3 * GROUP_ROWS
    straddling = 0 if cache_bytes else len(VIDEO_CHUNKS) - 1
    assert sum(encoder.call_rows) <= (GROUPS + straddling) * GROUP_ROWS


def test_video_the_cache_can_hold_is_encoded_whole_once():
    """Past the token threshold, a video whose embedding the cache holds is encoded
    once and read from the cache by later chunks; groups would only add calls."""
    mm_schedule.init_mm_embedding_cache(1536)
    encoder = _FrameGroupEncoder()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(encoder, video)

    _assert_chunks_equal(outs, [_expected_chunk(video, p, n) for p, n in VIDEO_CHUNKS])
    assert encoder.call_rows == [GROUPS * GROUP_ROWS]


def test_video_at_the_threshold_keeps_the_whole_video_call():
    mm_schedule.init_mm_embedding_cache(0)
    encoder = _FrameGroupEncoder()
    video = _make_video()
    prefix_len, extend_len = VIDEO_CHUNKS[0]
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(
        GROUPS * GROUP_TOKENS
    ):
        chunk, _ = mm_schedule._get_chunked_prefill_embedding(
            encoder.get_video_feature,
            [video],
            [0, 1],
            [prefix_len],
            [extend_len],
            [VIDEO_OFFSETS],
            torch.zeros(extend_len, dtype=torch.long),
        )

    assert torch.equal(chunk, _expected_chunk(video, prefix_len, extend_len))
    assert encoder.call_rows == [GROUPS * GROUP_ROWS]


# A two-group video after the long one; one frame group past the threshold of 8 tokens.
SHORT_OFFSETS = [(VIDEO_LEN + 2, VIDEO_LEN + 5), (VIDEO_LEN + 8, VIDEO_LEN + 11)]
TWO_VIDEO_LEN = VIDEO_LEN + 12


def test_a_short_video_beside_a_long_one_does_not_stop_its_split(monkeypatch):
    """The long video is split even when the request also holds a video that is not,
    and each chunk builds only the frame groups it touches."""
    mm_schedule.init_mm_embedding_cache(0)
    encoder = _FrameGroupEncoder()
    video = _make_video()
    short = MultimodalDataItem(
        modality=Modality.VIDEO,
        hash=4343,
        feature=torch.randn(2 * GROUP_ROWS, HIDDEN),
        offsets=list(SHORT_OFFSETS),
        model_specific_data={"video_grid_thw": torch.tensor([[2, 4, 4]])},
    )
    tokens = torch.cat(
        [item.feature.reshape(-1, 4, HIDDEN).sum(dim=1) for item in (video, short)]
    )
    positions = [
        pos
        for start, end in VIDEO_OFFSETS + SHORT_OFFSETS
        for pos in range(start, end + 1)
    ]
    built = []
    digest = mm_schedule.structured_digest
    monkeypatch.setattr(
        mm_schedule, "structured_digest", lambda key: built.append(key) or digest(key)
    )
    chunks = [(p, min(8, TWO_VIDEO_LEN - p)) for p in range(0, TWO_VIDEO_LEN, 8)]
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        for prefix_len, extend_len in chunks:
            chunk, _ = mm_schedule._get_chunked_prefill_embedding(
                encoder.get_video_feature,
                [video, short],
                [0, 2],
                [prefix_len],
                [extend_len],
                [VIDEO_OFFSETS + SHORT_OFFSETS],
                torch.zeros(extend_len, dtype=torch.long),
            )
            rows = [
                i
                for i, pos in enumerate(positions)
                if prefix_len <= pos < prefix_len + extend_len
            ]
            expected = tokens[rows] if rows else None
            _assert_chunks_equal([chunk], [expected])

    # A chunk of 8 tokens touches at most three frame groups, or the short video.
    assert max(encoder.call_rows) <= 3 * GROUP_ROWS
    assert len(built) <= GROUPS + len(chunks) - 1


def test_long_video_groups_do_not_evict_other_cache_entries():
    """Groups are read by the next chunk at most; admitting each one would push the
    cached images out, one group at a time, for every long video."""
    group_bytes = GROUP_TOKENS * HIDDEN * 4
    mm_schedule.init_mm_embedding_cache(2 * group_bytes)
    image_embedding = torch.zeros(GROUP_TOKENS, HIDDEN)
    assert mm_schedule.embedding_cache.set(
        b"image", mm_schedule.EmbeddingResult(embedding=image_embedding)
    )
    encoder = _FrameGroupEncoder()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(encoder, video)

    _assert_chunks_equal(outs, [_expected_chunk(video, p, n) for p, n in VIDEO_CHUNKS])
    assert mm_schedule.embedding_cache.get_single(b"image") is not None


def test_encoder_calls_stay_within_the_patch_cap():
    mm_schedule.init_mm_embedding_cache(0)
    encoder = _FrameGroupEncoder()
    video = _make_video()
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(
            2 * GROUP_ROWS + 1
        ),
    ):
        chunk, _ = mm_schedule._get_chunked_prefill_embedding(
            encoder.get_video_feature,
            [video],
            [0, 1],
            [0],
            [VIDEO_LEN],
            [VIDEO_OFFSETS],
            torch.zeros(VIDEO_LEN, dtype=torch.long),
        )

    assert torch.equal(chunk, _expected_chunk(video, 0, VIDEO_LEN))
    assert encoder.call_rows == [2 * GROUP_ROWS] * (GROUPS // 2)


class _DeferredFeature:
    """Stands in for a transport proxy that only the encoding rank reconstructs."""

    def __init__(self, tensor):
        self.tensor = tensor


class _DeferringFrameGroupEncoder(_FrameGroupEncoder):
    """Reconstructs a deferred feature in place on first use, as the model does."""

    def get_video_feature(self, items):
        for item in items:
            if isinstance(item.feature, _DeferredFeature):
                item.feature = item.feature.tensor
        return super().get_video_feature(items)


def _make_deferred_video():
    video = _make_video()
    # A deferred item arrives hashed; its proxy cannot be hashed.
    video.set_pad_value()
    video.feature = _DeferredFeature(video.feature)
    video.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
    return video


@pytest.fixture
def reconstructions(monkeypatch):
    """Copies of a deferred feature made by `MultimodalDataItem.reconstruct`."""
    copies = []

    def reconstruct(item, target_device, ipc_consumer_count=1):
        if isinstance(item.feature, _DeferredFeature):
            copies.append(target_device)
            item.feature = item.feature.tensor

    monkeypatch.setattr(MultimodalDataItem, "reconstruct", reconstruct)
    # The copy targets the current GPU, which a CPU-only run does not have.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return copies


def _several_ranks():
    return get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2)


def _chunked_prefill_size(tokens):
    override = get_context().override_server_args(
        tp_size=1, chunked_prefill_size=tokens
    )
    override.install()
    return override


def test_video_deferred_to_one_of_several_ranks_keeps_one_path_across_chunks(
    reconstructions,
):
    """A deferred feature is a proxy in chunk 1 and a tensor after it, on one rank
    only; the split must not follow it, or ranks and chunks disagree."""
    mm_schedule.init_mm_embedding_cache(0)
    encoder = _DeferringFrameGroupEncoder()
    video = _make_video()
    expected = [_expected_chunk(video, p, n) for p, n in VIDEO_CHUNKS]
    video = _make_deferred_video()
    override = _chunked_prefill_size(8)
    try:
        with (
            _several_ranks(),
            mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        ):
            outs = _run_video_chunks(encoder, video)
    finally:
        override.restore()

    _assert_chunks_equal(outs, expected)
    # Uncached, every chunk encodes the whole video; none of them splits it.
    assert encoder.call_rows == [GROUPS * GROUP_ROWS] * len(VIDEO_CHUNKS)
    assert reconstructions == []


def test_single_gpu_copies_a_deferred_video_longer_than_a_chunk_once_to_split_it(
    reconstructions,
):
    """On one GPU a deferred video that spans chunks was encoded whole for every
    chunk; it is copied once, at its first chunk, and encoded by frame group."""
    mm_schedule.init_mm_embedding_cache(0)
    encoder = _DeferringFrameGroupEncoder()
    video = _make_video()
    expected = [_expected_chunk(video, p, n) for p, n in VIDEO_CHUNKS]
    video = _make_deferred_video()
    override = _chunked_prefill_size(8)
    try:
        outs = _run_video_chunks(encoder, video)
    finally:
        override.restore()

    _assert_chunks_equal(outs, expected)
    assert len(reconstructions) == 1
    assert max(encoder.call_rows) <= 3 * GROUP_ROWS
    assert sum(encoder.call_rows) <= (GROUPS + len(VIDEO_CHUNKS) - 1) * GROUP_ROWS


def test_deferred_video_that_fits_in_one_chunk_is_not_copied_early(reconstructions):
    """A video that fits in one chunk is encoded once by the whole-video path; it is
    not copied ahead of it, even below a lowered split threshold."""
    mm_schedule.init_mm_embedding_cache(0)
    video = _make_deferred_video()
    override = _chunked_prefill_size(VIDEO_LEN)
    try:
        with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
            split = mm_schedule._split_long_videos(
                _FrameGroupEncoder().get_video_feature, [video], 0, VIDEO_LEN, _CPU
            )
    finally:
        override.restore()

    assert split is None
    assert isinstance(video.feature, _DeferredFeature)
    assert reconstructions == []


def test_split_and_packs_do_not_depend_on_whether_a_feature_is_materialized(
    reconstructions,
):
    """Ranks hold the same items with features materialized on some only; any
    difference in calls would desynchronize the encoder's collectives."""
    mm_schedule.init_mm_embedding_cache(0)
    tensor = torch.zeros(GROUPS * GROUP_ROWS, HIDDEN)
    # Two images per call fit the cap.
    images = [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=100 + k,
            feature=torch.zeros(GROUP_ROWS, HIDDEN),
            offsets=[(k * 8, k * 8 + 3)],
            model_specific_data={"image_grid_thw": torch.tensor([[1, 4, 4]])},
        )
        for k in range(4)
    ]
    plans = []
    for materialized in (True, False):
        video = _make_video()
        video.feature = tensor if materialized else _DeferredFeature(tensor)
        video.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
        for image in images:
            image.feature = (
                image.feature
                if materialized
                else _DeferredFeature(torch.zeros(GROUP_ROWS, HIDDEN))
            )
        calls = []

        def encode(items):
            calls.append(len(items))
            return [torch.zeros(GROUP_TOKENS, HIDDEN) for _ in items]

        with (
            _several_ranks(),
            mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
            mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(
                2 * GROUP_ROWS
            ),
        ):
            split = mm_schedule._split_long_videos(
                _FrameGroupEncoder().get_video_feature, [video], 0, VIDEO_LEN, _CPU
            )
            mm_schedule._encode_items_in_packs(
                encode, images, [GROUP_TOKENS] * len(images), torch.device("cpu")
            )
        assert split is None
        plans.append(calls)

    assert plans == [[2, 2], [2, 2]]


def test_split_threshold_defaults_to_the_chunk_size_and_turns_off_at_zero():
    override = get_context().override_server_args(tp_size=1, chunked_prefill_size=8)
    override.install()
    try:
        assert mm_schedule._video_split_min_tokens() == 8
        with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(0):
            assert mm_schedule._video_split_min_tokens() is None
    finally:
        override.restore()
    override = get_context().override_server_args(tp_size=1, chunked_prefill_size=-1)
    override.install()
    try:
        assert mm_schedule._video_split_min_tokens() is None
    finally:
        override.restore()


def test_deferred_video_outside_the_chunk_is_not_reconstructed(monkeypatch):
    video = _make_video()
    video.model_specific_data[mm_schedule.DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = (
        True
    )

    def unexpected_reconstruct(*args):
        pytest.fail("a video outside the chunk should stay deferred")

    monkeypatch.setattr(MultimodalDataItem, "reconstruct", unexpected_reconstruct)
    start, end = video.offsets[0]
    next_start = video.offsets[1][0]
    for lo, hi in [
        (start - 2, start),
        (end + 1, next_start),
        (VIDEO_LEN, VIDEO_LEN + 2),
    ]:
        assert (
            mm_schedule._video_frame_groups(video, lo, hi, torch.device("cuda:0")) == []
        )


def test_uneven_frame_group_spans_keep_the_whole_video():
    video = _make_video()
    start, end = video.offsets[-1]
    video.offsets[-1] = (start, end + 1)
    assert mm_schedule._video_frame_groups(video, 0, VIDEO_LEN, _CPU) is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

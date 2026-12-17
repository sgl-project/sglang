"""Unit tests for per-item DataEmbeddingFunc results in the chunked mm path.

A DataEmbeddingFunc may return either one combined [tokens, hidden] tensor or
one tensor per item (see mm_schedule.DataEmbeddingFunc). These tests assert the
two forms produce bitwise-identical chunked-prefill embeddings, and that the
per-item form yields cache entries that own their storage (a torch.split view
of the combined tensor pins the whole concatenated buffer).

CPU-only: exercises mm_schedule internals directly, no engine or GPU.
"""

import logging
import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_utils import embed_mm_inputs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.utils import synchronize_mm_embedding_errors
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport.cuda_ipc import (
    DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY,
)
from sglang.srt.runtime_context import get_context, get_mm, get_parallel
from sglang.srt.session.session_controller import SessionController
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
    outs = []
    for prefix_len, extend_len in CHUNKS:
        chunks, error = mm_schedule._get_chunked_embedding_by_item(
            encoder, items, prefix_len, extend_len, _CPU, embedding_dim=HIDDEN
        )
        assert error is None
        outs.append(torch.cat(chunks, dim=0))
    return outs


def _run_full_chunks(encoder):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    input_ids = torch.zeros(TOTAL_LEN, dtype=torch.long)
    outs = []
    for prefix_len, extend_len in CHUNKS:
        chunk, _, error = mm_schedule._get_chunked_embedding_full(
            encoder,
            items,
            ITEM_OFFSETS,
            prefix_len,
            extend_len,
            input_ids,
            _CPU,
            embedding_dim=HIDDEN,
        )
        assert error is None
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
    _, error = mm_schedule._get_chunked_embedding_by_item(
        _encoder_list, items, 0, TOTAL_LEN, _CPU, embedding_dim=HIDDEN
    )
    assert error is None
    for item in items:
        emb = mm_schedule.embedding_cache.get_single(item.cache_key).embedding
        own_bytes = emb.numel() * emb.element_size()
        assert emb.untyped_storage().nbytes() == own_bytes


@pytest.mark.parametrize("per_request", [False, True])
def test_tensor_cache_entries_own_storage(per_request):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    if per_request:
        chunks, error = mm_schedule._get_chunked_embedding_by_item(
            _encoder_tensor, items, 0, TOTAL_LEN, _CPU, embedding_dim=HIDDEN
        )
        assert error is None
    else:
        request = mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=items,
            items_offset=ITEM_OFFSETS,
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        )
        embeddings, errors = mm_schedule._batch_encode_per_image_misses(
            _encoder_tensor, [request], _CPU, embedding_dim=HIDDEN
        )
        assert not errors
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
    chunk, _, errors = mm_schedule._get_chunked_prefill_embedding(
        _encoder_tensor,
        items,
        [0, len(items)],
        [0],
        [TOTAL_LEN],
        [ITEM_OFFSETS],
        torch.zeros(TOTAL_LEN, dtype=torch.long),
        embedding_dim=HIDDEN,
    )
    assert not errors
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

    chunks, error = mm_schedule._get_chunked_embedding_by_item(
        encoder, items, 0, TOTAL_LEN, _CPU, embedding_dim=HIDDEN
    )
    assert error is None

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

    embeddings, errors = mm_schedule._batch_encode_per_image_misses(
        encoder, requests, _CPU, embedding_dim=HIDDEN
    )
    assert not errors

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
        chunk, _, errors = mm_schedule._get_chunked_prefill_embedding(
            encoder,
            items,
            [0, len(items)],
            [prefix_len],
            [extend_len],
            [[offset for item in items for offset in item.offsets]],
            input_ids,
            embedding_dim=HIDDEN,
        )
        assert not errors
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

    chunk, returned_input_ids, errors = mm_schedule._get_chunked_prefill_embedding(
        encoder,
        items,
        list(range(0, num_items * num_requests + 1, num_items)),
        [3] * num_requests,
        [12] * num_requests,
        [[offset for item_offsets in offsets_per_item for offset in item_offsets]]
        * num_requests,
        input_ids,
        embedding_dim=HIDDEN,
    )
    assert not errors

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
    result, errors = mm_schedule._get_precomputed_embedding(
        items * 2,
        [0, 2, 4],
        [prefix] * 2,
        [length] * 2,
        [[offset for item_offsets in offsets for offset in item_offsets]] * 2,
        embedding_dim=HIDDEN,
    )
    assert not errors
    assert torch.equal(result, expected)
    concat.assert_called_once()
    singleton, errors = mm_schedule._get_precomputed_embedding(
        items[:1], [0, 1], [prefix], [length], [offsets[0]], embedding_dim=HIDDEN
    )
    assert not errors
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


def test_full_mismatched_cache_entry_is_reencoded(caplog):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    combined_hash = mm_schedule.MultiModalStaticCache.combine_hashes(
        [item.cache_key for item in items]
    )
    mm_schedule.embedding_cache.set(
        combined_hash,
        mm_schedule.EmbeddingResult(embedding=torch.zeros(1, HIDDEN)),
    )
    input_ids = torch.zeros(TOTAL_LEN, dtype=torch.long)
    encoder = Mock(side_effect=_encoder_tensor)

    with caplog.at_level(logging.WARNING, logger=mm_schedule.logger.name):
        chunk, _, error = mm_schedule._get_chunked_embedding_full(
            encoder,
            items,
            ITEM_OFFSETS,
            0,
            TOTAL_LEN,
            input_ids,
            _CPU,
            embedding_dim=HIDDEN,
        )

    assert error is None
    assert chunk.shape == (sum(_num_tokens(item) for item in items), HIDDEN)
    encoder.assert_called_once()
    assert "Discarding cached multimodal embedding" in caplog.text
    assert "expected_tokens=15" in caplog.text
    assert "cached_tokens=1" in caplog.text


def test_batched_mismatched_cache_entry_is_reencoded():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()
    first_item = items[0]
    mm_schedule.embedding_cache.set(
        first_item.cache_key,
        mm_schedule.EmbeddingResult(embedding=torch.zeros(1, HIDDEN)),
    )
    request = mm_schedule.PerImageRequestInfo(
        req_idx=0,
        items=items,
        items_offset=ITEM_OFFSETS,
        extend_prefix_len=0,
        extend_seq_len=TOTAL_LEN,
    )
    encoder = Mock(side_effect=_encoder_list)

    embeddings, errors = mm_schedule._batch_encode_per_image_misses(
        encoder, [request], _CPU, embedding_dim=HIDDEN
    )

    assert errors == {}
    assert embeddings[(first_item.cache_key, _num_tokens(first_item))].shape == (
        _num_tokens(first_item),
        HIDDEN,
    )
    encoder.assert_called_once()


def test_mixed_fresh_embeddings_isolate_short_request_and_preserve_shape():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    good_item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=2000,
        feature=torch.zeros(1),
        offsets=[(0, 3)],
    )
    bad_item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=2001,
        feature=torch.zeros(1),
        offsets=[(0, 5)],
    )
    good_embedding = torch.ones(4, HIDDEN)
    bad_embedding = torch.full((2, HIDDEN), 2.0)

    embedding, _, errors = mm_schedule._get_chunked_prefill_embedding(
        lambda items: [
            good_embedding if item.hash == good_item.hash else bad_embedding
            for item in items
        ],
        [good_item, bad_item],
        [0, 1, 2],
        [0, 0],
        [4, 6],
        [[(0, 3)], [(0, 5)]],
        torch.zeros(10, dtype=torch.long),
        embedding_dim=HIDDEN,
    )

    assert errors == [(1, 6, 2)]
    assert embedding.shape == (10, HIDDEN)
    torch.testing.assert_close(embedding[:4], good_embedding)
    torch.testing.assert_close(embedding[4:], torch.zeros(6, HIDDEN))
    assert mm_schedule.embedding_cache.get_single(good_item.cache_key) is not None
    assert mm_schedule.embedding_cache.get_single(bad_item.cache_key) is None


def test_short_fresh_full_embedding_is_padded_and_not_cached():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    item = MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=3000,
        feature=torch.zeros(1),
        offsets=[(0, 1), (4, 5)],
    )
    input_ids = torch.zeros(6, dtype=torch.long)

    embedding, _, errors = mm_schedule._get_chunked_prefill_embedding(
        lambda _items: torch.ones(2, HIDDEN),
        [item],
        [0, 1],
        [0],
        [6],
        [[(0, 1), (4, 5)]],
        input_ids,
        embedding_dim=HIDDEN,
    )

    assert errors == [(0, 4, 2)]
    assert embedding.shape == (4, HIDDEN)
    assert mm_schedule.embedding_cache.get([item.cache_key]) is None


def test_short_combined_tensor_retry_isolates_malformed_owner():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    good_item, bad_item = _make_items()[:2]
    requests = [
        mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=[good_item],
            items_offset=[good_item.offsets[0]],
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        ),
        mm_schedule.PerImageRequestInfo(
            req_idx=1,
            items=[bad_item],
            items_offset=[bad_item.offsets[0]],
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        ),
    ]
    encoder = Mock()

    def encode(items):
        if len(items) > 1:
            return torch.cat(
                [_item_embedding(good_item), _item_embedding(bad_item)[:2]], dim=0
            )
        embedding = _item_embedding(items[0])
        return embedding[:2] if items[0] is bad_item else embedding

    encoder.side_effect = encode

    embeddings, errors = mm_schedule._batch_encode_per_image_misses(
        encoder, requests, _CPU, embedding_dim=HIDDEN
    )

    assert errors == {(bad_item.cache_key, _num_tokens(bad_item)): (6, 2)}
    assert embeddings[(good_item.cache_key, _num_tokens(good_item))].shape[0] == 4
    assert mm_schedule.embedding_cache.get_single(good_item.cache_key) is not None
    assert mm_schedule.embedding_cache.get_single(bad_item.cache_key) is None
    assert encoder.call_count == 3


def test_short_combined_tensor_accepts_valid_individual_retries():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()[:2]
    requests = [
        mm_schedule.PerImageRequestInfo(
            req_idx=i,
            items=[item],
            items_offset=[item.offsets[0]],
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
        )
        for i, item in enumerate(items)
    ]

    def encode(request_items):
        if len(request_items) > 1:
            return torch.zeros(2, HIDDEN)
        return _item_embedding(request_items[0])

    embeddings, errors = mm_schedule._batch_encode_per_image_misses(
        encode, requests, _CPU, embedding_dim=HIDDEN
    )

    assert errors == {}
    assert all(
        mm_schedule.embedding_cache.get_single(item.cache_key) is not None
        for item in items
    )
    assert all(
        embeddings[(item.cache_key, _num_tokens(item))].shape[0] == _num_tokens(item)
        for item in items
    )


@pytest.mark.parametrize("bad_output", ["short", "long", "empty", "extra", "width"])
@pytest.mark.parametrize("combined", [False, True])
def test_malformed_fresh_output_isolated_before_cache(bad_output, combined):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = _make_items()[:2]
    good = _item_embedding(items[0])

    def encode(batch):
        if len(batch) > 1:
            if combined:
                return torch.zeros(sum(_num_tokens(item) for item in batch) + 1, HIDDEN)
            if bad_output in ("empty", "extra"):
                return []
        outputs = []
        for item in batch:
            if item is items[0]:
                outputs.append(good)
            elif bad_output == "empty":
                return []
            elif bad_output == "extra":
                return [torch.zeros(2, HIDDEN), torch.zeros(4, HIDDEN)]
            else:
                rows = _num_tokens(item) + (1 if bad_output == "long" else -1)
                outputs.append(torch.zeros(rows, HIDDEN + (bad_output == "width")))
        return outputs

    for item in items:
        item.set_pad_value()
    input_ids = torch.zeros(TOTAL_LEN * 2, dtype=torch.long)
    for i, item in enumerate(items):
        start, end = item.offsets[0]
        input_ids[i * TOTAL_LEN + start : i * TOTAL_LEN + end + 1] = item.pad_value
    text_embedding = torch.nn.Embedding(4096, HIDDEN)
    result, info = embed_mm_inputs(
        [MultimodalInputs(mm_items=[item]) for item in items],
        [0, 0],
        [TOTAL_LEN, TOTAL_LEN],
        input_ids,
        text_embedding,
        data_embedding_func_mapping={Modality.IMAGE: encode},
    )

    assert [error[0] for error in info["mm_embedding_errors"]] == [1]
    torch.testing.assert_close(result[2:6], good)
    assert torch.isfinite(result).all()
    assert mm_schedule.embedding_cache.get_single(items[0].cache_key) is not None
    assert mm_schedule.embedding_cache.get_single(items[1].cache_key) is None


@pytest.mark.parametrize("rows", [0, 3, 5])
def test_precomputed_embedding_mismatch_is_request_local(rows):
    items = _make_items()[:1]
    items[0].precomputed_embeddings = torch.zeros(rows, HIDDEN)
    items[0].set_pad_value()
    input_ids = torch.zeros(TOTAL_LEN, dtype=torch.long)
    input_ids[2:6] = items[0].pad_value
    encoder = Mock(side_effect=AssertionError("precomputed input must not rerun ViT"))
    embedding, _, _, errors = mm_schedule.get_embedding_and_mask(
        encoder,
        items,
        torch.tensor([items[0].pad_value]),
        input_ids,
        [0, 1],
        [0],
        [TOTAL_LEN],
        [items[0].offsets],
        HIDDEN,
    )
    assert errors == [(0, 4, rows)]
    assert embedding.shape == (4, HIDDEN)
    assert torch.count_nonzero(embedding) == 0
    encoder.assert_not_called()


def test_combined_wrong_width_retries_to_isolate_the_bad_image():
    items = _make_items()[:2]
    good = _item_embedding(items[0])
    calls = []

    def encode(batch):
        calls.append(len(batch))
        if len(batch) > 1:
            return torch.zeros(10, HIDDEN + 1)
        if batch[0] is items[0]:
            return good
        return torch.zeros(6, HIDDEN + 1)

    outputs, errors = mm_schedule._validate_per_item_embeddings(
        encode, items, encode(items), [4, 6], HIDDEN, _CPU
    )

    assert calls == [2, 1, 1]
    assert errors == {1: (6, -1)}
    torch.testing.assert_close(outputs[0], good)
    assert outputs[1].shape == (6, HIDDEN)
    assert torch.count_nonzero(outputs[1]) == 0


def _distributed_embedding_validation(rank, rendezvous, backend, malformed):
    device = torch.device("cuda", rank) if backend == "nccl" else _CPU
    if backend == "nccl":
        torch.cuda.set_device(device)
    torch.distributed.init_process_group(
        backend,
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=45),
    )
    override = get_context().override_server_args(tp_size=2)
    override.install()
    try:
        group = SimpleNamespace(
            world_size=2, device_group=torch.distributed.group.WORLD
        )
        with get_parallel().override(
            attn_tp_rank=rank,
            attn_tp_size=2,
            attn_cp_size=1,
            attn_tp_group=group,
            attn_cp_group=SimpleNamespace(world_size=1),
        ):
            items = _make_items()[:2]
            calls = []

            def encode(batch):
                calls.append(len(batch))
                # one rank sees a malformed combined output; both must retry
                if len(batch) > 1:
                    rows = 9 if rank == 0 and malformed == "rows" else 10
                    width = HIDDEN + (rank == 0 and malformed == "width")
                    return torch.zeros(rows, width, device=device)
                return (
                    torch.zeros(3 if rank == 0 else 4, HIDDEN, device=device)
                    if batch[0] is items[0]
                    else torch.zeros(6, HIDDEN, device=device)
                )

            _, errors = mm_schedule._validate_per_item_embeddings(
                encode, items, encode(items), [4, 6], HIDDEN, device
            )
            assert calls == [2, 1, 1]
            result = synchronize_mm_embedding_errors(
                [(i, *error) for i, error in errors.items()], 2, device, [0, 1]
            )
            assert result.tolist() == [[1, 1, 4, 3], [1, 0, 0, 0]]
    finally:
        override.restore()
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "backend",
    [
        "gloo",
        pytest.param(
            "nccl",
            marks=pytest.mark.skipif(
                torch.version.hip is not None or torch.cuda.device_count() < 2,
                reason="requires two NVIDIA GPUs",
            ),
        ),
    ],
)
@pytest.mark.parametrize("malformed", ["rows", "width"])
def test_retry_and_error_consensus_across_real_ranks(tmp_path, backend, malformed):
    torch.multiprocessing.spawn(
        _distributed_embedding_validation,
        args=((tmp_path / "rendezvous").as_uri(), backend, malformed),
        nprocs=2,
        join=True,
    )


@pytest.mark.parametrize(
    "bad_output", ["short", "long", "empty", "extra", "width", "scalar"]
)
def test_bundled_malformed_output_never_enters_cache(bad_output):
    mm_schedule.init_mm_embedding_cache(1 << 20)
    item = _make_items()[0]
    outputs = {
        "short": torch.ones(3, HIDDEN),
        "long": torch.ones(5, HIDDEN),
        "empty": [],
        "extra": [torch.ones(4, HIDDEN), torch.ones(4, HIDDEN)],
        "width": torch.ones(4, HIDDEN + 1),
        "scalar": torch.tensor(1.0),
    }
    embedding, _, error = mm_schedule._get_chunked_embedding_full(
        Mock(return_value=outputs[bad_output]),
        [item],
        item.offsets,
        0,
        TOTAL_LEN,
        torch.zeros(TOTAL_LEN, dtype=torch.long),
        _CPU,
        HIDDEN,
    )
    assert error == (4, {"short": 3, "long": 5}.get(bad_output, -1))
    assert embedding.shape == (4, HIDDEN)
    assert torch.count_nonzero(embedding) == 0
    assert mm_schedule.embedding_cache.get([item.cache_key]) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# A long video: frame groups of GROUP_ROWS patch rows (4 patches per token), each
# preceded by a two-token timestamp, as Qwen3-VL lays them out.
GROUPS = 6
GROUP_ROWS = 16
VIDEO_OFFSETS = [(2 + 6 * k, 5 + 6 * k) for k in range(GROUPS)]
VIDEO_LEN = 2 + 6 * GROUPS
# Chunks of 7 tokens cut the frame groups at 20-23, 26-29 and 32-35.
VIDEO_CHUNKS = [(p, min(7, VIDEO_LEN - p)) for p in range(0, VIDEO_LEN, 7)]
CUT_GROUPS = 3


class _FrameGroupModel:
    """Rows map to tokens locally, so any frame-group split is exact."""

    video_frame_group_temporal_patches = 1

    def __init__(self):
        self.call_rows = []
        self.call_items = []

    def video_embedding_bytes_per_token(self):
        return HIDDEN * 4

    def get_video_feature(self, items):
        self.call_rows.append(sum(item.feature.shape[0] for item in items))
        self.call_items.append(len(items))
        self.last_output = torch.cat(
            [item.feature.reshape(-1, 4, HIDDEN).sum(dim=1) for item in items]
        )
        return self.last_output


def _make_video(seed=7, start=0, groups=GROUPS, rows=GROUP_ROWS):
    gen = torch.Generator().manual_seed(seed)
    span = rows // 4
    return MultimodalDataItem(
        modality=Modality.VIDEO,
        hash=4000 + seed,
        feature=torch.randn(groups * rows, HIDDEN, generator=gen),
        offsets=[
            (start + 2 + (span + 2) * k, start + 1 + span + (span + 2) * k)
            for k in range(groups)
        ],
        model_specific_data={"video_grid_thw": torch.tensor([[groups, rows // 4, 4]])},
    )


def _expected_video_rows(video, prefix_len, extend_len):
    tokens = video.feature.reshape(-1, 4, HIDDEN).sum(dim=1)
    positions = [p for start, end in video.offsets for p in range(start, end + 1)]
    rows = [
        tokens[i]
        for i, p in enumerate(positions)
        if prefix_len <= p < prefix_len + extend_len
    ]
    return torch.stack(rows) if rows else None


def _expected_request_rows(videos, prefix_len, extend_len):
    parts = [_expected_video_rows(v, prefix_len, extend_len) for v in videos]
    parts = [p for p in parts if p is not None]
    return torch.cat(parts) if parts else None


def _run_video_chunk(encode, videos, prefix_len, extend_len, owner_rid="r"):
    chunk, _, errors = mm_schedule._get_chunked_prefill_embedding(
        encode,
        list(videos),
        [0, len(videos)],
        [prefix_len],
        [extend_len],
        [[span for v in videos for span in v.offsets]],
        torch.zeros(extend_len, dtype=torch.long),
        embedding_dim=HIDDEN,
        owner_rids=None if owner_rid is None else [owner_rid],
    )
    assert not errors
    return chunk


def _run_video_chunks(encode, videos, chunks=VIDEO_CHUNKS, owner_rid="r"):
    return [
        _run_video_chunk(encode, videos, p, n, owner_rid=owner_rid) for p, n in chunks
    ]


@pytest.fixture(autouse=True)
def no_held_video_tails():
    mm_schedule.drop_held_video_tails()
    yield
    mm_schedule.drop_held_video_tails()


# The whole video's embedding takes 1536 bytes, a frame group's 256.
@pytest.mark.parametrize("cache_bytes", [0, 1024])
def test_a_long_video_encodes_each_frame_group_once(cache_bytes):
    """A video longer than a chunk whose embedding the cache rejects is encoded
    by frame group: each group once, a group cut by a chunk end included."""
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    model = _FrameGroupModel()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(model.get_video_feature, [video])

    _assert_chunks_equal(
        outs, [_expected_video_rows(video, p, n) for p, n in VIDEO_CHUNKS]
    )
    assert sum(model.call_rows) == GROUPS * GROUP_ROWS
    # A chunk of 7 tokens touches at most two frame groups.
    assert max(model.call_rows) <= 2 * GROUP_ROWS
    assert mm_schedule._held_video_tails == {}


def test_with_the_vit_graph_every_call_takes_the_same_number_of_frame_groups():
    """A call per shape captures a graph per shape: a remainder is encoded in a
    full pack of the video around it."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    video = _make_video()
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True),
    ):
        outs = _run_video_chunks(model.get_video_feature, [video])

    _assert_chunks_equal(
        outs, [_expected_video_rows(video, p, n) for p, n in VIDEO_CHUNKS]
    )
    per_call = mm_schedule._FRAME_GROUPS_PER_GRAPH_CALL
    assert set(model.call_rows) == {per_call * GROUP_ROWS}
    assert mm_schedule._held_video_tails == {}


@pytest.mark.parametrize("dp_encoder", [False, True])
def test_a_pack_reaches_each_encoder_shard_as_one_shorter_video(dp_encoder):
    """One item per frame group would take the tower's many-item path, which the
    whole video never takes; a data-parallel encoder still gets one per rank."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    video = _make_video()
    # Each chunk covers three whole frame groups.
    chunks = [(0, 20), (20, VIDEO_LEN - 20)]
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        get_mm().override(mm_enable_dp_encoder=dp_encoder),
        get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
    ):
        outs = _run_video_chunks(model.get_video_feature, [video], chunks=chunks)

    _assert_chunks_equal(outs, [_expected_video_rows(video, p, n) for p, n in chunks])
    assert model.call_rows == [3 * GROUP_ROWS] * 2
    assert model.call_items == [2 if dp_encoder else 1] * 2


@pytest.mark.parametrize("reason", ["no_owner", "over_the_size_cap"])
def test_a_cut_frame_group_is_encoded_on_both_sides_when_not_held(monkeypatch, reason):
    if reason == "over_the_size_cap":
        monkeypatch.setattr(mm_schedule, "_MAX_HELD_VIDEO_TAIL_BYTES", HIDDEN * 4 - 1)
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(
            model.get_video_feature,
            [video],
            owner_rid=None if reason == "no_owner" else "r",
        )

    _assert_chunks_equal(
        outs, [_expected_video_rows(video, p, n) for p, n in VIDEO_CHUNKS]
    )
    assert sum(model.call_rows) == (GROUPS + CUT_GROUPS) * GROUP_ROWS
    assert mm_schedule._held_video_tails == {}


def test_a_frame_group_longer_than_a_chunk_is_encoded_once():
    """The rest of a held group is held again while it runs past the next chunk."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    # Two groups of 16 tokens each, at 2-17 and 20-35; chunks of 5 tokens.
    video = _make_video(groups=2, rows=64)
    chunks = [(p, min(5, 36 - p)) for p in range(0, 36, 5)]
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(model.get_video_feature, [video], chunks=chunks)

    _assert_chunks_equal(outs, [_expected_video_rows(video, p, n) for p, n in chunks])
    assert model.call_rows == [64, 64]


@pytest.mark.parametrize(
    "interruption", ["another_owner", "another_chunk_start", "cache_flush"]
)
def test_a_held_tail_serves_only_its_owner_at_the_chunk_it_was_cut_for(
    interruption,
):
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        # Chunk [14, 21) cuts the group at 20-23 and holds its rows 21-23.
        _run_video_chunks(model.get_video_feature, [video], chunks=VIDEO_CHUNKS[:3])
        owner, start = "r", 21
        if interruption == "another_owner":
            owner = "other"
        elif interruption == "another_chunk_start":
            start = 22
        else:
            mm_schedule.clear_mm_embedding_cache()
        model.call_rows.clear()
        out = _run_video_chunk(
            model.get_video_feature, [video], start, 7, owner_rid=owner
        )

    _assert_chunks_equal([out], [_expected_video_rows(video, start, 7)])
    # The cut group is encoded again with the next one.
    assert model.call_rows == [2 * GROUP_ROWS]
    # Each owner now holds the group the chunk it ran cut, and r's first tail
    # survives only a chunk of another owner.
    held = {rid: t.chunk_start for rid, t in mm_schedule._held_video_tails.items()}
    if interruption == "another_owner":
        assert held == {"r": 21, "other": 28}
    else:
        assert held == {"r": start + 7}


def test_a_subclass_does_not_inherit_the_frame_group_declaration():
    """Only a class that declares frame groups itself was validated for them."""

    class _Subclass(_FrameGroupModel):
        pass

    mm_schedule.init_mm_embedding_cache(0)
    model = _Subclass()
    video = _make_video()
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(model.get_video_feature, [video])

    _assert_chunks_equal(
        outs, [_expected_video_rows(video, p, n) for p, n in VIDEO_CHUNKS]
    )
    assert model.call_rows == [GROUPS * GROUP_ROWS] * len(VIDEO_CHUNKS)


@pytest.mark.parametrize("partial_last", [False, True])
def test_complete_clips_share_one_eager_call_in_a_video_chunk(partial_last):
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    videos = [_make_video(seed=i, start=12 * i, groups=2) for i in range(5)]
    # Each clip has two spans at 2-5 and 8-11 relative to its start.
    length = 54 if partial_last else 60
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, length)

    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, length)])
    assert model.call_items == ([4, 1] if partial_last else [5])
    assert sum(model.call_rows) == (9 if partial_last else 10) * GROUP_ROWS


@pytest.mark.parametrize("groups", [(2, 2, 2, 2, 2), (2, 1, 2)])
def test_complete_clip_pack_keeps_hot_entries_and_returns_tower_storage(groups):
    mm_schedule.init_mm_embedding_cache(512)
    hot = _make_video(seed=42, groups=2)
    entry = mm_schedule.EmbeddingResult(embedding=torch.zeros(8, HIDDEN))
    assert mm_schedule.embedding_cache.set(hot.cache_key, entry)
    model = _FrameGroupModel()
    videos = [
        _make_video(seed=i, start=12 * i, groups=count)
        for i, count in enumerate(groups)
    ]
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 60)

    assert model.call_items == [len(groups)]
    assert mm_schedule.embedding_cache.get_single(hot.cache_key) is not None
    assert actual.data_ptr() == model.last_output.data_ptr()
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 60)])


@pytest.mark.parametrize("cached", [1, 2])
def test_complete_clip_pack_reuses_cached_single_patches(cached):
    mm_schedule.init_mm_embedding_cache(512)
    model = _FrameGroupModel()
    videos = [
        _make_video(seed=i, start=6 * i, groups=g) for i, g in enumerate((1, 1, 4))
    ]
    for clip in videos[:cached]:
        rows = _expected_video_rows(clip, 0, 12)
        assert mm_schedule.embedding_cache.set(
            clip.cache_key, mm_schedule.EmbeddingResult(embedding=rows)
        )
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 12)
    assert model.call_items == ([1] if cached == 1 else [])
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 12)])


@pytest.mark.parametrize("spatial", [(4, 4), (2, 8)])
def test_balanced_full_clips_share_one_dp_call(spatial):
    mm_schedule.init_mm_embedding_cache(512)
    hot = _make_video(seed=42, groups=2)
    entry = mm_schedule.EmbeddingResult(embedding=torch.zeros(8, HIDDEN))
    assert mm_schedule.embedding_cache.set(hot.cache_key, entry)
    model = _FrameGroupModel()
    videos = [_make_video(seed=i, start=12 * i, groups=2) for i in range(2)]
    videos[1].model_specific_data["video_grid_thw"] = torch.tensor([[2, *spatial]])
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
        get_mm().override(mm_enable_dp_encoder=True),
        get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 24)
    assert model.call_items == [2]
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 24)])


@pytest.mark.parametrize("cached", [False, True])
def test_partial_single_patch_reuses_rows_without_evicting_hot_entries(cached):
    mm_schedule.init_mm_embedding_cache(881 * HIDDEN * 4)
    hot = _make_video(seed=42, groups=1, rows=4)
    entry = mm_schedule.EmbeddingResult(embedding=torch.zeros(1, HIDDEN))
    assert mm_schedule.embedding_cache.set(hot.cache_key, entry)
    videos = [
        _make_video(groups=1, rows=3520),
        _make_video(seed=9, start=900, groups=2),
    ]
    if cached:
        rows = _expected_video_rows(videos[0], 0, 882)
        assert mm_schedule.embedding_cache.set(
            videos[0].cache_key, mm_schedule.EmbeddingResult(embedding=rows)
        )
    chunks = [(0, 256), (256, 256), (512, 256), (768, 114)]
    model = _FrameGroupModel()
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        get_mm().override(mm_enable_dp_encoder=True),
        get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
    ):
        actual = _run_video_chunks(model.get_video_feature, videos, chunks)

    _assert_chunks_equal(
        actual, [_expected_request_rows(videos, p, n) for p, n in chunks]
    )
    assert model.call_rows == ([] if cached else [3520])
    assert mm_schedule.embedding_cache.get_single(hot.cache_key) is not None
    assert (
        mm_schedule.embedding_cache.get_single(videos[0].cache_key) is not None
    ) == cached
    assert not mm_schedule._held_video_tails


@pytest.fixture
def two_rank_video_encoder(monkeypatch):
    # Both simulated ranks return the same row counts, so MAX preserves the flag.
    device_group = object()

    def reduce_flag(flag, op, group):
        assert op == torch.distributed.ReduceOp.MAX
        assert group is device_group
        assert flag.item() == 0

    monkeypatch.setattr(torch.distributed, "all_reduce", reduce_flag)
    with get_parallel().override(
        tp_size=2,
        attn_tp_size=2,
        moe_tp_size=2,
        attn_tp_group=SimpleNamespace(device_group=device_group),
    ):
        yield


def test_cold_short_clips_do_not_evict_hot_rows_in_a_split_dp_request(
    two_rank_video_encoder,
):
    mm_schedule.init_mm_embedding_cache(512)
    hot = _make_video(seed=42, groups=2)
    entry = mm_schedule.EmbeddingResult(embedding=torch.zeros(8, HIDDEN))
    assert mm_schedule.embedding_cache.set(hot.cache_key, entry)
    videos = [
        _make_video(seed=i, start=6 * i, groups=g) for i, g in enumerate((1, 1, 4))
    ]
    model = _FrameGroupModel()
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
        get_mm().override(mm_enable_dp_encoder=True),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 12)
    assert model.call_items == [2]
    assert mm_schedule.embedding_cache.get_single(hot.cache_key) is not None
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 12)])


def test_complete_long_clip_keeps_both_dp_shards_beside_short_clip(
    two_rank_video_encoder,
):
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    videos = [_make_video(seed=1, groups=16), _make_video(seed=2, start=96, groups=1)]
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
        get_mm().override(mm_enable_dp_encoder=True),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 102)
    assert model.call_items == [1, 2]
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 102)])


@pytest.mark.parametrize("tp", [1, 2])
def test_single_complete_clip_uses_available_encoder_shards_with_future_clip(tp):
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    videos = [_make_video(seed=i, start=12 * i, groups=2) for i in range(2)]
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
        get_mm().override(mm_enable_dp_encoder=True),
        get_parallel().override(tp_size=tp, attn_tp_size=tp, moe_tp_size=tp),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 12)

    assert model.call_items == [tp]
    if tp == 1:
        assert actual.data_ptr() == model.last_output.data_ptr()
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 12)])


@pytest.mark.parametrize("cache_bytes, split", [(2048, True), (3072, False)])
def test_whether_videos_fit_the_cache_is_judged_by_their_combined_entry(
    cache_bytes, split
):
    """The whole-video path caches a request's videos as one entry: two videos
    that each fit but not together would be encoded whole for every chunk."""
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    model = _FrameGroupModel()
    videos = [_make_video(seed=7), _make_video(seed=8, start=VIDEO_LEN)]
    chunks = [(p, min(7, 2 * VIDEO_LEN - p)) for p in range(0, 2 * VIDEO_LEN, 7)]
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_video_chunks(model.get_video_feature, videos, chunks=chunks)

    _assert_chunks_equal(
        outs, [_expected_request_rows(videos, p, n) for p, n in chunks]
    )
    if split:
        assert sum(model.call_rows) == 2 * GROUPS * GROUP_ROWS
    else:
        assert model.call_rows == [2 * GROUPS * GROUP_ROWS]


class _Unreadable:
    """A feature this rank does not hold: any read fails."""

    def __getattr__(self, name):
        raise AssertionError(f"the plan read feature.{name}")


@pytest.mark.parametrize("deferred", [False, True])
def test_the_plan_reads_no_feature(deferred):
    """Ranks that hold different feature states must plan alike, or their
    encoder collectives diverge."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    plans = []
    for feature_state in ("tensor", "unreadable"):
        video = _make_video()
        if deferred:
            video.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
        if feature_state == "unreadable":
            video.feature = _Unreadable()
        req_info = mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=[video],
            items_offset=list(video.offsets),
            extend_prefix_len=7,
            extend_seq_len=7,
        )
        with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
            plan = mm_schedule._plan_frame_groups(
                model.get_video_feature, req_info, owner_rid="r"
            )
        plans.append(None if plan is None else (plan.split, plan.chunk_start))

    assert plans[0] == plans[1]
    assert plans[0] == (None if deferred else ([True], 7))


def _held_tail(rid):
    mm_schedule._held_video_tails[rid] = mm_schedule._HeldVideoTail(
        item_key=b"k", group=0, chunk_start=1, epoch=0, rows=torch.zeros(1, HIDDEN)
    )


def _abort_without_session(req):
    Req.release_mm_inputs_on_abort(req)


def _abort_in_session(req):
    req.session = object()
    req._session_mm_items = []
    Req.release_mm_inputs_on_abort(req)


def _retract(req):
    Req.reset_for_retract(req)


def _finish(req):
    Scheduler._release_mm_inputs(MagicMock(), req)


@pytest.mark.parametrize(
    "request_exit", [_abort_without_session, _abort_in_session, _retract, _finish]
)
def test_every_request_exit_releases_only_its_own_held_tail(request_exit):
    """A tail is held between two chunks of one request; a request that stops
    prefilling there must not keep it, and must not touch another's."""
    _held_tail("r")
    _held_tail("other")
    req = MagicMock(
        rid="r",
        retraction_count=0,
        session=None,
        multimodal_inputs=None,
        input_embeds=None,
    )
    request_exit(req)
    assert set(mm_schedule._held_video_tails) == {"other"}


def test_closing_a_session_releases_its_turns_held_tails():
    _held_tail("turn")
    _held_tail("other")
    turn = MagicMock(rid="turn", multimodal_inputs=None)
    controller = MagicMock(
        sessions={"s": MagicMock(streaming=False, turns={"turn": turn})}
    )
    controller._has_live_readers.return_value = False
    SessionController._close(controller, "s")
    assert set(mm_schedule._held_video_tails) == {"other"}


def test_a_weight_update_drops_every_held_tail():
    _held_tail("r")
    epoch = mm_schedule._held_video_tail_epoch
    SchedulerWeightUpdaterManager.flush_cache_after_weight_update(
        MagicMock(), MagicMock(flush_cache=False), success=True, message=""
    )
    assert mm_schedule._held_video_tails == {}
    assert mm_schedule._held_video_tail_epoch == epoch + 1


class _RecordingCache(mm_schedule.MultiModalStaticCache):
    def __init__(self, max_size, log, names):
        super().__init__(max_size)
        self.log, self.names = log, names

    def set(self, mm_hash, embedding, *args, **kwargs):
        self.log.append(
            (
                "set",
                self.names.get(mm_hash, "combined"),
                len(args),
                tuple(sorted(kwargs)),
                tuple(embedding.embedding.shape),
            )
        )
        return super().set(mm_hash, embedding, *args, **kwargs)

    def free(self, mm_hash, *args, **kwargs):
        self.log.append(("free", self.names.get(mm_hash, "combined")))
        return super().free(mm_hash, *args, **kwargs)


class _IsolationModel:
    """Declares frame groups, so any reach of the new path into images shows."""

    video_frame_group_temporal_patches = 1

    def __init__(self, log, names, features):
        self.log, self.names, self.features = log, names, features

    def video_embedding_bytes_per_token(self):
        return HIDDEN * 4

    def encode(self, items):
        self.log.append(
            (
                "encode",
                tuple(
                    (
                        self.names[item.cache_key],
                        item.feature is self.features[item.cache_key],
                        tuple(sorted(item.model_specific_data)),
                    )
                    for item in items
                ),
            )
        )
        return torch.cat(
            [item.feature.reshape(-1, 4, HIDDEN).sum(dim=1) for item in items]
        )


def _image(seed, start, tokens):
    gen = torch.Generator().manual_seed(seed)
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        hash=5000 + seed,
        feature=torch.randn(4 * tokens, HIDDEN, generator=gen),
        offsets=[(start, start + tokens - 1)],
        model_specific_data={"image_grid_thw": torch.tensor([[1, tokens, 4]])},
    )


def test_images_and_short_videos_keep_main_calls_with_frame_groups_declared(
    monkeypatch,
):
    """With a model that declares frame groups and a patch cap below every
    item, the image and whole-video passes must make main's calls in main's
    order and return main's rows."""
    log = []
    first, second, third = _image(1, 1, 3), _image(2, 5, 2), _image(3, 2, 4)
    repeat = _image(1, 7, 3)
    video = _make_video(seed=9, groups=2)
    names = {
        first.cache_key: "first",
        second.cache_key: "second",
        third.cache_key: "third",
        video.cache_key: "video",
    }
    features = {item.cache_key: item.feature for item in (first, second, third, video)}
    model = _IsolationModel(log, names, features)
    monkeypatch.setattr(
        mm_schedule, "embedding_cache", _RecordingCache(1 << 20, log, names)
    )
    reconstruct = Mock(side_effect=AssertionError("reconstruct"))
    monkeypatch.setattr(MultimodalDataItem, "reconstruct", reconstruct)

    def run(items_per_req, sizes, prefixes, lens, offsets):
        log.append("pass")
        out, _, errors = mm_schedule._get_chunked_prefill_embedding(
            model.encode,
            list(items_per_req),
            sizes,
            prefixes,
            lens,
            offsets,
            torch.zeros(sum(lens), dtype=torch.long),
            embedding_dim=HIDDEN,
            owner_rids=[f"r{i}" for i in range(len(lens))],
        )
        assert not errors
        return out

    with (
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(1),
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(1),
    ):
        image_rows = run(
            [first, second, third, repeat],
            [0, 2, 4],
            [0, 0],
            [8, 10],
            [[(1, 3), (5, 6)], [(2, 5), (7, 9)]],
        )
        video_rows = run([video], [0, 1], [0], [14], [video.offsets])

    def rows(item):
        return item.feature.reshape(-1, 4, HIDDEN).sum(dim=1)

    torch.testing.assert_close(
        image_rows,
        torch.cat([rows(first), rows(second), rows(third), rows(first)]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(video_rows, rows(video), rtol=0, atol=0)
    assert log == [
        "pass",
        (
            "encode",
            (
                ("first", True, ("image_grid_thw",)),
                ("second", True, ("image_grid_thw",)),
                ("third", True, ("image_grid_thw",)),
            ),
        ),
        ("set", "first", 0, (), (3, HIDDEN)),
        ("set", "second", 0, (), (2, HIDDEN)),
        ("set", "third", 0, (), (4, HIDDEN)),
        "pass",
        ("encode", (("video", True, ("video_grid_thw",)),)),
        ("set", "combined", 0, (), (8, HIDDEN)),
    ]
    reconstruct.assert_not_called()

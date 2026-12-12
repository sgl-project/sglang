"""Unit tests for per-item DataEmbeddingFunc results in the chunked mm path.

A DataEmbeddingFunc may return either one combined [tokens, hidden] tensor or
one tensor per item (see mm_schedule.DataEmbeddingFunc). These tests assert the
two forms produce bitwise-identical chunked-prefill embeddings, and that the
per-item form yields cache entries that own their storage (a torch.split view
of the combined tensor pins the whole concatenated buffer).

CPU-only: exercises mm_schedule internals directly, no engine or GPU.
"""

from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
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
@pytest.mark.parametrize("cache_bytes", [0, 2 * 2 * 4, 4096])
def test_video_time_slices_encode_only_overlapping_misses(
    monkeypatch, per_request, cache_bytes
):
    monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
    monkeypatch.setattr(mm_schedule, "_is_xpu", False)
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    ac = torch.testing.assert_close

    def mk(val, h, w, off):
        g = {"video_grid_thw": torch.tensor([[1, h, w]])}
        f = torch.full((h * w, 2), val, dtype=torch.float32)
        return MultimodalDataItem(
            modality=Modality.VIDEO, offsets=[off], feature=f, model_specific_data=g
        )

    a, b, c = mk(1, 2, 4, (2, 3)), mk(2, 2, 4, (6, 7)), mk(3, 4, 4, (10, 13))
    shared_a = mk(1, 2, 4, (4, 5))
    assert shared_a.cache_key == a.cache_key
    calls = []

    def encode(items):
        calls.append([(i.cache_key, len(i.feature)) for i in items])
        return torch.cat([i.feature[::4] for i in items])

    def run(reqs, pfxs, lens):
        flat, sizes = [i for r in reqs for i in r], [0]
        for r in reqs:
            sizes.append(sizes[-1] + len(r))
        offs = [[i.offsets[0] for i in r] for r in reqs]
        ids = torch.zeros(sum(lens), dtype=torch.long)
        return mm_schedule._get_chunked_prefill_embedding(
            encode, flat, sizes, pfxs, lens, offs, ids
        )[0]

    def seen():
        return [e for batch in calls for e in batch]

    ka, kb, kc = (a.cache_key, 8), (b.cache_key, 8), (c.cache_key, 16)
    video = [a, b, c]
    ac(run([video, [shared_a]], [0, 4], [3, 1]), torch.ones(2, 2))
    assert seen() == [ka] * (2 if per_request and cache_bytes == 0 else 1)
    assert run([video], [4], [2]) is None  # Timestamps only, no vision rows.
    ac(run([video], [3], [1]), torch.ones(1, 2))
    n_hits = 3 if per_request and cache_bytes == 0 else 2 if cache_bytes == 0 else 1
    assert seen() == [ka] * n_hits
    calls.clear()
    # B displaces A when the cache holds only one 2-token slice.
    ac(run([video], [6], [1]), torch.full((1, 2), 2.0))
    ac(run([video], [3], [1]), torch.ones(1, 2))
    assert seen() == ([kb] if cache_bytes == 4096 else [kb, ka])

    calls.clear()
    mm_schedule.init_mm_embedding_cache(cache_bytes)
    ac(run([video], [0], [15]), torch.cat([i.feature[::4] for i in video]))
    assert calls == [[ka, kb, kc]]


def test_embed_mm_inputs_limits_pad_table_to_overlapping_slices(monkeypatch):
    mm_schedule.init_mm_embedding_cache(1 << 20)
    tokens, items, grid = [1], [], {"video_grid_thw": torch.tensor([[1, 2, 2]])}
    for i in range(64):
        tokens.append(2)
        s = len(tokens)
        tokens.extend([99, 99, 99, 99])
        it = MultimodalDataItem(
            modality=Modality.VIDEO, offsets=[(s, s + 3)],
            feature=torch.full((4, 2), float(i + 1), dtype=torch.float32), model_specific_data=grid,
        )
        it.set_pad_value(); items.append(it)
    mm = MultimodalInputs(mm_items=items, video_token_id=99)
    padded = mm_utils.pad_mm_tokens(array("q", tokens), mm)
    counts, real_sorted = [], mm_utils._sorted_pad_values_tensor
    monkeypatch.setattr(mm_utils, "_sorted_pad_values_tensor", lambda items, device: (counts.append(len(items)), real_sorted(items, device))[1])
    emb = torch.nn.Embedding(128, 2)
    model = SimpleNamespace(get_video_feature=lambda b: torch.cat([x.feature for x in b]))

    # Pure text/timestamp chunk [0, 2) overlaps zero video slices -> no pad table.
    mm_utils.embed_mm_inputs([mm], [0], [2], torch.tensor(list(padded[:2])), emb, model)
    assert counts == []

    # Chunk overlapping only slice 10 sorts only that 1 slice (4 pad values) and
    # reuses the overlap selection without rescanning in mm_schedule.
    s10, e10 = items[10].offsets[0]
    win = list(padded[s10 - 1 : e10 + 1])
    overlap_calls, count_calls, real_overlap = [0], [0], mm_schedule._item_overlap
    monkeypatch.setattr(mm_schedule, "_item_overlap", lambda *a, **kw: (overlap_calls.__setitem__(0, overlap_calls[0] + 1), real_overlap(*a, **kw))[1])
    monkeypatch.setattr(mm_schedule, "_count_mm_tokens_in_extend", lambda *a, **kw: (count_calls.__setitem__(0, count_calls[0] + 1), 0)[1])
    for per_request in (False, True):
        monkeypatch.setattr(mm_schedule, "_is_hip", per_request)
        counts.clear(); overlap_calls[0] = count_calls[0] = 0
        chunk_ids = torch.tensor(win, dtype=torch.long)
        embeds, _ = mm_utils.embed_mm_inputs([mm], [s10 - 1], [5], chunk_ids, emb, model)
        assert counts == [1] and overlap_calls[0] == 64 and count_calls[0] == 0
        assert chunk_ids.tolist() == [2, 99, 99, 99, 99]
        torch.testing.assert_close(embeds[1:], torch.full((4, 2), 11.0))

    # Non-first PP rank placeholder restoration also limits pad table to overlap.
    counts.clear()
    pp_ids = torch.tensor(win, dtype=torch.long)
    mm_utils._fill_mm_placeholder_token_ids_from_pad_values(pp_ids, [mm], [s10 - 1], [5])
    assert counts == [1] and pp_ids.tolist() == [2, 99, 99, 99, 99]

    # Appended multi-span short clip after a split video larger than cache: a chunk
    # touching only the short clip encodes & caches just that clip without calling
    # _item_overlap on the multi-span item or re-encoding the 64 earlier slices.
    def mk_vid(offs, val, rows=4):
        it = MultimodalDataItem(
            modality=Modality.VIDEO, offsets=offs, feature=torch.full((rows, 2), val),
            model_specific_data={"video_grid_thw": torch.tensor([[len(offs), 2, 2]])},
        )
        it.set_pad_value(); return it

    c0 = len(tokens) + 1
    tokens.extend([2, 99, 99, 2, 99, 99])
    short_clip = mk_vid([(c0, c0 + 1), (c0 + 3, c0 + 4)], 77.0)
    mixed_mm = MultimodalInputs(mm_items=items + [short_clip], video_token_id=99)
    mixed_padded = mm_utils.pad_mm_tokens(array("q", tokens), mixed_mm)
    mm_schedule.init_mm_embedding_cache(64)  # holds short_clip (32B), not all 64 slices
    enc_calls = []
    mixed_model = SimpleNamespace(
        get_video_feature=lambda b: (enc_calls.append(list(b)), torch.cat([x.feature for x in b]))[1]
    )
    overlap_calls[0] = 0
    for off in (c0, c0 + 3):
        out, _ = mm_utils.embed_mm_inputs(
            [mixed_mm], [off], [2], torch.tensor(list(mixed_padded[off : off + 2])), emb, mixed_model
        )
        torch.testing.assert_close(out, torch.full((2, 2), 77.0))
    assert enc_calls == [[short_clip]] and overlap_calls[0] == 128

    # Mixed single-span (S, T) + multi-span (A, B) whole videos keep stable cache keys
    # across boundary-straddling chunks and preserve exact prompt token order (CUDA & HIP).
    ws, wa = mk_vid([(1, 2)], 2.0, rows=2), mk_vid([(4, 5), (7, 8)], 3.0)
    wb, wt = mk_vid([(10, 11), (13, 14)], 4.0), mk_vid([(16, 17)], 5.0, rows=2)
    w_toks = [1, 99, 99, 2, 99, 99, 2, 99, 99, 2, 99, 99, 2, 99, 99, 2, 99, 99]
    w_mm = MultimodalInputs(mm_items=[ws, wa, wb, wt], video_token_id=99)
    w_pad = mm_utils.pad_mm_tokens(array("q", w_toks), w_mm)
    for is_hip in (False, True):
        monkeypatch.setattr(mm_schedule, "_is_hip", is_hip)
        mm_schedule.init_mm_embedding_cache(96); enc_calls.clear()
        outs = [mm_utils.embed_mm_inputs([w_mm], [p], [6], torch.tensor(list(w_pad[p : p + 6])), emb, mixed_model)[0] for p in (0, 6, 12)]
        assert enc_calls == [[ws], [wa, wb], [wt]]
        torch.testing.assert_close(outs[0][[1, 2, 4, 5]], torch.tensor([[2.0, 2.0], [2.0, 2.0], [3.0, 3.0], [3.0, 3.0]]))
        torch.testing.assert_close(outs[2][[1, 2, 4, 5]], torch.tensor([[4.0, 4.0], [4.0, 4.0], [5.0, 5.0], [5.0, 5.0]]))
        full_out, _ = mm_utils.embed_mm_inputs([w_mm], [0], [18], torch.tensor(list(w_pad)), emb, mixed_model)
        assert enc_calls == [[ws], [wa, wb], [wt]]
        torch.testing.assert_close(full_out[[1, 4, 10, 16]], torch.tensor([[2.0, 2.0], [3.0, 3.0], [4.0, 4.0], [5.0, 5.0]]))

    # Interleaved [A, S, B] uses request-level fallback (even on an S-only chunk) so cache stays warm.
    ia, is_, ib = mk_vid([(1, 2), (8, 9)], 3.0), mk_vid([(11, 12)], 2.0, rows=2), mk_vid([(14, 15), (18, 19)], 4.0)
    i_toks = [1, 99, 99] + [2] * 5 + [99, 99, 2, 99, 99, 2, 99, 99, 2, 2, 99, 99] + [2] * 4
    i_mm = MultimodalInputs(mm_items=[ia, is_, ib], video_token_id=99)
    i_pad = mm_utils.pad_mm_tokens(array("q", i_toks), i_mm)
    mm_schedule.init_mm_embedding_cache(80); enc_calls.clear()
    for p, l in ((0, 8), (10, 3), (8, 8), (16, 8)):
        mm_utils.embed_mm_inputs([i_mm], [p], [l], torch.tensor(list(i_pad[p : p + l])), emb, mixed_model)
    assert enc_calls == [[ia, is_, ib]]
    # Inactive item with offsets=None alongside an active single-span item must not raise.
    none_it = MultimodalDataItem(modality=Modality.VIDEO, offsets=None, feature=torch.zeros((2, 2)))
    mm_schedule._get_chunked_prefill_embedding(mixed_model.get_video_feature, [none_it, ws], [0, 2], [0], [4], [[(1, 2)]], torch.zeros(4, dtype=torch.long), overlapping_per_req=[[(1, ws, 2)]])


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


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

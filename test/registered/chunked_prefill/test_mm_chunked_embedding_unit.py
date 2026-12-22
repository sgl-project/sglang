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
from unittest.mock import MagicMock, Mock

import pytest
import torch

from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.multimodal.evs import EVSEmbeddingResult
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
    return sum(end - start + 1 for start, end in item.offsets)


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
                encoder, items, prefix_len, extend_len, _CPU, owner="req"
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
            encoder,
            items,
            ITEM_OFFSETS,
            prefix_len,
            extend_len,
            input_ids,
            _CPU,
            owner="req",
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
    mm_schedule._get_chunked_embedding_by_item(
        _encoder_list, items, 0, TOTAL_LEN, _CPU, owner="req"
    )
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
            _encoder_tensor, items, 0, TOTAL_LEN, _CPU, owner="req"
        )
    else:
        request = mm_schedule.PerImageRequestInfo(
            req_idx=0,
            items=items,
            items_offset=ITEM_OFFSETS,
            extend_prefix_len=0,
            extend_seq_len=TOTAL_LEN,
            owner="req",
        )
        embeddings = mm_schedule._batch_encode_per_image_misses(
            _encoder_tensor, [request], _CPU
        )
        chunks = mm_schedule._assemble_per_image_chunk(
            req_info=request, hash_to_embedding=embeddings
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
        owner_rids=["req"],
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
        encoder, items, 0, TOTAL_LEN, _CPU, owner="req"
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
            owner="req",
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
            owner_rids=["req"],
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
        owner_rids=[f"req{i}" for i in range(num_requests)],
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


# Chunks split the second and fourth frames.
VIDEO_RUNS = ((2, 5), (7, 10), (12, 15), (17, 20))
RUNS_VIDEO_LEN = 24
RUNS_VIDEO_CHUNKS = [(0, 9), (9, 9), (18, 6)]
VIDEO_TOKENS = sum(end - start + 1 for start, end in VIDEO_RUNS)
PATHS = ["full", "batched", "per_request"]


def _media_item(hash_=77, modality=Modality.VIDEO, offsets=VIDEO_RUNS):
    return MultimodalDataItem(
        modality=modality, hash=hash_, feature=torch.zeros(1), offsets=list(offsets)
    )


def _path_item(monkeypatch, path):
    monkeypatch.setattr(mm_schedule, "_is_hip", path == "per_request")
    if path == "full":
        return _media_item()
    if path == "batched":
        return _media_item(offsets=[(3, 18)])
    return _media_item(modality=Modality.AUDIO)


def test_pruned_video_is_encoded_once_per_request():
    mm_schedule.init_mm_embedding_cache(0)
    prompt = [1, 0, 0, 4, 5, 0, 0, 0, 9, 10, 0, 0, 12, 13]
    item = MultimodalDataItem(
        modality=Modality.VIDEO,
        hash=5,
        feature=torch.zeros(1),
        offsets=[(1, 2), (5, 7), (10, 11)],
        model_specific_data={"pre_chunked_input_ids": prompt},
    )
    rows = torch.arange(7 * HIDDEN, dtype=torch.float32).reshape(7, HIDDEN)
    encoder = Mock(
        return_value=EVSEmbeddingResult(embedding=rows, num_tokens_per_frame=[1, 4, 2])
    )

    outs = [
        mm_schedule._get_chunked_embedding_full(
            encoder,
            [item],
            item.offsets,
            start,
            length,
            torch.tensor(prompt[start : start + length]),
            _CPU,
            owner="req",
        )
        for start, length in [(0, 4), (4, 5), (9, 5)]
    ]

    encoder.assert_called_once()
    assert [chunk.shape[0] for chunk, _ in outs] == [1, 4, 2]
    assert torch.equal(torch.cat([chunk for chunk, _ in outs]), rows)
    pad = item.pad_value
    assert outs[0][1].tolist() == [1, pad, 4, 5]
    assert outs[1][1].tolist() == [pad, pad, pad, pad, 9]
    assert outs[2][1].tolist() == [10, pad, pad, 12, 13]
    assert not mm_schedule._prefill_rows


@pytest.mark.parametrize("path", PATHS)
def test_item_is_encoded_once_per_request(monkeypatch, path):
    mm_schedule.init_mm_embedding_cache(0)
    item = _path_item(monkeypatch, path)
    expected = _item_embedding(item)
    encoder = Mock(
        return_value=expected.reshape(4, 4, HIDDEN) if path == "full" else expected
    )

    chunks, owners = [], []
    for prefix_len, extend_len in RUNS_VIDEO_CHUNKS:
        chunks.append(_run_video_chunk(encoder, [item], prefix_len, extend_len))
        owners.append(set(mm_schedule._prefill_rows))

    encoder.assert_called_once()
    sizes = [6, 9, 1] if path == "batched" else [6, 7, 3]
    assert [chunk.shape[0] for chunk in chunks] == sizes
    assert torch.equal(torch.cat(chunks), expected)
    assert owners == [{"r"}, {"r"}, set()]
    assert not any(
        isinstance(value, mm_schedule._PrefillRows)
        for value in item.model_specific_data.values()
    )


@pytest.mark.parametrize("path", ["full", "batched"])
def test_embedding_evicted_between_chunks_is_not_encoded_again(monkeypatch, path):
    mm_schedule.init_mm_embedding_cache(1 << 30)
    item = _path_item(monkeypatch, path)
    encoder = Mock(side_effect=_encoder_tensor)

    chunks = [_run_video_chunk(encoder, [item], *RUNS_VIDEO_CHUNKS[0])]
    (kept,) = mm_schedule._prefill_rows["r"].values()
    (cached,) = mm_schedule.embedding_cache.mm_cache.values()
    assert kept.first_row == 0
    assert kept.result.embedding is cached.embedding
    mm_schedule.embedding_cache.clear()
    chunks += _run_video_chunks(encoder, [item], RUNS_VIDEO_CHUNKS[1:])

    encoder.assert_called_once()
    assert torch.equal(torch.cat(chunks), _item_embedding(item))
    assert not mm_schedule._prefill_rows


def test_rows_in_a_buffer_the_encoder_reuses_are_copied():
    # The next encoder call overwrites the same slice.
    mm_schedule.init_mm_embedding_cache(1 << 30)
    buffer = torch.empty(2 * VIDEO_TOKENS, HIDDEN)

    def encode(items):
        buffer[:VIDEO_TOKENS] = _item_embedding(items[0])
        return buffer[:VIDEO_TOKENS]

    item, other = _media_item(), _media_item(78)
    chunks = [_run_video_chunk(encode, [item], *RUNS_VIDEO_CHUNKS[0]).clone()]
    (kept,) = mm_schedule._prefill_rows["r"].values()
    (cached,) = mm_schedule.embedding_cache.mm_cache.values()
    assert kept.result.embedding is cached.embedding
    _run_video_chunk(encode, [other], 0, RUNS_VIDEO_LEN)
    chunks += _run_video_chunks(encode, [item], RUNS_VIDEO_CHUNKS[1:])

    assert torch.equal(torch.cat(chunks), _item_embedding(item))


class _Prefetch(mm_schedule.PrefetchedEmbeddingFunc):
    def __init__(self, item, rid="r"):
        self.held = {item.cache_key: _item_embedding(item)}
        self.rid = rid

    def __call__(self, items):
        raise AssertionError("encoded an item the prefetch holds")

    def has_prefetched(self):
        return bool(self.held)

    def prefetched(self, item_key, token_count):
        return self.held.get(item_key)

    def holds_for(self, rid, item_key):
        return rid == self.rid and item_key in self.held


@pytest.mark.parametrize("path", ["batched", "per_request"])
def test_rows_the_prefetch_holds_are_not_copied(monkeypatch, path):
    mm_schedule.init_mm_embedding_cache(0)
    item = _path_item(monkeypatch, path)
    prefetch = _Prefetch(item)

    chunks = []
    for prefix_len, extend_len in RUNS_VIDEO_CHUNKS:
        chunks.append(_run_video_chunk(prefetch, [item], prefix_len, extend_len))
        assert not mm_schedule._prefill_rows

    assert torch.equal(torch.cat(chunks), _item_embedding(item))


@pytest.mark.parametrize("path", ["batched", "per_request"])
def test_page_held_for_another_request_survives_its_release(monkeypatch, path):
    mm_schedule.init_mm_embedding_cache(0)
    item = _path_item(monkeypatch, path)
    prefetch = _Prefetch(item, rid="other")

    chunks = [_run_video_chunk(prefetch, [item], *RUNS_VIDEO_CHUNKS[0])]
    prefetch.held.clear()
    chunks += _run_video_chunks(prefetch, [item], RUNS_VIDEO_CHUNKS[1:])

    assert torch.equal(torch.cat(chunks), _item_embedding(item))
    assert not mm_schedule._prefill_rows


def test_page_held_for_the_request_twice_keeps_no_rows():
    mm_schedule.init_mm_embedding_cache(0)
    first, second = _media_item(offsets=[(3, 18)]), _media_item(offsets=[(22, 37)])
    prefetch = _Prefetch(first)

    chunks = []
    for prefix_len, extend_len in ((0, 30), (30, 10)):
        chunks.append(
            _run_video_chunk(prefetch, [first, second], prefix_len, extend_len)
        )
        assert not mm_schedule._prefill_rows

    expected = _item_embedding(first)
    assert torch.equal(torch.cat(chunks), torch.cat([expected, expected]))


def test_request_that_starts_over_is_encoded_again():
    mm_schedule.init_mm_embedding_cache(0)
    item = _media_item()
    encoder = Mock(side_effect=_encoder_tensor)

    _run_video_chunk(encoder, [item], *RUNS_VIDEO_CHUNKS[0])
    chunks = _run_video_chunks(encoder, [item], RUNS_VIDEO_CHUNKS)

    assert encoder.call_count == 2
    assert torch.equal(torch.cat(chunks), _item_embedding(item))
    assert not mm_schedule._prefill_rows


def test_same_image_twice_in_a_request_reads_its_own_rows():
    mm_schedule.init_mm_embedding_cache(0)
    first, second = _media_item(offsets=[(3, 18)]), _media_item(offsets=[(22, 37)])
    encoder = Mock(side_effect=_encoder_tensor)

    chunks = []
    for prefix_len, extend_len in ((0, 9), (9, 20), (29, 11)):
        chunks.append(
            _run_video_chunk(encoder, [first, second], prefix_len, extend_len)
        )
        if prefix_len == 0:
            (kept,) = mm_schedule._prefill_rows["r"].values()
            assert kept.first_row > 0

    expected = _item_embedding(first)
    assert torch.equal(torch.cat(chunks), torch.cat([expected, expected]))
    assert encoder.call_count == 2
    assert not mm_schedule._prefill_rows


@pytest.mark.parametrize("path", PATHS)
def test_kept_rows_are_not_served_to_another_request(monkeypatch, path):
    # The second request starts farther along after a longer prefix hit.
    mm_schedule.init_mm_embedding_cache(0)
    continuing, other = _path_item(monkeypatch, path), _path_item(monkeypatch, path)
    expected = _item_embedding(continuing)
    encode = Mock(side_effect=[expected, expected + 1])

    chunks = [_run_video_chunk(encode, [continuing], *RUNS_VIDEO_CHUNKS[0])]
    _run_video_chunk(encode, [other], 12, RUNS_VIDEO_LEN - 12, owner_rid="other")
    chunks += _run_video_chunks(encode, [continuing], RUNS_VIDEO_CHUNKS[1:])

    assert encode.call_count == 2
    assert torch.equal(torch.cat(chunks), expected)
    assert not mm_schedule._prefill_rows


def test_kept_rows_hit_skips_the_cache():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    item = _media_item()
    encoder = Mock(side_effect=_encoder_tensor)
    cache = mm_schedule.embedding_cache

    chunks = [_run_video_chunk(encoder, [item], *RUNS_VIDEO_CHUNKS[0])]
    (cache_hash,) = cache.mm_cache
    cache.clear()
    colliding = mm_schedule.EmbeddingResult(embedding=torch.zeros(3, HIDDEN))
    cache.set(cache_hash, colliding)
    cache.get = Mock(wraps=cache.get)
    chunks += _run_video_chunks(encoder, [item], RUNS_VIDEO_CHUNKS[1:])

    cache.get.assert_not_called()
    assert cache.mm_cache[cache_hash] is colliding
    encoder.assert_called_once()
    assert torch.equal(torch.cat(chunks), _item_embedding(item))
    assert not mm_schedule._prefill_rows


def test_keeping_rows_leaves_the_cache_order_alone():
    mm_schedule.init_mm_embedding_cache(1 << 30)
    items = [
        _media_item(11, Modality.AUDIO, [(2, 3), (10, 11)]),
        _media_item(12, Modality.AUDIO, [(6, 7)]),
    ]

    mm_schedule._get_chunked_prefill_embedding(
        _encoder_list,
        items,
        [0, 2],
        [0],
        [9],
        [[(2, 3), (6, 7), (10, 11)]],
        torch.zeros(1, dtype=torch.long),
        owner_rids=["req"],
    )

    assert list(mm_schedule.embedding_cache.mm_cache) == [
        item.cache_key for item in items
    ]
    assert len(mm_schedule._prefill_rows["req"]) == 1


def test_first_row_out_of_range_is_an_error():
    rows = torch.zeros(4, HIDDEN)
    with pytest.raises(AssertionError):
        mm_schedule.get_embedding_chunk(rows, 0, 9, VIDEO_RUNS, first_row=12)
    with pytest.raises(AssertionError):
        mm_schedule._slice_item_chunk(
            rows, _media_item(offsets=[(3, 18)]), 3, 9, first_row=12
        )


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
    chunk, _ = mm_schedule._get_chunked_prefill_embedding(
        encode,
        list(videos),
        [0, len(videos)],
        [prefix_len],
        [extend_len],
        [[span for v in videos for span in v.offsets]],
        torch.zeros(extend_len, dtype=torch.long),
        owner_rids=None if owner_rid is None else [owner_rid],
    )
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
    assert model.call_rows == [GROUPS * GROUP_ROWS]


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


def test_cold_short_clips_do_not_evict_hot_rows_in_a_split_dp_request():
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
        get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
    ):
        actual = _run_video_chunk(model.get_video_feature, videos, 0, 12)
    assert model.call_items == [2]
    assert mm_schedule.embedding_cache.get_single(hot.cache_key) is not None
    _assert_chunks_equal([actual], [_expected_request_rows(videos, 0, 12)])


def test_complete_long_clip_keeps_both_dp_shards_beside_short_clip():
    mm_schedule.init_mm_embedding_cache(0)
    model = _FrameGroupModel()
    videos = [_make_video(seed=1, groups=16), _make_video(seed=2, start=96, groups=1)]
    with (
        mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        mm_schedule.envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False),
        mm_schedule.envs.SGLANG_MM_VIT_MAX_PATCHES_PER_CALL.override(None),
        get_mm().override(mm_enable_dp_encoder=True),
        get_parallel().override(tp_size=2, attn_tp_size=2, moe_tp_size=2),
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


def _ranks(tp_size):
    return get_parallel().override(
        tp_size=tp_size, attn_tp_size=tp_size, moe_tp_size=tp_size
    )


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("deferred", [False, True])
def test_the_plan_reads_no_feature(deferred, tp_size):
    """Ranks that hold different feature states must plan alike, or their
    encoder collectives diverge. Only one GPU splits a deferred video."""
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
        with (
            _ranks(tp_size),
            mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8),
        ):
            plan = mm_schedule._plan_frame_groups(
                model.get_video_feature, req_info, owner_rid="r"
            )
        plans.append(None if plan is None else (plan.split, plan.chunk_start))

    assert plans[0] == plans[1]
    assert plans[0] == (None if deferred and tp_size > 1 else ([True], 7))


def _held_tail(rid):
    mm_schedule._held_video_tails[rid] = mm_schedule._HeldVideoTail(
        item_key=b"k", group=0, chunk_start=1, epoch=0, rows=torch.zeros(1, HIDDEN)
    )
    mm_schedule._prefill_rows[rid] = {("item",): object()}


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
    assert set(mm_schedule._prefill_rows) == {"other"}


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
    assert set(mm_schedule._prefill_rows) == {"other"}


def test_a_weight_update_drops_every_held_tail():
    _held_tail("r")
    epoch = mm_schedule._held_video_tail_epoch
    SchedulerWeightUpdaterManager.flush_cache_after_weight_update(
        MagicMock(), MagicMock(flush_cache=False), success=True, message=""
    )
    assert mm_schedule._held_video_tails == {}
    assert mm_schedule._held_video_tail_epoch == epoch + 1
    assert not mm_schedule._prefill_rows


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
        out, _ = mm_schedule._get_chunked_prefill_embedding(
            model.encode,
            list(items_per_req),
            sizes,
            prefixes,
            lens,
            offsets,
            torch.zeros(sum(lens), dtype=torch.long),
            owner_rids=[f"r{i}" for i in range(len(lens))],
        )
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


class _DeferredFeature:
    """A transport proxy: only reconstruct turns it into the tensor."""

    def __init__(self, tensor):
        self.tensor = tensor


class _DeferringFrameGroupModel(_FrameGroupModel):
    video_frame_group_temporal_patches = 1

    def get_video_feature(self, items):
        # The whole-video path materializes a deferred feature in the model.
        for item in items:
            if isinstance(item.feature, _DeferredFeature):
                item.feature = item.feature.tensor
        return super().get_video_feature(items)


def _deferred(video):
    # A deferred item arrives hashed; its proxy cannot be hashed.
    video.set_pad_value()
    video.feature = _DeferredFeature(video.feature)
    video.model_specific_data[DEFER_CUDA_IPC_FEATURE_RECONSTRUCTION_KEY] = True
    return video


@pytest.fixture
def copies(monkeypatch):
    """(item hash, chunk index) of each copy `MultimodalDataItem.reconstruct` made."""
    log = {"chunk": None, "copies": []}

    def reconstruct(item, target_device, ipc_consumer_count=1):
        assert isinstance(item.feature, _DeferredFeature)
        log["copies"].append((item.hash, log["chunk"]))
        item.feature = item.feature.tensor

    monkeypatch.setattr(mm_schedule, "CudaIpcTensorTransportProxy", _DeferredFeature)
    monkeypatch.setattr(MultimodalDataItem, "reconstruct", reconstruct)
    # The copy targets the current GPU, which a CPU-only run does not have.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    return log


def _run_logged_chunks(copies, model, videos, chunks):
    outs = []
    for index, (prefix_len, extend_len) in enumerate(chunks):
        copies["chunk"] = index
        outs.append(
            _run_video_chunk(model.get_video_feature, videos, prefix_len, extend_len)
        )
    return outs


@pytest.mark.parametrize("tp_size", [1, 2])
def test_a_deferred_video_is_split_and_copied_once_only_on_one_gpu(copies, tp_size):
    """On one GPU the encoding rank is this one: the video is copied at its first
    chunk and encoded by frame group. On several, it keeps the whole-video path."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _DeferringFrameGroupModel()
    video = _make_video()
    expected = [_expected_video_rows(video, p, n) for p, n in VIDEO_CHUNKS]
    video = _deferred(video)
    with _ranks(tp_size), mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_logged_chunks(copies, model, [video], VIDEO_CHUNKS)

    _assert_chunks_equal(outs, expected)
    if tp_size == 1:
        assert copies["copies"] == [(video.hash, 0)]
        assert sum(model.call_rows) == GROUPS * GROUP_ROWS
        assert max(model.call_rows) <= 2 * GROUP_ROWS
    else:
        assert copies["copies"] == []
        assert model.call_rows == [GROUPS * GROUP_ROWS]


@pytest.mark.parametrize("leading_video_cached", [False, True])
def test_deferred_videos_are_copied_at_the_first_chunk_of_their_request(
    copies, leading_video_cached
):
    """Every deferred video of a split request is copied at its first processed
    chunk, releasing its transport lease as the whole-video path does, including
    a leading video that a radix hit covers."""
    mm_schedule.init_mm_embedding_cache(0)
    model = _DeferringFrameGroupModel()
    videos = [_make_video(seed=7), _make_video(seed=8, start=VIDEO_LEN)]
    end = 2 * VIDEO_LEN
    # A radix hit covers the first video: prefill starts at the second.
    first = VIDEO_LEN if leading_video_cached else 0
    chunks = [(p, min(7, end - p)) for p in range(first, end, 7)]
    expected = [_expected_request_rows(videos, p, n) for p, n in chunks]
    videos = [_deferred(v) for v in videos]
    with mm_schedule.envs.SGLANG_MM_VIDEO_SPLIT_MIN_TOKENS.override(8):
        outs = _run_logged_chunks(copies, model, videos, chunks)

    _assert_chunks_equal(outs, expected)
    assert copies["copies"] == [(v.hash, 0) for v in videos]
    assert sum(model.call_rows) <= 2 * GROUPS * GROUP_ROWS

"""QSA indexer selection on FlashInfer's SM90 kernels (--qsa-indexer-backend).

The FlashInfer path must select blocks of the same scores as the TileLang + SGLang
top-k path for prefill (in row chunks) and decode / target verify (rows of a request
sharing one page table), and replay under a CUDA graph with new inputs. Selections
are compared as per-row score multisets: both top-ks break exact ties at the cutoff
arbitrarily (ReLU sums are often exactly zero)."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention.qsa import flashinfer_indexer
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module
from sglang.srt.layers.attention.qsa.mqa import (
    HAS_TILELANG,
    tilelang_qsa_mqa_decode,
    tilelang_qsa_mqa_prefill,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not is_sm90_supported()
    or not HAS_TILELANG
    or flashinfer_indexer._flashinfer_ops() is None,
    reason="SM90 with TileLang and FlashInfer's SM90 DSA indexer backend only",
)

HEAD_DIM = 128
NUM_Q_HEADS = 4
DECODE_Q_HEADS = 8  # decode q is zero-padded to the TileLang kernel's width
RATIO = 4
BLOCK_TOPK = 512
PAGE_SIZE = 16


def _indexer(use_flashinfer):
    return SimpleNamespace(
        token_topk=2048,
        compress_ratio=RATIO,
        block_topk=BLOCK_TOPK,
        index_n_heads=NUM_Q_HEADS,
        use_flashinfer_indexer=use_flashinfer,
    )


def _assert_same_picks(picked, reference, scores, lengths, starts=None):
    """Each row picks the blocks of the same scores; returns rows past the cut."""
    longer = 0
    for row in range(picked.shape[0]):
        length = int(lengths[row])
        start = 0 if starts is None else int(starts[row])
        sets = []
        for out in (picked, reference):
            blocks = out[row][out[row] >= 0].long()
            assert blocks.numel() == min(length, BLOCK_TOPK), row
            assert torch.unique(blocks).numel() == blocks.numel(), row
            assert not blocks.numel() or int(blocks.max()) < length, row
            sets.append(scores[row, start + blocks].sort().values)
        assert torch.equal(sets[0], sets[1]), row
        longer += length > BLOCK_TOPK
    return longer


@pytest.mark.parametrize(
    "lengths, rows_per_request, budget_rows",
    [
        ([700, 3000, 1500], 37, None),  # row chunks straddle requests
        ([5000, 2600], 200, 64),  # several equal chunks of 64-row tiles
    ],
)
def test_prefill_selection_matches_tilelang(lengths, rows_per_request, budget_rows):
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    k = torch.randn(offsets[-1], 1, HEAD_DIM, generator=gen).bfloat16().to(device)
    starts, ends = [], []
    for req, n in enumerate(lengths):
        for i in range(rows_per_request):
            # The first row of a request sees no complete block yet.
            visible = 0 if i == 0 else max(1, n * (i + 1) // rows_per_request)
            starts.append(offsets[req])
            ends.append(offsets[req] + visible)
    starts = torch.tensor(starts, dtype=torch.int32, device=device)
    ends = torch.tensor(ends, dtype=torch.int32, device=device)
    rows = starts.numel()
    q = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen).bfloat16().to(device)
    row_lengths = ends - starts
    seq_lens = torch.where(row_lengths > 0, row_lengths * RATIO, 2)
    positions = (seq_lens - 1).long()
    width = max(lengths)
    budget = qsa_indexer_module._QSA_PREFILL_LOGITS_BUDGET_BYTES
    if budget_rows is not None:
        budget = budget_rows * (width + 64) * 4

    def select(enabled, defer):
        return QSAIndexer.select_prefill_tokens(
            _indexer(enabled),
            q,
            k,
            starts,
            ends,
            positions,
            seq_lens,
            max_row_keys=width,
            defer_expansion=defer,
        )

    # Blocks the FlashInfer path returned per call; their order is arbitrary, so
    # the expanded output is checked against the same call's blocks.
    calls = []
    fi_select = flashinfer_indexer.select_prefill_blocks

    def record(*args):
        calls.append(fi_select(*args))
        return calls[-1]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(qsa_indexer_module, "_QSA_PREFILL_LOGITS_BUDGET_BYTES", budget)
        mp.setattr(flashinfer_indexer, "select_prefill_blocks", record)
        flashinfer_blocks = select(True, defer=True)
        flashinfer_tokens = select(True, defer=False)
    assert len(calls) == 2, "the FlashInfer path did not run"
    reference = select(False, defer=True)
    assert flashinfer_blocks.shape == (rows, BLOCK_TOPK)

    scores = tilelang_qsa_mqa_prefill(q, k, starts, ends)
    assert _assert_same_picks(flashinfer_blocks, reference, scores, row_lengths, starts)
    expanded = qsa_indexer_module.expand_qsa_block_indices(
        calls[1],
        positions,
        seq_lens,
        compress_ratio=RATIO,
        token_topk=2048,
    )
    assert torch.equal(flashinfer_tokens, expanded)


def _decode_case(requests, rows_per_request, max_pages, seed, device):
    """Per-row page tables and compressed lengths of target-verify-like rows: the
    rows of a request are consecutive positions over one shuffled page table."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pages = requests * max_pages + 1
    cache = (
        torch.randn(pages, PAGE_SIZE, 1, HEAD_DIM, generator=gen).bfloat16().to(device)
    )
    perm = torch.randperm(pages - 1, generator=gen)[: requests * max_pages] + 1
    tables = perm.view(requests, max_pages).to(torch.int32)
    max_len = max_pages * PAGE_SIZE
    last = torch.randint(BLOCK_TOPK // 2, max_len + 1, (requests,), generator=gen)
    last[0] = max_len
    offsets = torch.arange(rows_per_request) - (rows_per_request - 1)
    lengths = (last.unsqueeze(1) + offsets).clamp(min=0).to(torch.int32)
    rows = requests * rows_per_request
    q = torch.zeros(rows, DECODE_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16)
    q[:, :NUM_Q_HEADS] = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen)
    table = tables.repeat_interleave(rows_per_request, dim=0)
    return (
        q.to(device),
        cache,
        table.to(device),
        lengths.view(-1).to(device),
        max_len,
    )


def _select_decode(enabled, q, cache, table, lengths, max_len, rows_per_request):
    rows = q.shape[0]
    return QSAIndexer.select_decode_tokens(
        _indexer(enabled),
        q,
        cache,
        table,
        lengths,
        max_len,
        torch.zeros(rows, dtype=torch.long, device=q.device),
        lengths * RATIO,
        defer_expansion=True,
        rows_per_request=rows_per_request,
    )


@pytest.mark.parametrize(
    "requests, rows_per_request, max_pages",
    [(4, 4, 256), (5, 1, 200)],  # verify rows sharing a page table; one row each
)
def test_decode_selection_matches_tilelang(requests, rows_per_request, max_pages):
    device = torch.device("cuda")
    q, cache, table, lengths, max_len = _decode_case(
        requests, rows_per_request, max_pages, seed=3, device=device
    )
    args = (q, cache, table, lengths, max_len, rows_per_request)
    flashinfer_blocks = _select_decode(True, *args)
    reference = _select_decode(False, *args)
    scores = tilelang_qsa_mqa_decode(q[:, :NUM_Q_HEADS], cache, table, lengths, max_len)
    assert _assert_same_picks(flashinfer_blocks, reference, scores, lengths)


def test_decode_cuda_graph_replays_new_inputs():
    """Captured once, the FlashInfer decode path selects for new lengths, page
    tables and queries exactly as it does eagerly."""
    device = torch.device("cuda")
    requests, rows_per_request, max_pages = 8, 4, 96
    q, cache, table, lengths, max_len = _decode_case(
        requests, rows_per_request, max_pages, seed=1, device=device
    )
    static = (q.clone(), table.clone(), lengths.clone())

    def run():
        return _select_decode(
            True,
            static[0],
            cache,
            static[1],
            static[2],
            max_len,
            rows_per_request,
        )

    run()  # compile and warm up outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    for seed in (5, 9):
        q2, _, table2, lengths2, _ = _decode_case(
            requests, rows_per_request, max_pages, seed=seed, device=device
        )
        static[0].copy_(q2)
        static[1].copy_(table2)
        static[2].copy_(lengths2)
        graph.replay()
        eager = _select_decode(
            True, q2, cache, table2, lengths2, max_len, rows_per_request
        )
        scores = tilelang_qsa_mqa_decode(
            q2[:, :NUM_Q_HEADS], cache, table2, lengths2, max_len
        )
        assert _assert_same_picks(captured.clone(), eager, scores, lengths2)


def test_fp8_cache_keeps_the_tilelang_path():
    """FlashInfer's SM90 scorer reads bf16 keys only."""
    q = torch.zeros(8, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    fp8_cache = torch.zeros(4, PAGE_SIZE, 1, HEAD_DIM, device="cuda").to(
        torch.float8_e4m3fn
    )
    table = torch.zeros(8, 4, dtype=torch.int32, device="cuda")
    assert not flashinfer_indexer.decode_supported(
        q, fp8_cache, table, BLOCK_TOPK, NUM_Q_HEADS
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))

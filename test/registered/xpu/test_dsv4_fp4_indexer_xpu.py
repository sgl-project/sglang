"""XPU FP4 indexer and candidate-indexer contracts.

The XPU V4.1 prefill indexer under a TP row shard: every rank scores its
share of the rows and the all-gathered selections equal the replicated run."""

import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks, full_topk
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.srt.layers.attention.dsv4.v41_indexer.types import (
    RowShard,
    request_row_segments,
)
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU required")

DEVICE = "xpu"
ROWS, HEADS, HEAD_DIM, MAX_POS = 3, 4, 128, 16


def _selector():
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
    from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector

    return TopKSelector(DSATopKBackend.SGL_KERNEL)


def test_xpu_candidate_prefill_and_decode(monkeypatch):
    import sgl_kernel

    from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks

    storage = torch.empty((3, 4352), dtype=torch.uint8)
    codes = (torch.arange(64) % 7 + 1) * 17
    storage[:, :4096] = (
        codes.to(torch.uint8).reshape(1, 64, 1).expand(3, 64, 64).reshape(3, 4096)
    )
    storage[:, 4096:] = 127
    cache = storage.to(DEVICE).view(3, 64, 1, 68)
    query = torch.full((2, 1, 32, 64), 0x22, dtype=torch.int8, device=DEVICE)
    scales = torch.full((2, 1, 32), 0x7F7F7F7F, dtype=torch.int32, device=DEVICE)
    weights = torch.ones((2, 32), dtype=torch.float32, device=DEVICE)
    positions = torch.tensor([9, 4], device=DEVICE)
    lengths = torch.tensor([10, 5], dtype=torch.int32, device=DEVICE)
    pages = torch.tensor([[2], [1]], dtype=torch.int32, device=DEVICE)
    out = torch.empty((2, 3), dtype=torch.int32, device=DEVICE)
    raw = torch.empty_like(out)

    def reset_outputs():
        out.fill_(-1)
        raw.fill_(-1)

    pool = SimpleNamespace(page_size=64, get_index_k_page_size=lambda ratio: 64)
    backend = dense_blocks.DenseBlocksBackend(
        token_to_kv_pool=pool,
        req_to_token=None,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        use_deep_gemm_publish=False,
        use_deep_gemm_consume=False,
        selector=_selector(),
    )
    prefill = SimpleNamespace(
        positions=positions,
        seq_lens_cpu=[10, 5],
        rows_per_request=[1, 1],
        row_shard=None,
        compress_ratio=1,
        indexer=object(),
        x=torch.empty((2, 1), device=DEVICE),
        q_lora=None,
        freqs_cis=None,
        kv_page_table=pages,
        layer_id=0,
        out_raw_indices=raw,
        out_page_indices=out,
        reset_outputs=reset_outputs,
    )
    metadata = SimpleNamespace(
        rows_per_request=1,
        page_table=pages,
        compressed_seq_lens=lengths,
        max_compressed_seq_len=10,
        compressed_page_size=64,
    )
    decode = SimpleNamespace(
        positions=positions,
        paged_metadata=metadata,
        out_page_indices=out,
        reset_outputs=reset_outputs,
    )
    prepared = SimpleNamespace(q_fp4=query, q_sf=scales, weights=weights, k_cache=cache)
    monkeypatch.setattr(
        dense_blocks,
        "index_q_and_weights",
        lambda **kwargs: (query.squeeze(1), scales.squeeze(1), weights),
    )
    monkeypatch.setattr(dense_blocks, "get_index_k_cache", lambda **kwargs: cache)
    monkeypatch.setattr(
        dense_blocks, "get_deep_gemm_decode_data", lambda *args: prepared
    )

    def check_output():
        assert sorted(out[0].cpu().tolist()) == [132, 133, 134]
        assert sorted(out[1].cpu().tolist()) == [66, 67, 68]

    with patch.object(
        sgl_kernel, "topk_among_blocks", wraps=sgl_kernel.topk_among_blocks
    ) as topk:
        published = backend.publish_prefill(prefill)
        assert set(published.blocks[0].cpu().tolist()) == {1, 2}
        assert set(published.blocks[1].cpu().tolist()) == {0, 1}
        assert sorted(raw[0].cpu().tolist()) == [4, 5, 6]
        check_output()
        backend.consume_prefill(prefill, published)
        check_output()
        prefill.out_page_indices = None
        backend.consume_prefill(prefill, published)
        assert sorted(raw[0].cpu().tolist()) == [4, 5, 6]
        published = backend.publish_decode(decode)
        assert set(published.blocks[0].cpu().tolist()) == {1, 2}
        check_output()
        backend.consume_decode(decode, published)
        check_output()
        assert topk.call_count >= 8

        out = torch.empty((4, 3), dtype=torch.int32, device=DEVICE)
        raw = torch.empty_like(out)
        prepared.q_fp4 = query.repeat(2, 1, 1, 1)
        prepared.q_sf = scales.repeat(2, 1, 1)
        prepared.weights = weights.repeat(2, 1)
        metadata.rows_per_request = 2
        metadata.page_table = torch.tensor(
            [[2], [2], [1], [1]], dtype=torch.int32, device=DEVICE
        )
        metadata.compressed_seq_lens = torch.tensor(
            [0, 2, 9, 10], dtype=torch.int32, device=DEVICE
        )
        decode.positions = torch.tensor([0, 1, 8, 9], device=DEVICE)
        decode.out_page_indices = out
        published = backend.publish_decode(decode)
        assert out[0].cpu().tolist() == [-1, -1, -1]
        assert sorted(out[1].cpu().tolist()) == [-1, 128, 129]
        backend.consume_decode(decode, published)
        assert out[0].cpu().tolist() == [-1, -1, -1]
        assert sorted(out[1].cpu().tolist()) == [-1, 128, 129]


def test_xpu_candidate_blocks_ignore_logits_past_length():
    """The XPU indexer leaves logits past each row's length unset (no masking
    pass); candidate selection must not pick from them, even when they hold
    huge values or NaN."""
    from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
        select_candidate_block_ids,
    )

    g = torch.Generator().manual_seed(0)
    rows, width, block_size, topk_blocks = 6, 77, 8, 3
    lengths = torch.tensor([[0], [1], [8], [9], [40], [77]])
    scores = torch.randn(rows, width, generator=g)
    past = torch.arange(width)[None, :] >= lengths
    masked = scores.masked_fill(past, -torch.inf)
    for garbage in (1e30, float("nan")):
        unset = scores.masked_fill(past, garbage)
        got = select_candidate_block_ids(
            unset.to(DEVICE), lengths.to(DEVICE), topk_blocks, block_size
        )
        want = select_candidate_block_ids(masked, lengths, topk_blocks, block_size)
        assert [set(r) - {-1} for r in got.cpu().tolist()] == [
            set(r) - {-1} for r in want.tolist()
        ], garbage

    num_blocks = (width + block_size - 1) // block_size
    all_blocks = select_candidate_block_ids(
        unset.to(DEVICE), lengths.to(DEVICE), num_blocks, block_size
    )
    ids = torch.arange(num_blocks, dtype=torch.int32, device=DEVICE).expand(rows, -1)
    visible_blocks = (lengths.to(DEVICE) + block_size - 1) // block_size
    expected = torch.where(ids < visible_blocks, ids, -1)
    assert torch.equal(all_blocks, expected)


def test_xpu_sparse_candidate_consumer_matches_dense(monkeypatch):
    """Scoring only the published blocks must pick the same positions as the dense
    consumer's top-k among those blocks: padding entries, blocks past a row's valid
    count and the partial last block's tail (stale slots in the sparse logits) are
    never picked, and each row lists its picks before its -1 padding."""
    import sgl_kernel

    from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
        select_candidate_block_ids,
    )
    from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks

    g = torch.Generator().manual_seed(0)
    block_size, topk_blocks, topk, page_size = 8, 5, 16, 128
    lengths = torch.tensor([0, 1, 7, 13, 40, 41, 77, 200], dtype=torch.int32)
    rows, width = lengths.numel(), int(lengths.max())
    # Distinct integers are exact in bf16, so no ties decide the top-k.
    scores = torch.stack(
        [torch.randperm(256, generator=g)[:width].float() for _ in range(rows)]
    ).to(DEVICE)
    lengths = lengths.to(DEVICE)
    blocks = select_candidate_block_ids(
        scores, lengths[:, None], topk_blocks, block_size
    )
    pages = torch.stack([torch.randperm(4, generator=g) for _ in range(rows)]).to(
        DEVICE, torch.int32
    )

    def sparse_logits(
        *,
        q_fp4,
        kv_cache,
        weights,
        seq_lens,
        block_tables,
        sparse_block_ids,
        sparse_block_size,
    ):
        lens, ids, size = seq_lens, sparse_block_ids, sparse_block_size
        positions = ids.long()[:, :, None] * size + torch.arange(size, device=DEVICE)
        positions = positions.flatten(1)
        logits = scores.gather(1, positions.clamp(0, width - 1)).to(torch.bfloat16)
        # Stale slots and unwritten entries hold anything, NaN included.
        stale = (positions >= lens[:, None]) | (positions < 0)
        return logits.masked_fill(stale, float("nan"))

    monkeypatch.setattr(sgl_kernel, "fp4_paged_sparse_mqa_logits", sparse_logits)
    backend = dense_blocks.DenseBlocksBackend(
        token_to_kv_pool=None,
        req_to_token=None,
        candidate_topk_blocks=topk_blocks,
        candidate_block_size=block_size,
        use_deep_gemm_publish=False,
        use_deep_gemm_consume=False,
        selector=_selector(),
    )
    out_pages = torch.full((rows, topk), -2, dtype=torch.int32, device=DEVICE)
    out_raw = torch.full_like(out_pages, -2)
    backend._xpu_sparse_consume(
        q=torch.empty((rows, 1), device=DEVICE),
        scales=torch.empty((rows, 1), device=DEVICE),
        weights=torch.empty((rows, 1), device=DEVICE),
        lengths=lengths,
        cache=torch.empty((1, page_size, 1, 68), dtype=torch.uint8, device=DEVICE),
        page_table=pages,
        page_size=page_size,
        out_pages=out_pages,
        out_raw=out_raw,
        published_blocks=blocks,
        topk=topk,
    )

    want = sgl_kernel.topk_among_blocks(scores, lengths, blocks, topk, block_size)
    for row in range(rows):
        expected = sorted(p for p in want[row].tolist() if p >= 0)
        raw = out_raw[row].tolist()
        count = len(expected)
        assert sorted(raw[:count]) == expected, row
        assert raw[count:] == [-1] * (topk - count), row
        slots = [
            int(pages[row, p // page_size]) * page_size + p % page_size
            for p in raw[:count]
        ]
        assert out_pages[row].tolist() == slots + [-1] * (topk - count), row


def test_fp4_index_q_layout_matches_consumers():
    """C4Indexer.compute_q on XPU returns this op's outputs; the indexer consumers
    take an int8 payload and one packed int32 ue8m0 scale per (token, head)."""
    from sgl_kernel import fused_q_indexer_rope_hadamard_fp4_quant

    torch.manual_seed(0)
    # The kernel reads the rope cache as real float32 [MAX_POS, 64].
    freqs_cis = torch.randn(MAX_POS, 32, dtype=torch.complex64, device=DEVICE)
    q = torch.randn(ROWS, HEADS, HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    weight = torch.randn(ROWS, HEADS, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.randint(0, MAX_POS, (ROWS,), device=DEVICE)

    # The wrapper allocates the outputs; a uint8 q_fp4 once failed the
    # consumers' "q_fp4 must be int8" check.
    (q_fp4, q_scale), weights = fused_q_indexer_rope_hadamard_fp4_quant(
        q, weight, 0.25, freqs_cis, positions
    )

    # Callers consume the CUDA kernel's layout: int8 payload and one packed
    # int32 ue8m0 scale per (token, head).
    assert q_fp4.dtype == torch.int8
    assert q_fp4.shape == (ROWS, HEADS, HEAD_DIM // 2)
    assert q_scale.dtype == torch.int32
    assert q_scale.shape == (ROWS, HEADS)
    assert weights.dtype == torch.float32
    assert weights.shape == (ROWS, HEADS, 1)
    # The kernel actually wrote: ue8m0 exponent bytes are never all zero for
    # gaussian inputs, and the fused weights must be finite.
    assert q_scale.view(torch.uint8).count_nonzero() > 0
    assert torch.isfinite(weights).all()


TOPK = 4
TOPK_BLOCKS = 3
POOL = SimpleNamespace(page_size=64, get_index_k_page_size=lambda ratio: 16)


class ThreadGroup:
    """An all-gather across threads that each play one rank."""

    def __init__(self, world: int):
        self.parts = [None] * world
        self.barrier = threading.Barrier(world)

    def bind(self, rank: int):
        group = self

        class Rank:
            def all_gather_into_tensor(self, out, local):
                group.parts[rank] = local.clone()
                group.barrier.wait()
                out.copy_(torch.cat(group.parts))
                group.barrier.wait()

        return Rank()


def _inputs(rows_per_request, *, shard=None):
    rows = sum(rows_per_request)
    x = torch.arange(rows, dtype=torch.float32)[:, None]

    def reset():
        out_raw.fill_(-1)
        out_pages.fill_(-1)

    out_raw = torch.full((rows, TOPK), -1, dtype=torch.int32)
    out_pages = torch.full((rows, TOPK), -1, dtype=torch.int32)
    return SimpleNamespace(
        x=x,
        q_lora=None,
        freqs_cis=None,
        indexer=None,
        positions=torch.arange(rows) * 4 + 3,
        compress_ratio=4,
        seq_lens_cpu=[4 * n for n in rows_per_request],
        rows_per_request=list(rows_per_request),
        req_pool_indices=torch.arange(len(rows_per_request)),
        # The extend page table has one row per query row.
        kv_page_table=torch.repeat_interleave(
            torch.arange(len(rows_per_request)) * 100, torch.tensor(rows_per_request)
        )[:, None],
        layer_id=0,
        out_raw_indices=out_raw,
        out_page_indices=out_pages,
        row_shard=shard,
        reset_outputs=reset,
    )


def _fake_q(*, indexer, x, q_lora, freqs_cis, positions):
    return x, x + 0.5, x[:, 0]


def _row_selection(q, pages, lengths):
    """A deterministic stand-in for logits + top-k: depends on every input."""
    base = q.reshape(q.shape[0], -1)[:, :1].to(torch.int32)
    return base * 1000 + pages[:, :1].to(torch.int32) + lengths[:, None] * 7


def _run_ranks(world, rows_per_request, run):
    """``run(inputs)`` on every rank with a row shard; the gathered outputs."""
    group = ThreadGroup(world)
    results, errors = [None] * world, []

    def rank_main(rank):
        try:
            shard = RowShard(
                group=group.bind(rank), rank=rank, world=world, row_align=2
            )
            inputs = _inputs(rows_per_request, shard=shard)
            results[rank] = (run(inputs), inputs)
        except BaseException as e:  # surface failures from the threads
            errors.append(e)
            group.barrier.abort()

    threads = [threading.Thread(target=rank_main, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


class TestRequestRowSegments(CustomTestCase):
    def test_segments_clip_requests_to_the_share(self):
        segments = list(request_row_segments([3, 0, 4, 2], slice(2, 7)))
        self.assertEqual(segments, [(0, 2, 3), (2, 3, 7)])

    def test_empty_share(self):
        self.assertEqual(list(request_row_segments([3, 4], slice(7, 7))), [])


class TestXpuFullTopKRowShard(CustomTestCase):
    def run_indexer(self, inputs):
        indexer = FullTopKIndexer(
            token_to_kv_pool=POOL,
            req_to_token=None,
            use_deep_gemm_prefill=False,
            use_deep_gemm_decode=False,
            selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
        )

        def fake_topk(
            *, q_fp4, seq_lens, page_tables, out_page_indices, out_raw_indices, **_
        ):
            selection = _row_selection(q_fp4, page_tables, seq_lens).expand(-1, TOPK)
            out_raw_indices.copy_(selection)
            out_page_indices.copy_(selection + 1)

        indexer._xpu_logits_and_topk = fake_topk
        indexer._xpu_topk_prefill(inputs)
        return inputs.out_raw_indices.clone(), inputs.out_page_indices.clone()

    @patch.object(full_topk, "get_index_k_cache", lambda **kw: None)
    @patch.object(full_topk, "expand_index_page_table", lambda t, **kw: t)
    @patch.object(full_topk, "index_q_and_weights", _fake_q)
    def test_sharded_selections_match_replicated(self):
        for world, rows_per_request in [(2, [5, 6]), (4, [9, 1, 7]), (4, [3])]:
            with self.subTest(world=world, rows=rows_per_request):
                expected = self.run_indexer(_inputs(rows_per_request))
                for got, _ in _run_ranks(world, rows_per_request, self.run_indexer):
                    for g, e in zip(got, expected):
                        self.assertTrue(torch.equal(g, e))


class TestXpuDenseBlocksRowShard(CustomTestCase):
    def backend(self):
        backend = DenseBlocksBackend(
            token_to_kv_pool=POOL,
            req_to_token=None,
            candidate_topk_blocks=TOPK_BLOCKS,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
        )

        def fake_rows(
            *,
            q,
            lengths,
            page_table,
            max_len,
            out_pages,
            out_raw,
            published_blocks,
            **_,
        ):
            pub, po, ro = published_blocks, out_pages, out_raw
            selection = _row_selection(q, page_table, lengths)
            if pub is not None:
                selection = selection + pub[:, :1]
            ro.copy_(selection.expand(-1, TOPK))
            po.copy_(selection.expand(-1, TOPK) + 1)
            if pub is None:
                width = min(TOPK_BLOCKS, -(-max_len // backend.block_size))
                return (selection + 2).expand(-1, width)
            return None

        backend._xpu_paged_rows = fake_rows
        return backend

    def publish_and_consume(self, inputs):
        backend = self.backend()
        published = backend._xpu_prefill_impl(inputs, None)
        publish_out = inputs.out_raw_indices.clone()
        backend._xpu_prefill_impl(inputs, published)
        return (
            published.blocks.clone(),
            publish_out,
            inputs.out_raw_indices.clone(),
            inputs.out_page_indices.clone(),
        )

    @patch.object(dense_blocks, "get_index_k_cache", lambda **kw: None)
    @patch.object(dense_blocks, "expand_index_page_table", lambda t, **kw: t)
    @patch.object(dense_blocks, "index_q_and_weights", _fake_q)
    def test_sharded_publish_and_consume_match_replicated(self):
        for world, rows_per_request in [(2, [5, 6]), (4, [9, 1, 7])]:
            with self.subTest(world=world, rows=rows_per_request):
                expected = self.publish_and_consume(_inputs(rows_per_request))
                for got, _ in _run_ranks(
                    world, rows_per_request, self.publish_and_consume
                ):
                    for g, e in zip(got, expected):
                        self.assertTrue(torch.equal(g, e))


def test_repeat_by_counts_matches_repeat_interleave():
    """Both XPU branches (repeat_interleave for short runs, searchsorted for long
    ones) equal repeat_interleave, with empty runs at the start, middle and end."""
    from sglang.srt.utils.device import repeat_by_counts

    values = torch.arange(10, 15, device=DEVICE)
    for counts in ([3, 0, 2, 0, 1], [0, 0, 4, 1, 0], [32768, 0, 0, 0, 0], [0] * 5):
        want = torch.repeat_interleave(values.cpu(), torch.tensor(counts))
        for size in (sum(counts), None):
            got = repeat_by_counts(
                values, torch.tensor(counts, device=DEVICE), output_size=size
            )
            assert torch.equal(got.cpu(), want), (counts, size)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

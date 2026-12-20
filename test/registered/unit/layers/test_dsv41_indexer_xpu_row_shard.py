"""The XPU V4.1 prefill indexer under a TP row shard: every rank scores its
share of the rows and the all-gathered selections equal the replicated run."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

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

        def fake_topk(q, scales, weights, lens, cache, pages, max_len, size, po, ro):
            selection = _row_selection(q, pages, lens).expand(-1, TOPK)
            ro.copy_(selection)
            po.copy_(selection + 1)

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

        def fake_rows(q, s, w, lens, cache, pages, max_len, size, po, ro, pub):
            selection = _row_selection(q, pages, lens)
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


if __name__ == "__main__":
    unittest.main()

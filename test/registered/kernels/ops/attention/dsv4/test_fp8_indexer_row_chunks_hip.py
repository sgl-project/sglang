"""HIP DeepSeek-V4 FP8 C4 indexer: logits from the pooled block, in row chunks.

`_aiter_fp8_paged_mqa_logits` scores into the pooled logits block the FP4
indexer uses, and `forward_c4_indexer` splits an eager forward too large for
that block into row chunks, each reduced to top-k before the next reuses it.
"""

import contextlib
import unittest
from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.kernels.ops.attention.dsv4.fp4_indexer_hip as fp4_indexer_hip
import sglang.srt.layers.attention.dsv4.indexer as indexer
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")

# DeepSeek-V4-Flash C4 indexer: 64 heads of 128 dims pick the top 512 keys from
# 64-slot pages, each page 64 x 128 FP8 values followed by their 64 fp32 scales.
HEADS, HEAD_DIM, TOPK, PAGE = 64, 128, 512, 64


def _make_case(*, request_rows, request_pages, seed):
    """The last request_rows[r] prefill rows of request r, whose context fills
    request_pages[r] pages of a shuffled index-K pool; row i of a request sees
    its first context - rows + i + 1 keys."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    width = max(request_pages)
    pool_pages = sum(request_pages)
    pages = torch.randperm(pool_pages, device="cuda", generator=gen).to(torch.int32)
    tables, lens = [], []
    for rows, num_pages, first in zip(
        request_rows, request_pages, [0, *accumulate(request_pages)]
    ):
        table = torch.zeros(width, dtype=torch.int32, device="cuda")
        table[:num_pages] = pages[first : first + num_pages]
        tables.append(table.expand(rows, -1))
        context = num_pages * PAGE
        lens.append(
            torch.arange(
                context - rows + 1, context + 1, dtype=torch.int32, device="cuda"
            )
        )
    values = torch.randn(
        (pool_pages, PAGE * HEAD_DIM), device="cuda", generator=gen
    ).to(indexer.FP8_DTYPE)
    scales = torch.rand((pool_pages, PAGE), device="cuda", generator=gen) + 0.5
    num_rows = sum(request_rows)
    return SimpleNamespace(
        page_table=torch.cat(tables).contiguous(),
        c4_lens=torch.cat(lens),
        kv_cache=torch.cat([values.view(torch.uint8), scales.view(torch.uint8)], 1),
        q=torch.randn((num_rows, HEADS, HEAD_DIM), device="cuda", generator=gen).to(
            indexer.FP8_DTYPE
        ),
        weights=torch.randn((num_rows, HEADS, 1), device="cuda", generator=gen),
    )


class _Backend(indexer.C4IndexerBackendMixin):
    """`forward_c4_indexer` past its Q / weight projections and compressor: the
    FP8 queries, head weights and index-K pool are given."""

    def __init__(self, case):
        super().__init__()
        num_rows = case.q.shape[0]
        self.case = case
        self.hisparse_coordinator = None
        self.token_to_kv_pool = SimpleNamespace(
            get_index_k_with_scale_buffer=lambda layer_id: case.kv_cache
        )
        self.forward_metadata = SimpleNamespace(
            indexer_metadata=PagedIndexerMetadata(
                page_size=256,
                compressed_page_size=PAGE,
                page_table=case.page_table,
                compressed_seq_lens=case.c4_lens,
                use_topk_v2=self.dsa_topk_backend.should_use_topk_v2(),
            ),
            core_metadata=SimpleNamespace(
                positions=torch.zeros(num_rows, dtype=torch.int64, device="cuda"),
                c4_sparse_page_indices=torch.full(
                    (num_rows, TOPK), -1, dtype=torch.int32, device="cuda"
                ),
                c4_sparse_raw_indices=None,
            ),
        )

    def _forward_prepare_normal(self, **kwargs):
        return self.case.q, self.case.weights

    def select(self) -> torch.Tensor:
        """The paged top-k pick of every row, written by `forward_c4_indexer`."""
        x = torch.empty((self.case.q.shape[0], 1), device="cuda")
        self.forward_c4_indexer(
            x=x,
            q_lora=x,
            c4_indexer=SimpleNamespace(
                use_fp4_indexer=False, layer_id=0, index_topk=TOPK
            ),
            forward_batch=SimpleNamespace(forward_mode=ForwardMode.EXTEND),
        )
        return self.forward_metadata.core_metadata.c4_sparse_page_indices


@contextlib.contextmanager
def _logits_block(elems: int):
    """A pooled logits block of `elems` fp32, created on first use."""
    with (
        patch.object(fp4_indexer_hip, "_LOGITS_BUDGET_ELEMS", elems),
        patch.dict(fp4_indexer_hip._LOGITS_POOL, clear=True),
    ):
        yield


@contextlib.contextmanager
def _scoring_calls(keep_logits: bool):
    """Each FP8 scoring call's rows and logits address, and with keep_logits a
    copy of its logits: the next call overwrites the pooled block."""
    calls = []
    score = indexer._aiter_fp8_paged_mqa_logits

    def record(q_fp8, *args):
        logits = score(q_fp8, *args)
        calls.append(
            SimpleNamespace(
                rows=q_fp8.shape[0],
                ptr=logits.data_ptr(),
                logits=logits.clone() if keep_logits else None,
            )
        )
        return logits

    with patch.object(indexer, "_aiter_fp8_paged_mqa_logits", record):
        yield calls


def _picked_keys(page_indices: torch.Tensor) -> torch.Tensor:
    """Each row's picks in index order: the top-k leaves them unordered."""
    return page_indices.sort(dim=1).values


def _pooled_block() -> torch.Tensor:
    (block,) = fp4_indexer_hip._LOGITS_POOL.values()
    return block


@unittest.skipUnless(is_hip(), "the FP8 C4 indexer scores with AITER on HIP")
class TestFp8IndexerRowChunks(CustomTestCase):
    def test_row_chunks_match_one_pass(self):
        """Rows are scored and reduced independently, so splitting a forward into
        row chunks must pick the same keys from the same logits as one pass."""
        case = _make_case(request_rows=[20, 4, 13], request_pages=[24, 4, 16], seed=0)
        num_rows, width = case.page_table.shape[0], case.page_table.shape[1] * PAGE

        with _logits_block(num_rows * width), _scoring_calls(True) as calls:
            one_pass = _Backend(case).select().clone()
        self.assertEqual([call.rows for call in calls], [num_rows])
        expected_logits = calls[0].logits

        with _logits_block(5 * width + 7), _scoring_calls(True) as calls:
            chunked = _Backend(case).select()
            block = _pooled_block()
        self.assertEqual([call.rows for call in calls], [5] * 7 + [2])
        self.assertEqual({call.ptr for call in calls}, {block.data_ptr()})

        picked = _picked_keys(one_pass)
        self.assertTrue(torch.equal(_picked_keys(chunked), picked))
        scored = torch.arange(width, device="cuda") < case.c4_lens.unsqueeze(1)
        chunked_logits = torch.cat([call.logits for call in calls])
        self.assertTrue(torch.equal(chunked_logits[scored], expected_logits[scored]))
        # Every row picks min(context, top-k) distinct keys.
        self.assertTrue(torch.equal((picked >= 0).sum(1), case.c4_lens.clamp(max=TOPK)))
        repeated = (picked[:, 1:] == picked[:, :-1]) & (picked[:, 1:] >= 0)
        self.assertFalse(repeated.any())

    def test_long_context_peak_stays_within_the_block(self):
        """The last 2048 prefill rows of a 256K-token request make a 512 MiB logits
        rectangle; scored in chunks, the forward's scratch peak is the 32 MiB block."""
        case = _make_case(request_rows=[2048], request_pages=[1024], seed=1)
        num_rows, width = case.page_table.shape[0], case.page_table.shape[1] * PAGE
        block_elems = 8 * 2**20
        backend = _Backend(case)

        with _logits_block(block_elems), _scoring_calls(False) as calls:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            backend.select()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - base
        rows_per_chunk = block_elems // width
        self.assertEqual(
            [call.rows for call in calls],
            [rows_per_chunk] * (num_rows // rows_per_chunk),
        )
        self.assertGreaterEqual(num_rows * width, 16 * block_elems)
        self.assertLessEqual(peak, block_elems * 4 + 2**20)

    def test_graph_capture_scores_in_one_pass(self):
        """A captured forward stays whole and off the pooled block: its logits
        live in the graph pool, and replay picks what an eager pass picks."""
        case = _make_case(request_rows=[20, 4, 13], request_pages=[24, 4, 16], seed=2)
        num_rows, width = case.page_table.shape[0], case.page_table.shape[1] * PAGE
        backend = _Backend(case)
        with _logits_block(num_rows * width):
            expected = backend.select().clone()

        graph = torch.cuda.CUDAGraph()
        with _logits_block(5 * width), _scoring_calls(False) as calls:
            with torch.cuda.graph(graph):
                picked = backend.select()
            self.assertEqual(fp4_indexer_hip._LOGITS_POOL, {})
        self.assertEqual([call.rows for call in calls], [num_rows])

        picked.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(_picked_keys(picked), _picked_keys(expected)))


if __name__ == "__main__":
    unittest.main()

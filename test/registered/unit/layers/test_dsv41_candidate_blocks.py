import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.srt.layers.attention.dsv4 import v41_indexer as indexer
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.types import get_tail_row_indices
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def id_sets(blocks: torch.Tensor) -> list:
    return [set(row.tolist()) - {-1} for row in blocks]


def masked_topk(scores, lens, blocks, k, block_size):
    """The reference: -inf outside the chosen blocks and past each row's length,
    then a plain top-k; -1 where fewer than k candidates are finite."""
    rows, width = scores.shape
    keep = torch.zeros(rows, width, dtype=torch.bool)
    for r in range(rows):
        for b in blocks[r].tolist():
            if b >= 0:
                keep[r, b * block_size : (b + 1) * block_size] = True
    keep &= torch.arange(width)[None, :] < lens[:, None]
    masked = scores.masked_fill(~keep, -torch.inf)
    top = masked.topk(min(k, width), dim=-1)
    return [
        {c for c, v in zip(ci.tolist(), vi.tolist()) if v > -torch.inf}
        for ci, vi in zip(top.indices, top.values)
    ]


class TestCandidateBlockIds(CustomTestCase):
    def test_underfilled_candidates_keep_every_block(self):
        for width in (0, 1, 7, 8, 9):
            with self.subTest(width=width):
                blocks = select_candidate_block_ids(
                    logits=torch.zeros((2, width)),
                    compress_lens=width,
                    topk_blocks=2048,
                    block_size=8,
                )
                expected = set(range((width + 7) // 8))
                self.assertEqual(id_sets(blocks), [expected, expected])


class TestTopkAmongBlocks(CustomTestCase):
    def test_matches_masked_topk(self):
        """Gathering the chosen blocks and taking the top-k picks the same
        positions as masking everything else to -inf, including causal cuts,
        -1 padded blocks and rows with fewer than k candidates."""
        g = torch.Generator().manual_seed(0)
        for rows, width, topk_blocks, k in (
            (7, 100, 3, 16),
            (5, 1000, 20, 64),
            (3, 13, 4, 32),
            (2, 8, 1, 4),
        ):
            with self.subTest(width=width, k=k):
                scores = torch.randn(rows, width, generator=g)
                lens = torch.randint(0, width + 1, (rows,), generator=g)
                visible = scores.masked_fill(
                    torch.arange(width)[None, :] >= lens[:, None], -torch.inf
                )
                blocks = select_candidate_block_ids(
                    visible, lens[:, None], topk_blocks=topk_blocks, block_size=8
                )
                picked = topk_among_blocks(scores, lens, blocks, k, block_size=8)
                self.assertEqual(tuple(picked.shape), (rows, k))
                self.assertEqual(
                    id_sets(picked), masked_topk(scores, lens, blocks, k, 8)
                )

    def test_no_candidate_selects_nothing(self):
        scores = torch.randn(2, 16)
        blocks = torch.full((2, 2), -1, dtype=torch.int32)
        picked = topk_among_blocks(scores, torch.tensor([16, 0]), blocks, 4, 8)
        self.assertTrue((picked == -1).all())


class TestBlockIdsTail(CustomTestCase):
    def test_tail_keeps_each_requests_last_rows(self):
        blocks = torch.arange(16, dtype=torch.int32).view(8, 2)
        ids = BlockIds(blocks=blocks, rows_per_request=[5, 0, 3])
        tail = ids.tail([2, 0, 0])
        torch.testing.assert_close(tail.blocks, blocks[3:5])
        self.assertEqual(tail.rows_per_request, [2, 0, 0])
        self.assertEqual(
            get_tail_row_indices(
                full_rows_per_request=[5, 0, 3],
                tail_rows_per_request=[2, 0, 3],
                device="cpu",
            ).tolist(),
            [3, 4, 5, 6, 7],
        )


class TestHopperPagedCandidateRouting(CustomTestCase):
    def test_hopper_prefill_consumer_scores_large_batches_against_shared_k(self):
        backend = DenseBlocksBackend(
            token_to_kv_pool=mock.Mock(),
            req_to_token=torch.empty(0),
            candidate_topk_blocks=2048,
            candidate_block_size=8,
            use_deep_gemm_publish=True,
            use_deep_gemm_consume=False,
            use_sm90_deep_gemm_consume=True,
        )
        with (
            mock.patch.object(backend, "_sm90_consume_prefill") as score_fp8,
            mock.patch.object(backend, "_torch_consume_prefill") as score_torch,
        ):
            for rows, context, compact in (
                (4, 524288, True),
                (5, 1048576, False),
                (4, 131072, False),
                (4, 36864, False),
            ):
                inputs = SimpleNamespace(seq_lens_cpu=[context], compress_ratio=1)
                published = BlockIds(blocks=torch.empty(rows, 2048, dtype=torch.int32))
                backend.consume_prefill(inputs, published)
                score_fp8.assert_called_with(inputs, published, compact=compact)
            score_torch.assert_not_called()

    def test_hopper_prefill_consumer_defaults_to_deepgemm(self):
        with (
            mock.patch.object(indexer, "_use_deep_gemm_prefill", return_value=False),
            mock.patch.object(indexer, "_use_sm90_prefill_scores", return_value=True),
            mock.patch.object(indexer, "is_sm100", return_value=False),
            mock.patch.dict(os.environ),
        ):
            os.environ.pop("SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL", None)
            backend, _ = indexer.make_candidate_indexer(
                token_to_kv_pool=SimpleNamespace(),
                req_to_token=torch.empty(0),
                page_size=64,
                candidate_topk_blocks=2048,
                candidate_block_size=8,
            )
        self.assertTrue(backend.use_sm90_deep_gemm_consume)


if __name__ == "__main__":
    unittest.main()

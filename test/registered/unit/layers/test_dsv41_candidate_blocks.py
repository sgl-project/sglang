import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds
from sglang.srt.layers.attention.dsv4.v41_indexer.types import get_tail_row_indices
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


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


def candidate_roles(candidate_topk_blocks: int) -> dict:
    """(is_candidate_source, uses_candidates) of index layers 16, 20, 24 and 36."""
    config = SimpleNamespace(
        index_n_heads=2,
        index_head_dim=16,
        qk_rope_head_dim=8,
        index_topk=512,
        kv_source_layer_ids=[],
        candidate_source_layer_id=20,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=8,
        q_lora_rank=32,
        hidden_size=32,
        rms_norm_eps=1e-6,
    )
    roles = {}
    for layer_id in (16, 20, 24, 36):
        indexer = DeepseekV41Indexer(config, layer_id, 32, None, prefix="")
        roles[layer_id] = (indexer.is_candidate_source, indexer.uses_candidates)
    return roles


class TestCandidateRoles(CustomTestCase):
    def test_source_publishes_for_later_index_layers(self):
        """With candidate blocks, layer 20 publishes them and only the index layers
        after it consume them."""
        self.assertEqual(
            candidate_roles(2048),
            {
                16: (False, False),
                20: (True, False),
                24: (False, True),
                36: (False, True),
            },
        )

    def test_no_candidate_blocks_turn_the_scheme_off(self):
        """#49779: with candidate_topk_blocks 0, layer 20 stayed the candidate source
        and published no block, so every consumer row in layers 24+ selected nothing.
        Without candidate blocks every index layer takes the full top-k."""
        for topk_blocks in (0, -1):
            with self.subTest(candidate_topk_blocks=topk_blocks):
                self.assertEqual(
                    candidate_roles(topk_blocks),
                    dict.fromkeys((16, 20, 24, 36), (False, False)),
                )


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


class TestMakeCandidateIndexerSm120(CustomTestCase):
    def _make(
        self, *, cp_size=1, topk_blocks=2048, block_size=8, deep_gemm_prefill=True
    ):
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
        from sglang.srt.layers.attention.dsv4 import v41_indexer
        from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks
        from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector

        with (
            patch.object(
                v41_indexer, "is_sm120_fp4_sparse_mqa_supported", return_value=True
            ),
            patch.object(
                v41_indexer, "preload_fp4_sparse_mqa_logits_sm120", return_value=None
            ),
            patch.object(
                v41_indexer, "_use_deep_gemm_prefill", return_value=deep_gemm_prefill
            ),
            patch.object(v41_indexer, "_use_sm90_prefill_scores", return_value=False),
            patch.object(
                dense_blocks,
                "get_platform",
                return_value=SimpleNamespace(is_sm90=False, is_sm120=True),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_cp_size=cp_size),
            ),
            patch.object(torch.cuda, "Stream", return_value=None),
        ):
            return v41_indexer.make_candidate_indexer(
                token_to_kv_pool=SimpleNamespace(),
                req_to_token=torch.empty((1, 8), dtype=torch.int32),
                page_size=256,
                candidate_topk_blocks=topk_blocks,
                candidate_block_size=block_size,
                selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
            )

    def test_sm120_routes_prefill_to_sparse_table_and_decode_to_dense_blocks(self):
        from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
            DenseBlocksBackend,
        )
        from sglang.srt.layers.attention.dsv4.v41_indexer.sparse_table import (
            SparseTableBackend,
        )

        prefill, decode = self._make()
        self.assertIsInstance(prefill, SparseTableBackend)
        self.assertIsInstance(decode, DenseBlocksBackend)

        for kwargs in (
            dict(cp_size=2),
            dict(topk_blocks=0),
            dict(topk_blocks=4096),
            dict(deep_gemm_prefill=False),
        ):
            with self.subTest(**kwargs):
                prefill_fb, decode_fb = self._make(**kwargs)
                self.assertIsInstance(prefill_fb, DenseBlocksBackend)
                self.assertIsInstance(decode_fb, DenseBlocksBackend)

        # Real SM120 decode DenseBlocksBackend only supports block_size == 8.
        with self.assertRaises(AssertionError):
            self._make(block_size=16)


if __name__ == "__main__":
    unittest.main()

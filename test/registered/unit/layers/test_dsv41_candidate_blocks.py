import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    select_candidate_block_ids,
    topk_among_blocks,
    torch_topk,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    _consume_tile_blocks,
    _publish_tile_blocks,
    _requests_in_tile,
)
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


def _reference_publish_tile_blocks(
    *,
    data,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> None:
    lens = data.compress_lens[tile]
    for rows, lc in _requests_in_tile(data, tile):
        scores = logits[rows, :lc]
        scores.masked_fill_(
            torch.arange(lc, device=logits.device)[None, :] >= lens[rows, None],
            -torch.inf,
        )
        ids = select_candidate_block_ids(
            logits=scores,
            compress_lens=lens[rows, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
            topk_op=torch_topk,
        )
        blocks[rows, : ids.shape[1]] = ids


def _reference_consume_tile_blocks(
    *,
    data,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
) -> None:
    lens = data.compress_lens[tile]
    starts = data.request_starts[tile]
    for rows, lc in _requests_in_tile(data, tile):
        positions = topk_among_blocks(
            logits[rows, : -(-lc // block_size) * block_size],
            lens[rows],
            blocks[rows],
            out.shape[1],
            block_size=block_size,
            topk_op=torch_topk,
        )
        out[rows] = torch.where(positions >= 0, positions + starts[rows, None], -1).to(
            torch.int32
        )


class TestDenseBlocksTileTopk(CustomTestCase):
    def _make_ragged_case(
        self,
        *,
        rows_per_request: list[int],
        lens_per_request: list[int],
        padded_width: int,
        seed: int = 0,
    ):
        gen = torch.Generator().manual_seed(seed)
        num_rows = sum(rows_per_request)
        logits = torch.full((num_rows, padded_width), float("nan"), dtype=torch.float32)
        compress_lens_list: list[int] = []
        starts_list: list[int] = []
        col_offset = 0
        row_cursor = 0
        for nr, lc in zip(rows_per_request, lens_per_request):
            for _ in range(nr):
                length = (
                    0
                    if lc == 0
                    else int(torch.randint(0, lc + 1, (1,), generator=gen).item())
                )
                compress_lens_list.append(length)
                starts_list.append(col_offset)
                if length > 0:
                    perm = torch.randperm(length, generator=gen).to(torch.float32)
                    logits[row_cursor, :length] = perm * 0.01 - 1.0
                row_cursor += 1
            col_offset += lc

        data = SimpleNamespace(
            rows_per_request=rows_per_request,
            lens_per_request=lens_per_request,
            compress_lens=torch.tensor(compress_lens_list, dtype=torch.int32),
            request_starts=torch.tensor(starts_list, dtype=torch.int32),
            num_rows=num_rows,
        )
        return data, logits

    def _assert_tile_matches_reference(
        self,
        *,
        data,
        logits: torch.Tensor,
        tiles: list[slice],
        topk_blocks: int,
        block_size: int,
        topk: int,
    ) -> None:
        max_len = max(data.lens_per_request, default=0)
        width = min(topk_blocks, -(-max_len // block_size))
        blocks_ref = torch.full((data.num_rows, width), -1, dtype=torch.int32)
        blocks_vec = torch.full((data.num_rows, width), -1, dtype=torch.int32)
        out_ref = torch.full((data.num_rows, topk), -1, dtype=torch.int32)
        out_vec = torch.full((data.num_rows, topk), -1, dtype=torch.int32)

        for tile in tiles:
            _reference_publish_tile_blocks(
                data=data,
                tile=tile,
                logits=logits[tile].clone(),
                blocks=blocks_ref[tile],
                topk_blocks=topk_blocks,
                block_size=block_size,
            )
            _publish_tile_blocks(
                data=data,
                tile=tile,
                logits=logits[tile].clone(),
                blocks=blocks_vec[tile],
                topk_blocks=topk_blocks,
                block_size=block_size,
                topk_op=torch_topk,
            )

            _reference_consume_tile_blocks(
                data=data,
                tile=tile,
                logits=logits[tile].clone(),
                blocks=blocks_ref[tile],
                block_size=block_size,
                out=out_ref[tile],
            )
            _consume_tile_blocks(
                data=data,
                tile=tile,
                logits=logits[tile].clone(),
                blocks=blocks_vec[tile],
                block_size=block_size,
                out=out_vec[tile],
                topk_op=torch_topk,
            )

        for row in range(data.num_rows):
            self.assertEqual(
                sorted(blocks_ref[row].tolist()),
                sorted(blocks_vec[row].tolist()),
                f"published candidate blocks differ at row {row}",
            )
            self.assertEqual(
                sorted(out_ref[row].tolist()),
                sorted(out_vec[row].tolist()),
                f"consumed top-k positions differ at row {row}",
            )

    def test_ragged_multi_request_with_zero_lens_and_nan_padding(self):
        data, logits = self._make_ragged_case(
            rows_per_request=[2, 1, 6, 4, 11, 3, 7],
            lens_per_request=[0, 1, 7, 8, 65, 0, 260],
            padded_width=320,
            seed=42,
        )
        self._assert_tile_matches_reference(
            data=data,
            logits=logits,
            tiles=[slice(0, 13), slice(13, data.num_rows)],
            topk_blocks=16,
            block_size=8,
            topk=32,
        )

    def test_short_batch_narrower_than_topk_blocks_and_padded_logits(self):
        data, logits = self._make_ragged_case(
            rows_per_request=[3, 5, 4],
            lens_per_request=[0, 8, 19],
            padded_width=128,
            seed=7,
        )
        self._assert_tile_matches_reference(
            data=data,
            logits=logits,
            tiles=[slice(0, 4), slice(4, 12)],
            topk_blocks=64,
            block_size=8,
            topk=16,
        )

    def test_all_zero_length_tile_is_noop(self):
        data, logits = self._make_ragged_case(
            rows_per_request=[4, 3],
            lens_per_request=[0, 0],
            padded_width=64,
            seed=99,
        )
        self._assert_tile_matches_reference(
            data=data,
            logits=logits,
            tiles=[slice(0, 7)],
            topk_blocks=16,
            block_size=8,
            topk=16,
        )


if __name__ == "__main__":
    unittest.main()

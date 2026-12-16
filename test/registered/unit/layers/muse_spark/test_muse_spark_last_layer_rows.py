"""CPU checks of the ROCm Muse Spark SP prefill "whole last layer on the logits rows" glue
(SGLANG_ROCM_MUSE_LAST_LAYER_ROWS): the per-rank slots ``sp_last_rows`` derives from the logits rows, the
zero-filled scatter back to the shard, the owner pick of ``sp_gather_slots`` and the fp32 rank-order sum of
``sp_reduce_slots`` (no GPU, no process group: the TP group is simulated over every rank's tensors)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.rocm_muse_spark import sequence_parallel as sp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

WORLD, SHARD = 4, 5  # padded = 20 rows


class _FakeGroup:
    """``world_size`` ranks whose ``all_gather_into_tensor`` concatenates the per-rank inputs ``contributions``
    (rank-major), the one this rank passes in replacing its own."""

    def __init__(self, rank, contributions):
        self.world_size, self.rank_in_group = WORLD, rank
        self.contributions = contributions

    def all_gather_into_tensor(self, out, local):
        parts = [
            local if r == self.rank_in_group else self.contributions[r]
            for r in range(WORLD)
        ]
        out.copy_(torch.cat(parts))


def _shape(logits_rows):
    return sp.SPShape(
        WORLD * SHARD - 1, WORLD * SHARD, logits_rows=torch.tensor(logits_rows)
    )


def _with_group(rank, contributions=None):
    group = _FakeGroup(rank, contributions)
    return patch.object(
        sp, "get_parallel", return_value=SimpleNamespace(tp_group=group)
    )


class TestMuseSparkLastLayerRows(CustomTestCase):
    def test_slots_follow_the_owner_rank(self):
        rows = [4, 5, 13, 19]  # shard ends / starts, mid-shard, the last row
        for rank in range(WORLD):
            with _with_group(rank):
                slots = sp.sp_last_rows(_shape(rows))
            with self.subTest(rank=rank):
                self.assertEqual(slots.shard_rows, SHARD)
                self.assertTrue(torch.equal(slots.logits_rows, torch.tensor(rows)))
                expect_mine = [r // SHARD == rank for r in rows]
                self.assertEqual(slots.mine.tolist(), expect_mine)
                expect_local = [
                    r - rank * SHARD if m else 0 for r, m in zip(rows, expect_mine)
                ]
                self.assertEqual(slots.local.tolist(), expect_local)
                self.assertTrue((slots.local >= 0).all())
                self.assertTrue((slots.local < SHARD).all())

    def test_scatter_puts_slots_on_the_shard_and_drops_placeholders(self):
        rows = [4, 5, 13, 19]
        vals = torch.tensor(
            [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]], dtype=torch.bfloat16
        )
        for rank in range(WORLD):
            with _with_group(rank):
                slots = sp.sp_last_rows(_shape(rows))
            out = sp.sp_rows_scatter(vals, slots)
            with self.subTest(rank=rank):
                self.assertEqual(out.shape, (SHARD, 2))
                self.assertEqual(out.dtype, vals.dtype)
                expect = torch.zeros(SHARD, 2, dtype=torch.bfloat16)
                for i, r in enumerate(rows):
                    if r // SHARD == rank:
                        expect[r - rank * SHARD] = vals[i]
                self.assertTrue(torch.equal(out, expect))

    def test_gather_slots_picks_each_row_from_its_owner(self):
        rows = [4, 5, 13, 19]
        n = len(rows)
        # every rank's slot tensors: the owner's slot holds the true row (value = row id),
        # the others hold junk
        rows_t = torch.tensor(rows).view(n, 1)
        truth_x = torch.arange(n, dtype=torch.float32).view(n, 1) * 100 + rows_t.float()
        truth_x = torch.cat([truth_x, -truth_x], dim=1).to(torch.bfloat16)  # [n, 2]
        truth_ids = (rows_t * 8 + torch.arange(8)).to(torch.int32)  # [n, 8]
        truth_scores = torch.arange(n * 3, dtype=torch.float32).view(n, 3) / 7
        per_rank = []
        for rank in range(WORLD):
            with _with_group(rank):
                slots = sp.sp_last_rows(_shape(rows))
            keep = slots.mine.view(n, 1)
            per_rank.append(
                [
                    torch.where(keep, truth_x, torch.full_like(truth_x, 7.0)),
                    torch.where(keep, truth_ids, torch.full_like(truth_ids, -1)),
                    torch.where(
                        keep, truth_scores, torch.full_like(truth_scores, 99.0)
                    ),
                ]
            )
        for rank in range(WORLD):
            with _with_group(rank):
                slots = sp.sp_last_rows(_shape(rows))
                # what each other rank would pass to the all-gather: its packed bytes as
                # bf16 words
                packed = [
                    torch.cat(
                        [
                            t.contiguous().view(n, -1).view(torch.uint8)
                            for t in per_rank[r]
                        ],
                        dim=1,
                    ).view(torch.bfloat16)
                    for r in range(WORLD)
                ]
                with _with_group(rank, packed):
                    x, ids, scores = sp.sp_gather_slots(per_rank[rank], slots)
            with self.subTest(rank=rank):
                self.assertTrue(torch.equal(x, truth_x))
                self.assertTrue(torch.equal(ids, truth_ids))
                self.assertTrue(torch.equal(scores, truth_scores))
                self.assertEqual(
                    (x.dtype, ids.dtype, scores.dtype),
                    (torch.bfloat16, torch.int32, torch.float32),
                )

    def test_reduce_slots_sums_in_fp32_rank_order(self):
        n, h = 3, 4
        gen = torch.Generator().manual_seed(0)
        partials = [
            torch.randn(n, h, generator=gen).to(torch.bfloat16) for _ in range(WORLD)
        ]
        acc = partials[0].float()
        for r in range(1, WORLD):
            acc = acc + partials[r].float()
        expect = acc.to(torch.bfloat16)
        for rank in range(WORLD):
            with _with_group(rank, partials):
                out = sp.sp_reduce_slots(partials[rank])
            with self.subTest(rank=rank):
                self.assertTrue(torch.equal(out, expect))
        # the fp32 reference is exact to one bf16 rounding
        self.assertTrue(torch.allclose(out.float(), acc, rtol=1e-2, atol=1e-2))

    def test_spshape_rows_do_not_change_equality(self):
        a = sp.SPShape(19, 20)
        b = _shape([4, 19])
        self.assertEqual(a, b)
        self.assertIsNone(a.logits_rows)


if __name__ == "__main__":
    unittest.main()

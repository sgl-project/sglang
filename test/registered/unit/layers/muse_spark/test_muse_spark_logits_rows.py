"""CPU checks of the ROCm Muse Spark SP prefill "last layer on the logits rows" glue
(SGLANG_ROCM_MUSE_LAST_LAYER_LOGITS_ROWS): which rows ``sp_logits_rows`` keeps and when it
refuses, the owner-rank row gather and the zero-filled scatter (no GPU, no process group)."""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.rocm_muse_spark import sequence_parallel as sp
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


def _batch(lens=(3, 5, 2), **over):
    fb = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32),
        extend_seq_lens_cpu=list(lens),
        extend_logprob_start_lens_cpu=None,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
    )
    for key, value in over.items():
        setattr(fb, key, value)
    return fb


class _FakeGroup:
    """A TP group of ``world_size`` ranks over the rows of ``full``; every rank contributes the
    clamped view of ``rows`` of its own contiguous shard, as ``sp_gather_rows`` does."""

    def __init__(self, world_size, rank, full, rows):
        self.world_size, self.rank_in_group = world_size, rank
        self.full, self.rows, self.n = full, rows, full.shape[0] // world_size

    def all_gather_into_tensor(self, out, local):
        parts = []
        for r in range(self.world_size):
            if r == self.rank_in_group:
                parts.append(local)
            else:
                shard = self.full[r * self.n : (r + 1) * self.n]
                idx = (self.rows - r * self.n).clamp(0, self.n - 1)
                parts.append(shard.index_select(0, idx))
        out.copy_(torch.cat(parts))


class TestMuseSparkLogitsRows(CustomTestCase):
    def setUp(self):
        no_dp = patch.object(sp, "is_dp_attention_enabled", return_value=False)
        no_dp.start()
        self.addCleanup(no_dp.stop)

    def test_rows_are_each_requests_last(self):
        rows = sp.sp_logits_rows(_batch((3, 5, 2)))
        self.assertEqual(rows.tolist(), [2, 7, 9])
        self.assertEqual(rows.dtype, torch.int64)

    def test_output_only_logprobs_keep_the_rows(self):
        fb = _batch((3, 5), return_logprob=True, extend_logprob_start_lens_cpu=[3, 5])
        self.assertEqual(sp.sp_logits_rows(fb).tolist(), [2, 7])

    def test_refusals(self):
        cases = {
            "not_extend": _batch(forward_mode=ForwardMode.DECODE),
            "target_verify": _batch(forward_mode=ForwardMode.TARGET_VERIFY),
            "no_lens": _batch(extend_seq_lens=None),
            "no_cpu_lens": _batch(extend_seq_lens_cpu=None),
            "empty_request": _batch((3, 0, 2)),
            "capture_last": _batch(capture_hidden_mode=CaptureHiddenMode.LAST),
            "capture_full": _batch(capture_hidden_mode=CaptureHiddenMode.FULL),
            "input_logprobs": _batch(
                (3, 5), return_logprob=True, extend_logprob_start_lens_cpu=[0, 5]
            ),
            "logprobs_without_starts": _batch(return_logprob=True),
            "setwise_scoring": _batch(token_indices_to_pool=[torch.tensor([1])]),
            "multi_item": _batch(multi_item_delimiter_indices=[torch.tensor([1])]),
        }
        for name, fb in cases.items():
            with self.subTest(name):
                self.assertIsNone(sp.sp_logits_rows(fb))
        self.assertIsNone(sp.sp_logits_rows(_batch(), capture_last_layer=True))
        with patch.object(sp, "is_dp_attention_enabled", return_value=True):
            self.assertIsNone(sp.sp_logits_rows(_batch()))

    def test_gather_rows_picks_the_owner_rank(self):
        world, n = 4, 3
        full = torch.arange(world * n * 2, dtype=torch.float32).view(world * n, 2)
        ids = torch.arange(world * n * 8, dtype=torch.int32).view(world * n, 8)
        rows = torch.tensor([2, 5, 6, 11])  # shard ends and one mid-shard row
        for rank in range(world):
            shard = slice(rank * n, (rank + 1) * n)
            group = _FakeGroup(world, rank, full, rows)
            parallel = SimpleNamespace(tp_group=group)
            with patch.object(sp, "get_parallel", return_value=parallel):
                got = sp.sp_gather_rows(full[shard].clone(), rows)
                group.full = ids
                got_ids = sp.sp_gather_rows(ids[shard].clone(), rows)
            with self.subTest(rank=rank):
                self.assertTrue(torch.equal(got, full[rows]))
                self.assertTrue(torch.equal(got_ids, ids[rows]))

    def test_scatter_rows_zero_fills(self):
        rows = torch.tensor([1, 4])
        kept = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.bfloat16)
        out = sp.sp_scatter_rows(kept, rows, 6)
        self.assertEqual(out.shape, (6, 2))
        self.assertEqual(out.dtype, kept.dtype)
        self.assertTrue(torch.equal(out[rows], kept))
        other = torch.tensor([0, 2, 3, 5])
        self.assertEqual(out[other].abs().sum().item(), 0.0)

    def test_spshape_carries_rows(self):
        shape = sp.SPShape(10, 12)
        self.assertIsNone(shape.logits_rows)
        rows = torch.tensor([4, 9])
        with_rows = dataclasses.replace(shape, logits_rows=rows)
        self.assertIs(with_rows.logits_rows, rows)
        self.assertEqual(with_rows.num_tokens, 10)
        self.assertEqual(with_rows.padded, 12)
        self.assertEqual(shape, with_rows)  # the rows are not part of the shape


if __name__ == "__main__":
    unittest.main()

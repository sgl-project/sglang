import unittest

import torch

from sglang.srt.layers.attention.dsa.dsa_indexer import _IndexerTpSplit
from sglang.srt.layers.attention.dsa.dsa_indexer_hip import (
    tp_split_gather_topk,
    tp_split_topk_rows,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


class _FakeTpGroup:
    def __init__(self, slots: list[torch.Tensor], rank_in_group: int) -> None:
        self._slots = slots
        self.rank_in_group = rank_in_group
        self.world_size = len(slots)

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if output.shape[0] % self.world_size != 0:
            raise AssertionError("output rows must divide evenly across ranks")
        slot = output.shape[0] // self.world_size
        rank_slice = output[self.rank_in_group * slot : (self.rank_in_group + 1) * slot]
        if output.dtype != torch.float32 or input.dtype != torch.float32:
            raise AssertionError("custom all-gather expects float32 views")
        if (
            input.shape != rank_slice.shape
            or input.stride() != rank_slice.stride()
            or input.data_ptr() != rank_slice.data_ptr()
        ):
            raise AssertionError("input must alias this rank's slot in output")
        slots = list(self._slots)
        slots[self.rank_in_group] = input.clone()
        output.copy_(torch.cat(slots, dim=0))


class TestDsaIndexerHipTpSplit(CustomTestCase):
    def test_tp_split_gather_returns_unpadded_rows_in_rank_order(self):
        """Uneven ROCm TP splits must gather top-k rows in rank order without raising ValueError or returning padding."""
        rows_per_rank = [5, 3, 4, 2]
        topk = 4
        slot = max(rows_per_rank)
        total_rows = sum(rows_per_rank)
        expected = torch.arange(total_rows * topk, dtype=torch.int32).reshape(
            total_rows, topk
        )
        expected[0, -1] = -1
        expected[-1, 0] = -1

        bounds = [0]
        for count in rows_per_rank:
            bounds.append(bounds[-1] + count)

        slots: list[torch.Tensor] = []
        for rank, count in enumerate(rows_per_rank):
            slot_buf = torch.full(size=(slot, topk), fill_value=-999, dtype=torch.int32)
            slot_buf[:count] = expected[bounds[rank] : bounds[rank + 1]]
            slots.append(slot_buf.view(torch.float32))

        for rank, count in enumerate(rows_per_rank):
            group = _FakeTpGroup(slots=slots, rank_in_group=rank)
            tp_split = _IndexerTpSplit(
                group=group,
                row_lo=bounds[rank],
                row_hi=bounds[rank + 1],
                rows_per_rank=rows_per_rank,
            )
            gather_buf, dst = tp_split_topk_rows(
                tp_split=tp_split,
                rows=count,
                topk=topk,
                device=torch.device("cpu"),
            )
            self.assertEqual(gather_buf.shape, (group.world_size * slot, topk))
            self.assertEqual(gather_buf.dtype, torch.int32)
            self.assertEqual(dst.shape, (count, topk))
            gather_buf.fill_(-777)
            dst.copy_(expected[bounds[rank] : bounds[rank + 1]])

            out = torch.empty(size=(total_rows, topk), dtype=torch.int32)
            tp_split_gather_topk(tp_split=tp_split, buf=gather_buf, out=out)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

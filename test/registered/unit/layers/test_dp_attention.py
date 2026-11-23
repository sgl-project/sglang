"""CPU unit tests for publishing DP-attention buffer sizes from a ForwardBatch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    _DpGatheredBufferWrapper,
    dp_gather_partial,
    dp_gather_replicate,
    dp_scatter,
    get_dp_global_num_tokens,
    get_dp_local_slice_cpu,
    get_global_dp_buffer_len,
    get_local_dp_buffer_len,
    is_dp_max_padding,
    memcpy_cpu,
    set_dp_buffer_len,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _batch(**overrides):
    fields = dict(
        global_dp_buffer_len=8,
        global_num_tokens_cpu=[3, 1],
        global_num_tokens_padded_cpu=[4, 4],
        global_num_tokens_gpu=torch.tensor([3, 1]),
        dp_padding_mode=DpPaddingMode.MAX_LEN,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestSetDpBufferLenFromBatch(unittest.TestCase):
    def setUp(self):
        self.addCleanup(set_dp_buffer_len, 0, 0, False)

    def test_publishes_the_padded_list_and_this_ranks_entry(self):
        batch = _batch()
        with get_parallel().override(attn_dp_rank=1, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_global_dp_buffer_len(), 8)
        self.assertEqual(get_local_dp_buffer_len(), 4)
        self.assertTrue(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [4, 4])
        self.assertIs(
            _DpGatheredBufferWrapper.get_dp_global_num_tokens_gpu(),
            batch.global_num_tokens_gpu,
        )

    def test_falls_back_to_the_raw_list_when_no_padded_list_is_carried(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_padded_cpu=None,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with get_parallel().override(attn_dp_rank=0, attn_dp_size=2):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 3)
        self.assertFalse(is_dp_max_padding())
        self.assertEqual(get_dp_global_num_tokens(), [3, 1])

    def test_elastic_joiner_uses_its_expanded_world_slot(self):
        batch = _batch(
            global_dp_buffer_len=4,
            global_num_tokens_cpu=[3, 1, 0],
            global_num_tokens_padded_cpu=None,
            global_num_tokens_gpu=torch.tensor([3, 1, 0]),
            dp_padding_mode=DpPaddingMode.SUM_LEN,
        )
        with (
            get_flags().dp.override(
                use_world_group_for_gather=True,
                joiner_skip_all_gather=False,
            ),
            get_parallel().override(
                num_dp_ranks=3,
                tp_rank=0,
                ep_join_rank_offset=4,
                attn_tp_size=2,
                attn_cp_size=1,
                attn_dp_rank=0,
            ),
        ):
            set_dp_buffer_len_from_batch(batch)
        self.assertEqual(get_local_dp_buffer_len(), 0)


class TestDpScatterFusedZeroTail(CustomTestCase):
    """Regression tests for fused tail zeroing in dp_scatter without full fill_(0)."""

    def _run_scatter(
        self, local_tokens, global_tokens, batch, cp_shard_counts=None, **par
    ):
        fill_calls = []
        orig_fill = torch.Tensor.fill_

        def spy_fill(tensor, value):
            fill_calls.append(tuple(tensor.shape))
            return orig_fill(tensor, value)

        with (
            get_parallel().override(**par),
            patch("sglang.srt.layers.dp_attention.memcpy_func", memcpy_cpu),
            patch.object(torch.Tensor, "fill_", spy_fill),
        ):
            dp_scatter(
                local_tokens, global_tokens, batch, cp_shard_counts=cp_shard_counts
            )
        return fill_calls

    def test_unpadded_scatter_skips_fill_and_overwrites_all_rows(self):
        global_tokens = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        local_tokens = torch.full((4, 4), 99.0, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
            global_num_tokens_gpu=torch.tensor([4, 4]),
        )
        fills = self._run_scatter(
            local_tokens, global_tokens, batch, attn_dp_rank=1, attn_dp_size=2
        )
        self.assertEqual(fills, [])
        self.assertTrue(torch.equal(local_tokens, global_tokens[4:8]))

    def test_padded_scatter_zeroes_stale_tail_from_gpu_count(self):
        global_tokens = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        local_tokens = torch.full((4, 4), 77.0, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            dp_local_start_pos=torch.tensor(4),
            dp_local_num_tokens=torch.tensor(2),
            global_num_tokens_cpu=[4, 4],
            global_num_tokens_gpu=torch.tensor([4, 2]),
        )
        fills = self._run_scatter(
            local_tokens, global_tokens, batch, attn_dp_rank=1, attn_dp_size=2
        )
        self.assertEqual(fills, [])
        self.assertTrue(torch.equal(local_tokens[:2], global_tokens[4:6]))
        self.assertTrue(
            torch.equal(local_tokens[2:], torch.zeros((2, 4), dtype=torch.bfloat16))
        )

    def test_idle_rank_zero_tokens_clears_entire_local_buffer(self):
        global_tokens = torch.ones((8, 4), dtype=torch.bfloat16)
        local_tokens = torch.full((4, 4), 55.0, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            dp_local_start_pos=torch.tensor(8),
            dp_local_num_tokens=torch.tensor(0),
            global_num_tokens_gpu=torch.tensor([4, 4, 0]),
        )
        fills = self._run_scatter(
            local_tokens, global_tokens, batch, attn_dp_rank=2, attn_dp_size=3
        )
        self.assertEqual(fills, [])
        self.assertTrue(
            torch.equal(local_tokens, torch.zeros((4, 4), dtype=torch.bfloat16))
        )

    def test_cp_shard_counts_retains_full_zero_fill(self):
        global_tokens = torch.arange(16, dtype=torch.bfloat16).view(4, 4)
        local_tokens = torch.full((4, 4), 33.0, dtype=torch.bfloat16)
        batch = SimpleNamespace(
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
            global_num_tokens_cpu=[2, 2],
            global_num_tokens_gpu=torch.tensor([2, 2]),
        )
        fills = self._run_scatter(
            local_tokens,
            global_tokens,
            batch,
            cp_shard_counts=[1, 1],
            attn_dp_rank=0,
            attn_dp_size=2,
            attn_cp_rank=0,
            attn_cp_size=2,
        )
        self.assertEqual(fills, [(4, 4)])
        self.assertTrue(torch.equal(local_tokens[:1], global_tokens[:1]))
        self.assertTrue(
            torch.equal(local_tokens[1:], torch.zeros((3, 4), dtype=torch.bfloat16))
        )


class TestDpGatherFusedZeroRest(CustomTestCase):
    """The gather by all-reduce must hand over zeros outside this rank's rows."""

    def _gather(self, gather, local_tokens, cp_shard_counts=None, **par):
        layout = dict(
            attn_dp_rank=1,
            attn_dp_size=3,
            attn_tp_rank=0,
            attn_tp_size=2,
            attn_cp_rank=0,
            attn_cp_size=1,
        )
        layout.update(par)
        layout["tp_size"] = (
            layout["attn_dp_size"] * layout["attn_tp_size"] * layout["attn_cp_size"]
        )
        rows = torch.tensor([2, local_tokens.shape[0], 3])
        batch = SimpleNamespace(
            dp_local_start_pos=None,
            dp_local_num_tokens=None,
            dp_padding_mode=DpPaddingMode.SUM_LEN,
            global_num_tokens_cpu=rows.tolist(),
            global_num_tokens_gpu=rows,
        )
        global_tokens = torch.full((int(rows.sum()), 4), 77.0)
        handed, fills = [], []
        orig_fill = torch.Tensor.fill_

        def spy_fill(tensor, value):
            fills.append(tuple(tensor.shape))
            return orig_fill(tensor, value)

        def all_reduce(tensor):
            handed.append(tensor.clone())
            return tensor

        with (
            get_parallel().override(**layout),
            patch.multiple(
                "sglang.srt.layers.dp_attention",
                memcpy_func=memcpy_cpu,
                world_dp_gather_enabled=lambda: False,
                dp_gather_is_variable=lambda batch: False,
                _note_dp_gather_in_prefill_graph=lambda: None,
                tensor_model_parallel_all_reduce=all_reduce,
            ),
            patch.object(torch.Tensor, "fill_", spy_fill),
        ):
            gather(global_tokens, local_tokens, batch, cp_shard_counts)
        self.assertEqual(len(handed), 1)
        return handed[0], fills

    def test_writing_rank_zeroes_both_sides_without_a_fill(self):
        local_tokens = torch.arange(1.0, 17.0).view(4, 4)
        handed, fills = self._gather(dp_gather_partial, local_tokens, attn_tp_rank=1)
        expected = torch.zeros(9, 4)
        expected[2:6] = local_tokens
        self.assertTrue(torch.equal(handed, expected))
        self.assertEqual(fills, [])

    def test_ranks_that_write_nothing_hand_over_zeros(self):
        rows = torch.ones(4, 4)
        for name, gather, local_tokens, par in (
            (
                "replicate, second TP rank",
                dp_gather_replicate,
                rows,
                {"attn_tp_rank": 1},
            ),
            (
                "second CP rank",
                dp_gather_partial,
                rows,
                {"attn_cp_rank": 1, "attn_cp_size": 2},
            ),
            ("idle DP rank", dp_gather_partial, rows[:0], {}),
        ):
            with self.subTest(name):
                handed, _ = self._gather(gather, local_tokens, **par)
                self.assertTrue(torch.equal(handed, torch.zeros_like(handed)))

    def test_cp_shard_places_only_its_own_rows(self):
        local_tokens = torch.arange(1.0, 17.0).view(4, 4)
        handed, _ = self._gather(
            dp_gather_partial,
            local_tokens,
            cp_shard_counts=[3, 1],
            attn_cp_rank=1,
            attn_cp_size=2,
        )
        expected = torch.zeros(9, 4)
        expected[5] = local_tokens[0]
        self.assertTrue(torch.equal(handed, expected))

class TestGetDpLocalSliceCpu(unittest.TestCase):
    def test_graph_stride_uses_the_decoded_batch_size(self):
        batch = SimpleNamespace(global_num_tokens_cpu=[7, 7])
        with patch("sglang.srt.layers.dp_attention.dp_slot_in", return_value=1):
            self.assertEqual(
                get_dp_local_slice_cpu(
                    batch, can_run_graph=True, cuda_graph_batch=4
                ),
                (4, 7),
            )
            self.assertEqual(
                get_dp_local_slice_cpu(
                    batch, can_run_graph=True, cuda_graph_batch=None
                ),
                (7, 7),
            )


if __name__ == "__main__":
    unittest.main()

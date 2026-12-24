"""Check the replicated DP gather mapping and its fallback on CPU."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.layers import dp_attention
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestDpLane(unittest.TestCase):
    def test_layout(self):
        for dp in (2, 4, 8):
            for width in (2, 4, 8):
                lanes = parallel_state._dp_lanes(dp, width)
                self.assertEqual(len(lanes), width)
                for offset, lane in enumerate(lanes):
                    self.assertEqual(lane, [i * width + offset for i in range(dp)])

    def test_replication_is_established_by_the_producer(self):
        from sglang.srt.layers.layer_boundary import ops
        from sglang.srt.layers.layer_boundary.layout import Layout, TokenAxis

        batch, local = object(), object()
        target = Layout(frozenset())
        for includes_tp in (False, True):
            with self.subTest(includes_tp=includes_tp):
                axes = {TokenAxis.ATTN_DP}
                if includes_tp:
                    axes.add(TokenAxis.ATTN_TP)
                with (
                    patch.object(ops, "attn_tp_gather") as gather_tp,
                    patch.object(ops, "dp_gather") as gather_dp,
                ):
                    ops.move_rows(local, Layout(frozenset(axes)), target, batch)
                    if includes_tp:
                        gather_tp.assert_called_once_with(local)
                    else:
                        gather_tp.assert_not_called()
                    gather_dp.assert_called_once_with(
                        gather_tp.return_value if includes_tp else local,
                        batch,
                        attn_tp_replicated=includes_tp,
                    )

    def test_replicated_and_partial(self):
        local = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        output = torch.empty((4, 4), dtype=local.dtype)
        lane = Mock(world_size=2)
        tp = Mock(world_size=4)
        with (
            get_parallel().override(
                dp_lane_group=lane,
                attn_tp_rank=0,
                attn_cp_size=1,
                attn_dp_size=2,
                attn_tp_size=2,
                tp_size=4,
                tp_group=tp,
            ),
            patch.object(dp_attention, "world_dp_gather_enabled", return_value=False),
            patch.object(dp_attention, "attn_tp_reduce_scatter_tensor") as scatter,
        ):
            dp_attention._dp_gather_via_all_gather(
                output, local, None, False, attn_tp_replicated=True
            )
            lane.all_gather_into_tensor.assert_called_once_with(output, local)
            scatter.assert_not_called()
            dp_attention._dp_gather_via_all_gather(output, local, None, True)
            scatter.assert_called_once()
            tp.all_gather_into_tensor.assert_called_once()
            with get_parallel().override(dp_lane_group=None):
                dp_attention._dp_gather_via_all_gather(
                    output, local, None, False, attn_tp_replicated=True
                )
            self.assertEqual(scatter.call_count, 2)
            self.assertEqual(tp.all_gather_into_tensor.call_count, 2)
            lane.all_gather_into_tensor.assert_called_once()


if __name__ == "__main__":
    unittest.main()

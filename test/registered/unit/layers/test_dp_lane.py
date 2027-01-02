"""Check the replicated DP gather mapping and its fallback on CPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.layers import dp_attention
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestDpLane(unittest.TestCase):
    def test_partial_gather_does_not_require_a_lane(self):
        # This parallel context deliberately has no dp_lane_group.
        def gather(out, rows):
            out.copy_(torch.cat((rows, rows + 1)))

        parallel = SimpleNamespace(
            attn_tp_size=1, tp_group=SimpleNamespace(all_gather_into_tensor=gather)
        )
        local = torch.ones((2, 4), dtype=torch.bfloat16)
        output = torch.empty((4, 4), dtype=local.dtype)
        with (
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(dp_attention, "world_dp_gather_enabled", return_value=False),
        ):
            dp_attention._dp_gather_via_all_gather(output, local, is_partial=True)
        torch.testing.assert_close(output, torch.cat((local, local + 1)))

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

        batch = object()
        local = torch.tensor([[1.0]])
        tp_rows = torch.tensor([[1.0], [2.0]])

        def gather_rows(rows, batch, *, attn_tp_replicated):
            return torch.cat((rows, rows + 10))

        target = Layout(frozenset())
        for includes_tp in (False, True):
            with self.subTest(includes_tp=includes_tp):
                axes = {TokenAxis.ATTN_DP}
                if includes_tp:
                    axes.add(TokenAxis.ATTN_TP)
                with (
                    patch.object(
                        ops, "attn_tp_gather", return_value=tp_rows
                    ) as gather_tp,
                    patch.object(
                        ops, "dp_gather", side_effect=gather_rows
                    ) as gather_dp,
                ):
                    result = ops.move_rows(
                        local, Layout(frozenset(axes)), target, batch
                    )
                    expected = [1, 2, 11, 12] if includes_tp else [1, 11]
                    self.assertEqual(result.flatten().tolist(), expected)
                    if includes_tp:
                        gather_tp.assert_called_once_with(local)
                    else:
                        gather_tp.assert_not_called()
                    gather_dp.assert_called_once_with(
                        tp_rows if includes_tp else local,
                        batch,
                        attn_tp_replicated=includes_tp,
                    )

    def test_replicated_and_partial(self):
        local = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        output = torch.empty((4, 4), dtype=local.dtype)
        expected = torch.arange(16, dtype=local.dtype).reshape(4, 4)

        # Model the other DP rank and the three other TP shards in rank order.
        def gather_lane(out, rows):
            out.copy_(torch.cat((rows, rows + 8)))

        def gather_tp(out, shard):
            out.copy_(torch.cat([shard + offset for offset in (0, 4, 8, 12)]))

        lane = Mock(world_size=2)
        lane.all_gather_into_tensor.side_effect = gather_lane
        tp = Mock(world_size=4)
        tp.all_gather_into_tensor.side_effect = gather_tp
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
                output, local, False, attn_tp_replicated=True
            )
            self.assertTrue(torch.equal(output, expected))
            lane.all_gather_into_tensor.assert_called_once_with(output, local)
            scatter.assert_not_called()
            # A nonzero peer contribution distinguishes partial sums from replicas.
            scatter.side_effect = lambda shard, rows: shard.copy_(rows[:1] + 1)
            output.fill_(float("nan"))
            dp_attention._dp_gather_via_all_gather(output, local.clone(), True)
            self.assertTrue(torch.equal(output, expected + 1))
            scatter.assert_called_once()
            tp.all_gather_into_tensor.assert_called_once()
            # With no lane only the leader contributes, so rank 0 keeps its shard.
            scatter.side_effect = None
            output.fill_(float("nan"))
            with get_parallel().override(dp_lane_group=None):
                dp_attention._dp_gather_via_all_gather(
                    output, local, False, attn_tp_replicated=True
                )
            self.assertTrue(torch.equal(output, expected))
            self.assertEqual(scatter.call_count, 2)
            self.assertEqual(tp.all_gather_into_tensor.call_count, 2)
            lane.all_gather_into_tensor.assert_called_once()


if __name__ == "__main__":
    unittest.main()

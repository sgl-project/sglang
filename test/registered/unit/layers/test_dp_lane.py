"""Check the replicated DP gather mapping and its fallback on CPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed import parallel_state
from sglang.srt.layers import dp_attention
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

    def test_replicated_and_partial(self):
        local = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
        output = torch.empty((4, 4), dtype=local.dtype)
        lane = Mock(world_size=2)
        state = SimpleNamespace(
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_dp_size=2,
            attn_tp_size=2,
            tp_size=4,
            tp_group=Mock(),
        )
        with (
            patch.object(parallel_state, "_DP_LANE", lane),
            patch.object(dp_attention, "get_parallel", return_value=state),
            patch.object(dp_attention, "world_dp_gather_enabled", return_value=False),
            patch.object(dp_attention, "attn_tp_reduce_scatter_tensor") as scatter,
        ):
            dp_attention._dp_gather_via_all_gather(output, local, None, False)
            lane.all_gather_into_tensor.assert_called_once_with(output, local)
            scatter.assert_not_called()
            dp_attention._dp_gather_via_all_gather(output, local, None, True)
            scatter.assert_called_once()
            state.tp_group.all_gather_into_tensor.assert_called_once()
            lane.all_gather_into_tensor.assert_called_once()


if __name__ == "__main__":
    unittest.main()

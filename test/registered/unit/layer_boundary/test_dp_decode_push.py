"""DP-aware CARv2 boundary routing; the device test checks the TP8 reduction."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers import dp_attention
from sglang.srt.layers.layer_boundary import ops, prepare
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDpDecodePush(CustomTestCase):
    def test_dispatch_keeps_local_pre_norm_sum(self):
        batch = SimpleNamespace(batch_size=2, dp_decode_slot_start=4)
        full = torch.arange(32, dtype=torch.bfloat16).view(8, 4)
        hidden = torch.zeros_like(full[:2])
        residual = torch.ones_like(hidden)
        with (
            patch.object(prepare, "try_dp_decode_push", return_value=full) as push,
            patch.object(prepare, "dp_gather_sum") as gather,
            patch.object(prepare, "dp_scatter") as scatter,
        ):
            normed, back = prepare._dp_gather_sum_read(
                hidden, residual, batch, lambda x: x * 2, gathers_residual=False
            )
        push.assert_called_once_with(batch, hidden, residual)
        gather.assert_not_called()
        scatter.assert_not_called()
        torch.testing.assert_close(normed, full * 2)
        torch.testing.assert_close(back, full[4:6])

    def test_deferred_combine_keeps_other_groups_on_original_path(self):
        group = SimpleNamespace()
        batch = SimpleNamespace(dp_decode_slot_start=0)
        full = torch.ones((8, 4))
        local = full[:2]
        other = SimpleNamespace(all_reduce=lambda x: x)
        with (
            patch.object(
                ops, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(ops, "try_dp_decode_push", return_value=local) as push,
            patch.object(ops, "to_dp_local", return_value=local) as fallback,
        ):
            self.assertIs(ops.all_reduce_to_dp_local(group, batch, full), local)
            fallback.assert_not_called()
            self.assertIs(ops.all_reduce_to_dp_local(other, batch, full), local)
            push.assert_called_once_with(batch, full)
            fallback.assert_called_once()

    def test_push_requires_fixed_slots_and_one_shot_policy(self):
        batch = SimpleNamespace(batch_size=2, global_dp_buffer_len=8)
        hidden = torch.ones((2, 7168), dtype=torch.bfloat16)
        dp = SimpleNamespace(buffer_hidden_size=7168, buffer_dtype=torch.bfloat16)
        ca = SimpleNamespace(rank=2, uses_one_shot_push=lambda n: False)
        parallel = SimpleNamespace(
            tp_size=8,
            tp_rank=2,
            attn_tp_rank=0,
            attn_dp_size=4,
            attn_tp_size=2,
            tp_group=SimpleNamespace(ca_comm=ca),
        )
        with (
            dp_attention.envs.SGLANG_DP_DECODE_CARV2_PUSH.override(True),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
            patch.object(dp_attention, "get_flags", return_value=SimpleNamespace(dp=dp)),
            patch.object(dp_attention, "CustomAllReduceV2", SimpleNamespace),
        ):
            push = dp_attention.try_dp_decode_push
            self.assertIsNone(push(batch, hidden, hidden))
            batch.dp_decode_slot_start = 2
            self.assertIsNone(push(batch, hidden, hidden))
            ca.uses_one_shot_push = lambda n: True
            self.assertIsNone(push(batch, hidden, hidden.float()))
            self.assertIsNone(push(batch, hidden))
            batch.dp_decode_slot_start = 0
            self.assertIsNone(push(batch, hidden, hidden))

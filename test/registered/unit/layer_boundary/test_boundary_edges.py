import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from sglang.srt.layers import layer_boundary as comm
from sglang.srt.layers.layer_boundary import (
    EdgeContract,
    InputContract,
    Layout,
    OutputContract,
    SumGroup,
    TokenAxis,
    bind_entry,
    bind_exit,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


def sizes(*, dp=1, cp=1, tp=1):
    return {
        TokenAxis.ATTN_DP: dp,
        TokenAxis.ATTN_CP: cp,
        TokenAxis.ATTN_TP: tp,
    }


def rows(axis_sizes, *axes):
    return Layout.sharded_over(*axes, axis_sizes=axis_sizes)


class TestTheProducersUpdateChoosesTheOrder(CustomTestCase):
    """On the same rows, the steps into a stage follow the update the producer
    declares: a plain add may join a sum before it completes and run inside a
    fused add + norm, another update runs after the sum completes."""

    def edge(self, update):
        axis_sizes = sizes(dp=2, tp=2)
        attention = rows(axis_sizes, TokenAxis.ATTN_DP)
        return EdgeContract(
            produced=OutputContract(
                attention, group=SumGroup.ATTN_TP, always_partial=True, update=update
            ),
            need=InputContract(rows(axis_sizes)),
            residual=attention,
            residual_to=attention,
        )

    def test_the_next_ffn_completes_a_sum_left_for_it_once(self):
        full = rows(sizes(tp=2))
        edge = EdgeContract(
            produced=OutputContract(full, group=SumGroup.TP, may_defer_to_next=True),
            need=InputContract(full),
            residual=full,
            residual_to=full,
        )
        step = bind_entry(edge).prepare
        group = SimpleNamespace(all_reduce=MagicMock(side_effect=lambda h: h * 2))

        def norm(hidden, residual):
            return hidden + residual, hidden + residual

        residual = torch.full((3, 4), 5.0)
        hidden, _ = step(
            comm.UnreducedOutput(torch.ones(3, 4), group=group),
            residual,
            None,
            norm,
        )
        group.all_reduce.assert_called_once()
        torch.testing.assert_close(hidden, torch.full((3, 4), 7.0))
        group.all_reduce.reset_mock()
        hidden, _ = step(torch.full((3, 4), 2.0), residual, None, norm)
        group.all_reduce.assert_not_called()
        torch.testing.assert_close(hidden, torch.full((3, 4), 7.0))

    def test_cross_layer_update_requires_a_lifetime_guarantee(self):
        local = Layout(frozenset())
        stateful_update = SimpleNamespace(
            is_plain_add=False, applied_at_exit=False, outlives_layer=False
        )
        edge = EdgeContract(
            OutputContract(local, update=stateful_update),
            InputContract(local),
            local,
            local,
        )
        with self.assertRaisesRegex(NotImplementedError, "lifetime"):
            bind_exit(edge)


class ProbeRead:
    bind = None
    reads_before_dp_gather = False
    completing_fusions = ()
    gathering_reads = ()
    """A read that marks what it reads: the input is the residual plus 100.
    ``is_plain_norm`` says whether it may stand in for a norm."""

    def __init__(self, is_plain_norm):
        self.is_plain_norm = is_plain_norm
        self.reads = 0

    def init_residual(self, hidden_states):
        return hidden_states

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        self.reads += 1
        return residual + 100, residual

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        return self.read(update.update(hidden_states, residual), norm)


class TestCpPolicyBinding(CustomTestCase):
    def test_bound_cp_return_uses_contract_and_live_group_identity(self):
        from unittest.mock import patch

        from sglang.srt.layers.layer_boundary import boundary
        from sglang.srt.layers.layer_boundary.layout import CpTransportPolicy

        full = Layout(frozenset())
        shard = Layout(frozenset({TokenAxis.ATTN_CP}))
        edge = EdgeContract(
            OutputContract(full, group=SumGroup.TP, may_reduce_scatter=True),
            InputContract(shard),
            shard,
            shard,
            cp_policy=CpTransportPolicy.ATTN_CP_EQUAL,
        )
        tp = SimpleNamespace(ranks=[0, 1])
        cp = SimpleNamespace(ranks=[0, 1])
        with (
            patch.object(
                boundary,
                "_sum_group",
                side_effect=lambda g: cp if g is SumGroup.ATTN_CP else tp,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.layout._cp_gathers_over_attn_cp",
                side_effect=AssertionError("binding reread configuration"),
            ),
        ):
            move = bind_exit(edge)
            self.assertIs(move.output_move, boundary.attn_cp_reduce_scatter_output)
            self.assertTrue(move.output_move_completes_sum)
            # Same size is insufficient, and the contract must not cache handles.
            cp.ranks = [2, 3]
            move = bind_exit(edge)
            self.assertIs(move.output_move, boundary.attn_cp_take_back_output)
            self.assertFalse(move.output_move_completes_sum)

    def test_head_parallel_entry_keeps_symbolic_sum_restriction(self):
        from sglang.srt.layers.layer_boundary.layout import CpTransportPolicy

        full = Layout(frozenset())
        shard = Layout(frozenset({TokenAxis.ATTN_CP}))
        # Even equal TP/CP rank sets do not widen this entry's declared groups.
        edge = EdgeContract(
            OutputContract(full, group=SumGroup.TP, always_partial=True),
            InputContract(shard),
            shard,
            shard,
            cp_policy=CpTransportPolicy.ATTN_CP_EQUAL,
        )
        with self.assertRaises(NotImplementedError):
            bind_entry(edge)

    def test_runtime_moe_gate_does_not_read_an_unused_cp_policy(self):
        from unittest.mock import patch

        from sglang.srt.layers.layer_boundary import layout

        with (
            patch.object(
                layout, "is_moe_input_scattered_across_dp_ranks", return_value=True
            ),
            patch.object(
                layout,
                "resolve_cp_transport_policy",
                side_effect=AssertionError("unused policy read"),
            ),
        ):
            self.assertFalse(layout.moe_gathers_over_moe_cp())

    def test_runtime_cp_classification_matches_resolved_policy(self):
        from unittest.mock import patch

        from sglang.srt.layers.layer_boundary import layout
        from sglang.srt.model_executor.forward_mode import ForwardMode

        for attn_cp in (False, True):
            with (
                self.subTest(attn_cp=attn_cp),
                patch.object(layout, "_cp_gathers_over_attn_cp", return_value=attn_cp),
                patch.object(
                    layout, "is_moe_input_scattered_across_dp_ranks", return_value=False
                ),
                patch.object(layout, "is_enable_moe_cp_allgather", return_value=True),
                patch.object(layout, "moe_cp_gathered_rows", return_value=[2, 2]),
                patch.object(layout, "dsa_use_prefill_cp", return_value=True),
            ):
                policy = layout.resolve_cp_transport_policy()
                self.assertEqual(layout.moe_gathers_over_moe_cp(policy), not attn_cp)
                self.assertEqual(
                    layout.batch_gathers_over_moe_cp(object()), not attn_cp
                )
                self.assertTrue(
                    layout._batch_shards_over_cp(
                        SimpleNamespace(forward_mode=ForwardMode.EXTEND)
                    )
                )
                with patch.object(
                    layout,
                    "_cp_gathers_over_attn_cp",
                    side_effect=AssertionError("decode queried CP"),
                ):
                    self.assertFalse(
                        layout._batch_shards_over_cp(
                            SimpleNamespace(forward_mode=ForwardMode.DECODE)
                        )
                    )
                    self.assertEqual(
                        layout.moe_gathers_over_moe_cp(policy), not attn_cp
                    )


if __name__ == "__main__":
    unittest.main()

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

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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


if __name__ == "__main__":
    unittest.main()

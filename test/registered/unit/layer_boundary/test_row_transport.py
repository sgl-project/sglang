"""Compute rows move independently of the source residual and finish once."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers.layer_boundary import (
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import Layout, TokenAxis
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.row_transport import (
    ComputeTransport,
    RowTransport,
    TransportRows,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class GatheredOperand(ComputeTransport):
    def __init__(self, source, events, rows):
        self.rows = rows
        self.input = torch.cat((source, source + 7))
        self.events = events

    @contextmanager
    def scope(self):
        self.events.append("enter")
        try:
            yield
        finally:
            self.events.append("exit")

    def return_output(self, output):
        self.events.append("sum-return")
        left, right = output.chunk(2)
        return left + right


class TestRowTransport(unittest.TestCase):
    def build(
        self, events, *, attention=False, update=PLAIN_ADD, ordinary_transport=True
    ):
        parallel = fixture.parallel_of(
            attn_dp=2, attn_tp=2 if attention else 1, pp_size=1
        )
        source = Layout.sharded_over(
            TokenAxis.ATTN_DP, axis_sizes={TokenAxis.ATTN_DP: 2}
        )
        rows = TransportRows(source, Layout(frozenset()), source)
        rows_by_variant = {
            variant: rows
            for variant in BatchVariant
            if variant is not BatchVariant.SEQUENCE_PARALLEL
        }
        if not ordinary_transport:
            rows_by_variant[BatchVariant.ORDINARY] = None
        transport = RowTransport(
            rows_by_variant,
            lambda x, batch, context, rows, overlapped: GatheredOperand(
                x, events, rows
            ),
        )
        with fixture.planning(parallel), layer_stack():
            (stage,) = append_stages(
                (
                    declare_attn(row_transport=transport)
                    if attention
                    else declare_ffn(row_transport=transport, update=update),
                    fixture.Norm(),
                )
            )
        return parallel, stage

    def batch(self):
        return SimpleNamespace(
            input_ids=torch.tensor([1, 2]),
            forward_mode=ForwardMode.DECODE,
            residual_stream=None,
            dp_padding_mode=None,
        )

    def test_operand_moves_after_read_and_residual_stays_on_source_rows(self):
        events = []
        parallel, stage = self.build(events)
        batch = self.batch()
        source = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        residual_batch.start(batch)
        with fixture.planning(parallel):
            operand = stage.prepare(source, batch)
            self.assertIs(batch.residual_stream.residual, source)
            torch.testing.assert_close(operand, torch.cat((source * 2, source * 2 + 7)))
            with stage.exit(batch) as output:
                hidden = output.finish(operand * 3)
                with self.assertRaisesRegex(RuntimeError, "already consumed"):
                    output.finish(operand)
        torch.testing.assert_close(hidden, source * 12 + 21)
        self.assertIs(batch.residual_stream.pending.update, PLAIN_ADD)
        self.assertIsNone(batch.residual_stream.transport)
        self.assertEqual(events, ["enter", "sum-return", "exit"])

    def test_finish_without_transport_rows_uses_the_ordinary_boundary(self):
        events = []
        parallel, stage = self.build(events, attention=True, ordinary_transport=False)
        batch = self.batch()
        source = torch.ones(2, 4)
        residual_batch.start(batch)
        with fixture.planning(parallel):
            self.assertFalse(stage.uses_row_transport(batch))
            operand = stage.prepare(source, batch)
            hidden = stage.finish(operand * 3, batch)
        contribution = batch.residual_stream.pending
        self.assertIs(hidden.contribution, contribution)
        torch.testing.assert_close(contribution.value, source * 6)
        self.assertIs(contribution.update, PLAIN_ADD)
        self.assertIs(contribution.owed.group, SumGroup.ATTN_TP)
        self.assertIsNone(batch.residual_stream.transport)
        self.assertEqual(events, [])

    def test_successful_scope_requires_finish_and_error_releases_invocation(self):
        for fails in (False, True):
            with self.subTest(compute_error=fails):
                events = []
                parallel, stage = self.build(events)
                batch = self.batch()
                residual_batch.start(batch)
                with fixture.planning(parallel):
                    stage.prepare(torch.ones(2, 4), batch)
                    with self.assertRaisesRegex(
                        RuntimeError, "compute failed" if fails else "without finish"
                    ):
                        with stage.exit(batch):
                            if fails:
                                raise RuntimeError("compute failed")
                self.assertIsNone(batch.residual_stream.transport)
                self.assertEqual(events, ["enter", "exit"])


if __name__ == "__main__":
    unittest.main()

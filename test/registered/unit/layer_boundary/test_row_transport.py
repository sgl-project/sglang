"""Compute rows move independently of the source residual and finish once."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import test_declared_decoder_boundary as fixture
import torch

from sglang.srt.layers import layernorm_sp
from sglang.srt.layers.layer_boundary import (
    StageKind,
    SumGroup,
    append_stages,
    declare_attn,
    declare_ffn,
    declare_stream_stage,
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
from sglang.srt.runtime_context import ForwardFlags
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator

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
    def build(self, events, *, in_token_order=False, update=PLAIN_ADD):
        parallel = fixture.parallel_of(attn_dp=2, attn_tp=1, pp_size=1)
        source = Layout.sharded_over(
            TokenAxis.ATTN_DP, axis_sizes={TokenAxis.ATTN_DP: 2}
        )
        rows = TransportRows(source, Layout(frozenset()), source)
        transport = RowTransport(
            {
                variant: rows
                for variant in BatchVariant
                if variant is not BatchVariant.SEQUENCE_PARALLEL
            },
            lambda x, batch, context, rows, overlapped: GatheredOperand(
                x, events, rows
            ),
        )
        with fixture.planning(parallel), layer_stack():
            (stage,) = append_stages(
                (
                    declare_attn(row_transport=transport, in_token_order=in_token_order)
                    if in_token_order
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

    def test_precomputed_operand_keeps_the_written_residual_on_its_rows(self):
        """A fused read can supply BF16 input alongside an already sharded FP32 stream."""
        parallel = fixture.parallel_of(attn_dp=1, attn_tp=2)
        batch = self.batch()
        flags = ForwardFlags()
        source = torch.arange(8, dtype=torch.float32).reshape(2, 4) + 0.001
        for sp in (True, False):
            with (
                self.subTest(sp=sp),
                fixture.planning(parallel, sp=True),
                patch_communicator("get_forward", lambda: flags),
                flags.scoped(sp_active=sp),
                patch.object(layernorm_sp, "runs_sp", return_value=sp),
                patch.object(layernorm_sp, "sp_entry_scatter", lambda x: x[:1]),
                patch_communicator(
                    "attention_tensor_model_parallel_all_reduce", lambda x: x * 2
                ),
                patch_communicator("tensor_model_parallel_all_reduce", lambda x: x * 2),
            ):
                with layer_stack():
                    attn, ffn = append_stages(
                        (declare_stream_stage(StageKind.ATTENTION), None),
                        (declare_stream_stage(StageKind.FFN, sparse=True), None),
                    )
                stream = residual_batch.set_written(source, batch)
                expected = source
                for stage, group in ((attn, SumGroup.ATTN_TP), (ffn, SumGroup.TP)):
                    operand = (stream + 1).bfloat16()
                    x = stage.prepare(stream, batch, read_context=operand)
                    # The SP projection already reduced its token shard.
                    output = x * 2 if sp else stage.sum_part(x, batch, group)
                    residual = residual_batch.written_residual(batch)
                    stream = stage.finish(residual + output.float().square(), batch)
                    expected = (
                        expected + (2 * (expected + 1).bfloat16()).float().square()
                    )
                    torch.testing.assert_close(stream, expected, rtol=0, atol=0)
                self.assertIs(residual_batch.take_output(stream, batch), stream)
                self.assertIsNone(batch.residual_stream)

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

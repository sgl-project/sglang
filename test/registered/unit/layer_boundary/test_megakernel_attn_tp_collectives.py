"""A covered megakernel step's attention-TP collectives run the layer boundaries'
gathers, reduce-scatters and the fused reduce-scatter + add + norm of a stage's entry;
a declining one leaves each to SGLang."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.layers.layer_boundary import ops, prepare
from sglang.srt.layers.layer_boundary.adapters import attention
from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_READOUT, PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_forward, get_parallel
from sglang.test import boundary_fixtures as fixture
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _norm(hidden_states, residual=None):
    if residual is None:
        return hidden_states * 10
    residual = hidden_states + residual
    return residual * 10, residual


class TestMegakernelAttnTpCollectives(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        topology = get_parallel().override(
            tp_size=2, tp_rank=1, attn_tp_size=2, attn_tp_rank=1, moe_tp_size=2
        )
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        self.collectives = MagicMock()

    def _covered(self):
        return get_forward().scoped(
            megakernel_slots=MegakernelSlots(attn_tp_collectives=self.collectives)
        )

    def test_the_gather_writes_into_the_buffer_sglang_chose(self):
        x = torch.ones(3, 4)
        self.collectives.all_gather.side_effect = lambda out, x: out.fill_(5)
        with (
            patch.object(attention, "attn_tp_all_gather_into_tensor") as nccl,
            self._covered(),
        ):
            gathered = attention.attn_tp_gather(x, owned=True)
        nccl.assert_not_called()
        out, given = self.collectives.all_gather.call_args.args
        self.assertIs(out, gathered)
        self.assertIs(given, x)
        self.assertEqual(gathered.shape, (6, 4))
        self.assertTrue(torch.all(gathered == 5))

        self.collectives.all_gather.side_effect = lambda out, x: None
        with (
            patch.object(attention, "attn_tp_all_gather_into_tensor") as nccl,
            self._covered(),
        ):
            gathered = attention.attn_tp_gather(x, owned=True)
        nccl.assert_called_once_with(gathered, x)

    def test_the_reduce_scatter_returns_the_slot_slice(self):
        x, part = torch.ones(4, 2), torch.zeros(2, 2)
        self.collectives.reduce_scatter.return_value = part
        with (
            patch.object(ops, "attn_tp_reduce_scatter_tensor") as nccl,
            self._covered(),
        ):
            self.assertIs(ops.attn_tp_reduce_scatter(x), part)
        nccl.assert_not_called()

        self.collectives.reduce_scatter.return_value = None
        with (
            patch.object(ops, "attn_tp_reduce_scatter_tensor") as nccl,
            self._covered(),
        ):
            local = ops.attn_tp_reduce_scatter(x)
        nccl.assert_called_once()
        self.assertTrue(torch.equal(local, x[2:]))  # rank 1's slice

    def test_the_entry_takes_the_fused_reduce_scatter_add_norm(self):
        hidden, residual = torch.ones(4, 2), torch.full((2, 2), 3.0)
        fused = (torch.zeros(2, 2), torch.ones(2, 2))
        self.collectives.reduce_scatter_add_norm.return_value = fused

        def entry(read=NORM_READOUT, residual=residual):
            with self._covered():
                return prepare._attn_tp_reduce_scatter_update_read(
                    hidden, residual, None, _norm, scatters_residual=False, read=read
                )

        self.assertIs(entry(), fused)
        self.collectives.reduce_scatter_add_norm.assert_called_once_with(
            hidden, residual, _norm
        )

        # A read other than the plain add + norm, or no residual to add into, is
        # not offered; a declining slot leaves SGLang's reduce-scatter and read.
        self.collectives.reduce_scatter.return_value = torch.ones(2, 2)
        self.collectives.reduce_scatter_add_norm.reset_mock()
        other_read = MagicMock()
        entry(read=other_read)
        other_read.update_and_read.assert_called_once()
        entry(residual=None)
        self.collectives.reduce_scatter_add_norm.assert_not_called()
        self.collectives.reduce_scatter_add_norm.return_value = None
        normed, written = entry()
        self.assertTrue(torch.equal(written, torch.full((2, 2), 4.0)))
        self.assertTrue(torch.equal(normed, torch.full((2, 2), 40.0)))


class _Unread(torch.Tensor):
    """An attention output the boundary may only hand on: it may look at the shape,
    and any other op or property read fails."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func == torch.Tensor.shape.__get__:
            return super().__torch_function__(func, types, args, kwargs or {})
        raise AssertionError(f"{func} read the attention output")


class TestAttentionOutputReachesTheFusedEntry(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_a_sparse_layers_attention_output_reaches_the_fused_entry_unread(self):
        """attention_output_projection may return a stand-in that only
        reduce_scatter_add_norm consumes: under DP attention with an a2a MoE,
        the boundary hands a sparse layer's attention output to the FFN entry's
        fused reduce-scatter as the same tensor, with no op on it."""
        rows, slice_rows = 4, 2
        for first in (False, True):
            with (
                self.subTest(first=first),
                fixture.planning(fixture.parallel_of(attn_dp=2, attn_tp=2), a2a=True),
            ):
                stages = fixture.make_test_stages(
                    attention_norm=fixture.Norm(),
                    ffn_norm=fixture.Norm(),
                    first=first,
                    sparse=True,
                    previous_sparse=True,
                    next_layer_sparse=True,
                )
                residual = torch.ones(rows if first else slice_rows, 8)
                forward_batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    residual_stream=ResidualStream(residual),
                )
                output = torch.empty(rows, 8).as_subclass(_Unread)
                collectives = MagicMock()
                collectives.reduce_scatter_add_norm.return_value = (
                    torch.zeros(slice_rows, 8),
                    torch.zeros(slice_rows, 8),
                )
                slots = MegakernelSlots(attn_tp_collectives=collectives)
                with get_forward().scoped(megakernel_slots=slots):
                    stages.ffn.prepare(
                        stages.attn.finish(output, forward_batch), forward_batch
                    )
                hidden, given_residual, _ = (
                    collectives.reduce_scatter_add_norm.call_args.args
                )
                self.assertIs(hidden, output)
                self.assertIs(given_residual, residual)


class TestAttentionInputOnSlices(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.addCleanup(attention.get_attn_tp_context().clear_attn_inputs)

    def _attention_input(self, slots, *, first):
        """The input a sparse layer's attention gets under DP attention with an a2a
        MoE (attention TP 2, 4 rows of the DP group), and whether it gathered."""
        gathered = torch.zeros(4, 8)
        gather = MagicMock(return_value=gathered)
        with (
            fixture.planning(fixture.parallel_of(attn_dp=2, attn_tp=2), a2a=True),
            patch.object(ops, "attn_tp_gather", gather),
        ):
            stages = fixture.make_test_stages(
                attention_norm=fixture.Norm(),
                ffn_norm=fixture.Norm(),
                first=first,
                sparse=True,
                previous_sparse=True,
                next_layer_sparse=True,
                qkv_latent_func=lambda hidden_states, forward_batch: hidden_states,
            )
            stream = ResidualStream(None if first else torch.ones(2, 8))
            forward_batch = SimpleNamespace(
                forward_mode=ForwardMode.DECODE, residual_stream=stream
            )
            hidden = (
                torch.ones(4, 8)
                if first
                else stream.record(torch.full((2, 8), 3.0), PLAIN_ADD)
            )
            with get_forward().scoped(megakernel_slots=slots):
                hidden = stages.attn.prepare(hidden, forward_batch)
                on_slices = attention.get_attn_tp_context().attn_input_on_slices
        return hidden, gather.called, on_slices

    def test_a_covered_step_leaves_the_attention_input_on_the_slice(self):
        covered = MegakernelSlots(attn_input_on_slices=True)
        hidden, gathered, on_slices = self._attention_input(covered, first=False)
        self.assertFalse(gathered)
        self.assertTrue(on_slices)
        self.assertTrue(torch.equal(hidden, torch.full((2, 8), 8.0)))  # 2 * (3 + 1)
        # Only the slot may project the slice; SGLang's own projection raises.
        with self.assertRaisesRegex(RuntimeError, "attention-TP slice"):
            get_forward().attn_inputs.fetch_qkv_latent()

        hidden, gathered, on_slices = self._attention_input(
            MegakernelSlots(), first=False
        )
        self.assertTrue(gathered)
        self.assertFalse(on_slices)
        self.assertEqual(hidden.shape, (4, 8))

        # The stack's first layer reads full rows; nothing gathers, nothing is sliced.
        hidden, gathered, on_slices = self._attention_input(covered, first=True)
        self.assertFalse(gathered)
        self.assertFalse(on_slices)
        self.assertEqual(hidden.shape, (4, 8))


if __name__ == "__main__":
    unittest.main()

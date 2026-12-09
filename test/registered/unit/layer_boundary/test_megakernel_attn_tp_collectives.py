"""A covered megakernel step's attention-TP collectives run the layer boundaries'
gathers, reduce-scatters and the fused reduce-scatter + add + norm of a stage's entry;
a declining one leaves each to SGLang."""

import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.plugin_kernels.nvidia.spec import MegakernelSlots
from sglang.srt.layers.layer_boundary import ops, prepare
from sglang.srt.layers.layer_boundary.adapters import attention
from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_READOUT
from sglang.srt.runtime_context import get_context, get_forward, get_parallel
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


if __name__ == "__main__":
    unittest.main()

"""Unit tests for TP4 NVLink deferred reduction and fused residual-gate epilogue."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.kda_kernels.residual_gate_add_jit import (
    can_use_residual_gate_add_tp4,
)
from sglang.kernels.ops.diffusion.common.partial_sum import MultiRankPartialSum
from sglang.multimodal_gen.runtime.distributed.device_communicators import (
    tp_peer_partial as tpp,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    RowParallelLinear,
    UnquantizedLinearMethod,
)


class TestTp4PeerPartial(unittest.TestCase):
    def test_multi_rank_partial_sum_reduce_canonical_fp32(self):
        p = tuple(torch.randn(2, 8, dtype=torch.bfloat16) for _ in range(4))
        mp = MultiRankPartialSum(
            partials=p, reduced=p, semaphores=(), rank=0, shape=(2, 8)
        )
        got = mp.reduce()
        expected = sum(x.float() for x in p).to(torch.bfloat16)
        self.assertTrue(torch.equal(got, expected))

    def test_defers_reduce_tp2_default_and_tp4_opt_in(self):
        # Exact type(layer) is RowParallelLinear required by defers_reduce.
        l2 = object.__new__(RowParallelLinear)
        l2.quant_method = object.__new__(UnquantizedLinearMethod)
        l2.tp_size = 2
        l2.reduce_results = True

        l4 = object.__new__(RowParallelLinear)
        l4.quant_method = object.__new__(UnquantizedLinearMethod)
        l4.tp_size = 4
        l4.reduce_results = True

        self.assertTrue(tpp.defers_reduce(l2))
        self.assertFalse(tpp.defers_reduce(l4))
        self.assertTrue(tpp.defers_reduce(l4, allow_tp4=True))

        l4.reduce_results = False
        self.assertFalse(tpp.defers_reduce(l4, allow_tp4=True))

    def test_retired_buffers_retained_when_captured_in_graph(self):
        state = tpp.Tp4PeerPartials()
        state.inited = True
        state.rank = 0
        state.group = object()
        state.cpu_group = object()
        state.semaphores = (torch.zeros(32, dtype=torch.int32),) * 4
        p_small = (torch.zeros(64, dtype=torch.bfloat16),) * 4
        r_small = (torch.zeros(64, dtype=torch.bfloat16),) * 4
        state.buffers[torch.bfloat16] = [p_small, r_small, 64, False]

        # Simulate graph capture hitting small buffer
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            res = state.next_buffers(32, torch.bfloat16)
        self.assertIsNotNone(res)
        self.assertTrue(state.buffers[torch.bfloat16][3])

        # Capture miss on larger buffer returns None cleanly without collectives
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            self.assertIsNone(state.next_buffers(128, torch.bfloat16))

        # Eager regrow retires the graph-captured entry instead of freeing it
        p_big = torch.zeros(128, dtype=torch.bfloat16)
        r_big = torch.zeros(128, dtype=torch.bfloat16)
        with (
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
            patch("torch.cuda.synchronize"),
            patch("torch.distributed.barrier"),
            patch("torch.distributed.all_reduce"),
            patch.object(tpp, "ipc_shareable_zeros", side_effect=[p_big, r_big]),
            patch.object(
                tpp,
                "_open_all_peers",
                side_effect=lambda t, *_: (t,) * 4,
            ),
        ):
            res_big = state.next_buffers(128, torch.bfloat16)
        self.assertIsNotNone(res_big)
        self.assertEqual(len(state._retired_buffers), 1)
        self.assertIs(state._retired_buffers[0][0], p_small)

    def test_can_use_residual_gate_add_tp4_rejects_cpu_and_fp32(self):
        r = torch.randn(4, 16, dtype=torch.bfloat16)
        g = torch.randn(1, 16, dtype=torch.bfloat16)
        self.assertFalse(can_use_residual_gate_add_tp4(r, g))
        if torch.cuda.is_available():
            rc = r.cuda()
            gc = g.cuda()
            self.assertTrue(can_use_residual_gate_add_tp4(rc, gc))
            self.assertFalse(can_use_residual_gate_add_tp4(rc.float(), gc.float()))


if __name__ == "__main__":
    unittest.main()

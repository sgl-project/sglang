import unittest
from types import SimpleNamespace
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
        for size in (2, 4):
            with self.subTest(tp_size=size):
                group = SimpleNamespace(world_size=size, rank_in_group=0)
                layer = RowParallelLinear(16, 8, tp_group=group, bias=False)
                self.assertEqual(tpp.defers_reduce(layer), size == 2)
                self.assertTrue(tpp.defers_reduce(layer, allow_tp4=True))
                layer.reduce_results = False
                self.assertFalse(tpp.defers_reduce(layer, allow_tp4=True))

    def test_capture_pins_buffers_and_larger_shapes_fall_back(self):
        state = tpp.Tp4PeerPartials()
        partials = tuple(torch.empty(64, dtype=torch.bfloat16) for _ in range(4))
        state.buffers[torch.bfloat16] = [partials, partials, 64, False]
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            captured = state.next_buffers(32, torch.bfloat16)
        self.assertIsNone(state.next_buffers(128, torch.bfloat16))
        with patch("torch.cuda.is_current_stream_capturing", return_value=False):
            reused = state.next_buffers(64, torch.bfloat16)
        for a, b in zip(captured[0], reused[0]):
            self.assertEqual(a.data_ptr(), b.data_ptr())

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

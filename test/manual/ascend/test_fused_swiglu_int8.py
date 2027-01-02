"""Run with the decode worker's Python on an Ascend 910B4 with CANN 9.2."""

import unittest

import torch
import torch_npu  # noqa: F401 - registers the NPU operators and graph API

from sglang.srt.hardware_backend.npu.moe.activation import (
    NPUGroupedSwigluInt8Quant,
    _clipped_swiglu_quant,
)


class TestFusedSwigluInt8(unittest.TestCase):
    def setUp(self):
        # A low limit makes pre-SiLU vs post-SiLU clipping distinguishable.
        self.limit = 1.5
        self.activation = NPUGroupedSwigluInt8Quant(self.limit)
        generator = torch.Generator().manual_seed(1206)
        self.x = (torch.randn(32, 4608, generator=generator) * 4).bfloat16().npu()
        self.x[0].zero_()
        self.x[16:].fill_(float("nan"))

    def check_result(self, output, x, groups, kind):
        q, scale = (t.cpu() for t in output)
        ref_q, ref_s = _clipped_swiglu_quant(x, self.limit, groups, kind)
        ref_q, ref_s = ref_q.cpu(), ref_s.cpu()
        torch.testing.assert_close(scale, ref_s, rtol=2e-5, atol=0)
        # CANN uses rint. The eager reference uses floor(x + 0.5).
        torch.testing.assert_close(q.int(), ref_q.int(), rtol=0, atol=1)
        self.assertEqual(q.dtype, torch.int8)
        zero = ref_s == 1e-30
        torch.testing.assert_close(q[zero], ref_q[zero], rtol=0, atol=0)

    def test_packed(self):
        counts = torch.tensor([5, 0, 11], device="npu")
        for width in (2048, 4608):
            x = self.x[:, :width].contiguous()
            for kind, groups in ((1, counts), (0, counts.cumsum(0))):
                with self.subTest(width=width, kind=kind):
                    result = self.activation._apply_activation(x, groups, kind)
                    self.check_result(result, x, groups, kind)

    def test_expert_capacity(self):
        x = self.x.view(4, 8, 4608).clone()
        counts = torch.tensor([2, 0, 0, 0], device="npu")
        x[0, 2:].fill_(float("nan"))
        result = self.activation._apply_activation(x, counts, 1)
        self.check_result(result, x, counts, 1)

    def test_profile_shape(self):
        x = self.x[:16].repeat(144, 1)
        counts = torch.tensor([0, 7, 132, 1] * 12, device="npu")
        x[1680:].fill_(float("nan"))
        result = self.activation._apply_activation(x, counts, 1)
        self.check_result(result, x, counts, 1)

    def test_graph_replay(self):
        counts = torch.tensor([5, 0, 11], device="npu")
        self.activation._apply_activation(self.x, counts, 1)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = self.activation._apply_activation(self.x, counts, 1)
        for updated in ([0, 0, 0], [1, 0, 6], [5, 0, 11]):
            counts.copy_(torch.tensor(updated, device="npu"))
            graph.replay()
            self.check_result(output, self.x, counts, 1)


if __name__ == "__main__":
    unittest.main()

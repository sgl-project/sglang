import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import residual_gate_add
from sglang.multimodal_gen.runtime.models.dits.krea2 import _krea2_silu_mul


class TestKrea2SwigluFusion(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_silu_mul_matches_eager(self):
        torch.manual_seed(0)
        for shape in [(1, 512, 16384), (2, 33, 6912)]:
            gate = torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 4
            up = torch.randn(*shape, device="cuda", dtype=torch.bfloat16)
            self.assertTrue(torch.equal(F.silu(gate) * up, _krea2_silu_mul(gate, up)))

    def test_eager_fallback_cpu(self):
        torch.manual_seed(1)
        gate = torch.randn(2, 7, 16)
        up = torch.randn(2, 7, 16)
        self.assertTrue(torch.equal(F.silu(gate) * up, _krea2_silu_mul(gate, up)))


class TestKrea2ResidualGateAddSite(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_chunk_gate_matches_eager(self):
        torch.manual_seed(2)
        for batch in (1, 2):
            hidden = torch.randn(batch, 128, 6144, device="cuda", dtype=torch.bfloat16)
            update = torch.randn_like(hidden)
            mod = torch.randn(batch, 1, 6 * 6144, device="cuda", dtype=torch.bfloat16)
            gate = mod.chunk(6, dim=-1)[0]
            expected = hidden + gate * update
            actual = residual_gate_add(hidden, update, gate)
            self.assertTrue(torch.equal(expected, actual))


if __name__ == "__main__":
    unittest.main()

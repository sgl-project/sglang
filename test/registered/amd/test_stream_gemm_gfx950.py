"""gfx950 weight-streaming BF16 GEMM (stream_gemm_gfx950): every tuned row range at its ends and an odd middle
width against an FP64 reference and the incumbent path (row-major split-K Triton / hipBLASLt), bitwise run-to-run
reproducibility, CUDA-graph capture, and the applies() contract (row ranges, shapes, dtypes, layouts).
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestStreamGemmGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.gemm import bf16_tiled_small_m_gemm as bt
        from sglang.kernels.ops.gemm import stream_gemm_gfx950 as sg

        cls.sg, cls.bt = sg, bt
        cls.gen = torch.Generator(device="cuda").manual_seed(0)

    def rand(self, *shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=self.gen) * scale).to(
            torch.bfloat16
        )

    def widths(self):
        for (n, k), ranges in self.sg.LAUNCH.items():
            for lo, hi, _ in ranges:
                for m in sorted({lo, (lo + hi) // 2 | 1, hi}):
                    yield n, k, m

    def incumbent(self, x, w):
        bt = self.bt
        return (
            bt.rowmajor_gemm(x, w) if bt.rowmajor_gemm_applies(x, w) else F.linear(x, w)
        )

    def test_matches_reference_and_incumbent(self):
        sg = self.sg
        weights = {}
        for n, k, m in self.widths():
            with self.subTest(n=n, k=k, m=m):
                w = weights.setdefault((n, k), self.rand(n, k, scale=0.02))
                x = self.rand(m, k)
                self.assertTrue(sg.stream_gemm_applies(x, w))
                y = sg.stream_gemm(x, w)
                self.assertEqual((y.dtype, tuple(y.shape)), (torch.bfloat16, (m, n)))
                ref = x.double() @ w.double().T
                inc = self.incumbent(x, w).double()
                err = (y.double() - ref).abs().max().item()
                err_inc = (inc - ref).abs().max().item()
                # same products and FP32 accumulation as the incumbent: within one extra BF16 rounding step of it
                ulp = 2.0 ** (torch.floor(torch.log2(ref.abs().max())).item() - 7)
                self.assertLessEqual(err, err_inc + ulp)
                self.assertLessEqual((y.double() - inc).abs().max().item(), 2 * ulp)
                self.assertTrue(
                    torch.equal(y, sg.stream_gemm(x, w))
                )  # fixed summation order

    def test_graph_capture(self):
        sg = self.sg
        n, k = next(iter(sg.LAUNCH))
        m = sg.LAUNCH[(n, k)][0][1]
        w = self.rand(n, k, scale=0.02)
        x = self.rand(m, k)
        eager = sg.stream_gemm(x, w)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
            out = sg.stream_gemm(x, w)
        x.copy_(self.rand(m, k))
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out, sg.stream_gemm(x, w)))
        self.assertFalse(torch.equal(out, eager))

    def test_applies_contract(self):
        sg = self.sg
        n, k = next(iter(sg.LAUNCH))
        lo, hi, _ = sg.LAUNCH[(n, k)][0]
        w = self.rand(n, k, scale=0.02)
        self.assertTrue(sg.stream_gemm_applies(self.rand(lo, k), w))
        self.assertFalse(sg.stream_gemm_applies(self.rand(lo - 1, k), w))
        self.assertFalse(sg.stream_gemm_applies(self.rand(lo, k).float(), w.float()))
        self.assertFalse(sg.stream_gemm_applies(self.rand(k, lo).T, w))
        self.assertFalse(sg.stream_gemm_applies(self.rand(lo, k), self.rand(n // 2, k)))
        self.assertFalse(
            sg.stream_gemm_applies(
                self.rand(max(r[1] for r in sg.LAUNCH[(n, k)]) + 1, k), w
            )
        )


if __name__ == "__main__":
    unittest.main()

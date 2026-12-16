"""Vendored uTLX bridge: eager, HIP graphs and torch.compile on gfx1250."""

import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.layers import linear
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    torch.version.hip and torch.cuda.is_available(), "ROCm GPU required"
)
class TestTlxDiffusionLinear(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName:
            raise unittest.SkipTest("gfx1250 required")
        from sglang.kernels.ops.gemm.tlx_mm_gfx1250 import mm  # noqa: F401

    @torch.no_grad()
    def test_eager_graph_and_compile(self):
        for shape in ((512, 6144, 6144), (4112, 6144, 24576)):
            with self.subTest(shape=shape):
                self.check_shape(*shape)

    def check_shape(self, m, n, k):
        x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((n, k), device="cuda", dtype=x.dtype)
        with patch.object(linear, "_USE_TLX_GEMM", True):

            def call():
                return linear.apply_unquantized_linear(x, weight)

            out = call()
            another = call()
            self.assertNotEqual(out.data_ptr(), another.data_ptr())
            torch.testing.assert_close(out, another, atol=0, rtol=0)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                call()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call()
            captured.fill_(float("nan"))
            x.mul_(0.5)
            weight.mul_(0.5)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, call(), atol=0, rtol=0)
            compiled = torch.compile(
                linear.apply_unquantized_linear, fullgraph=True, mode="reduce-overhead"
            )
            for _ in range(3):
                torch.testing.assert_close(compiled(x, weight), call(), atol=0, rtol=0)
            reference = x.float() @ weight.T.float()
            error = captured.float() - reference
            self.assertTrue(torch.isfinite(captured).all())
            self.assertLessEqual(
                float(error.square().mean().sqrt() / reference.square().mean().sqrt()),
                0.008,
            )


if __name__ == "__main__":
    unittest.main()

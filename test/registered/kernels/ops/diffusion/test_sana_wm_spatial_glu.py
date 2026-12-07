"""SANA-WM NCHW bias-first depthwise and rounded GLU."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.kda_kernels.sana_wm_spatial_glu import sana_wm_spatial_glu
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def reference(x, w, b):
    chunks = F.conv2d(x, w, b, padding=1, groups=x.shape[1]).chunk(2, dim=1)
    return chunks[0] * F.silu(chunks[1])


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestSanaWMSpatialGLU(unittest.TestCase):
    def assert_same_bits(self, actual, expected):
        self.assertTrue(
            torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        )

    @torch.inference_mode()
    def test_borders_and_rounded_bias(self):
        torch.manual_seed(42)
        for shape in ((2, 18, 5, 7), (1, 4, 1, 1), (1, 32, 22, 40)):
            x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(shape[1], 1, 3, 3, device=x.device, dtype=x.dtype)
            b = torch.randn(shape[1], device=x.device, dtype=x.dtype)
            for bias in (b, torch.zeros_like(b)):
                result = sana_wm_spatial_glu(x, w, bias)
                self.assertTrue(result.is_contiguous())
                self.assert_same_bits(result, reference(x, w, bias))
        with self.assertRaises(ValueError):
            sana_wm_spatial_glu(x.to(memory_format=torch.channels_last), w, b)

    @torch.inference_mode()
    def test_live_graph_inputs(self):
        x = torch.randn((2, 32, 22, 40), device="cuda", dtype=torch.bfloat16)
        w = torch.randn(32, 1, 3, 3, device=x.device, dtype=x.dtype)
        b = torch.randn(32, device=x.device, dtype=x.dtype)
        sana_wm_spatial_glu(x, w, b)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = sana_wm_spatial_glu(x, w, b)
        x.neg_()
        graph.replay()
        self.assert_same_bits(result, reference(x, w, b))


if __name__ == "__main__":
    unittest.main()

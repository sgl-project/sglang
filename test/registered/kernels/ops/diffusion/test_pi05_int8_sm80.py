# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.version.cuda
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (8, 0),
    "Requires CUDA SM80",
)
class TestPi05Int8SM80(CustomTestCase):
    @torch.no_grad()
    def test_gelu_quant(self):
        from sglang.kernels.ops.diffusion import pi05_gelu_quant
        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
        from sglang.srt.layers.activation import GeluAndMul

        torch.manual_seed(47)
        for rows, width in [(50, 4096), (918, 16384)]:
            x = torch.randn(rows, 2 * width, device="cuda", dtype=torch.bfloat16)
            x[0].zero_()
            ref = per_token_quant_int8(GeluAndMul(approximate="tanh")(x))
            for actual, expected in zip(pi05_gelu_quant(x), ref):
                self.assertTrue(torch.equal(actual, expected))

    @torch.no_grad()
    def test_negative_views(self):
        from sglang.kernels.ops.diffusion import pi05_gelu_quant, pi05_split_k

        x = torch.randn(50, 8192, device="cuda", dtype=torch.bfloat16)
        with self.assertRaises(ValueError):
            pi05_gelu_quant(torch._neg_view(x))
        a = torch.zeros(50, 2048, device="cuda", dtype=torch.int8)
        w = torch.zeros(1024, 2048, device="cuda", dtype=torch.int8)
        sa = torch.ones(50, 1, device="cuda")
        sw = torch.ones(1024, device="cuda")
        with self.assertRaises(ValueError):
            pi05_split_k(a, w, sa, torch._neg_view(sw))

    @torch.no_grad()
    def test_projection(self):
        from sgl_kernel import int8_scaled_mm

        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
        from sglang.multimodal_gen.runtime.vla.pi05_int8 import Pi05Int8Linear

        torch.manual_seed(15)
        for k, rows, bias in [
            (2048, 50, False),
            (4096, 50, False),
            (2048, 49, False),
            (4096, 50, True),
        ]:
            layer = Pi05Int8Linear.from_module(
                torch.nn.Linear(k, 1024, bias=bias, device="cuda", dtype=torch.bfloat16)
            )
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)

            def check(y):
                a, scale = per_token_quant_int8(x)
                expected = int8_scaled_mm(
                    a,
                    layer.weight.t(),
                    scale,
                    layer.weight_scale,
                    torch.bfloat16,
                    layer.bias,
                )
                self.assertTrue(torch.equal(y, expected))

            from sglang.kernels.ops import diffusion

            with patch.object(
                diffusion, "pi05_split_k", wraps=diffusion.pi05_split_k
            ) as split:
                check(layer(x))
                split.assert_not_called()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    y = layer(x)
                self.assertEqual(split.call_count, int(rows == 50 and not bias))
            x.normal_()
            graph.replay()
            check(y)

    @torch.no_grad()
    def test_adarms_quant(self):
        from sglang.kernels.ops.diffusion import pi05_adarms_quant
        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

        gen = torch.Generator(device="cuda").manual_seed(783)
        for magnitude in (0.0, 1e-5, 1.0, 1000.0):
            x = (
                torch.randn(
                    1, 50, 1024, device="cuda", dtype=torch.bfloat16, generator=gen
                )
                * magnitude
            )
            modulation = torch.randn(1, 3072, device="cuda", generator=gen)
            if magnitude == 0:
                modulation.zero_()
            scale, shift, gate = modulation.unsqueeze(1).chunk(3, -1)
            r = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
            y = (x * r * (1 + scale) + shift).bfloat16()
            ref_q, ref_s = per_token_quant_int8(y.view(50, -1))
            q, s, g = pi05_adarms_quant(x, modulation, 1e-6)
            self.assertTrue(torch.equal(q, ref_q))
            self.assertTrue(torch.equal(s, ref_s))
            self.assertTrue(torch.equal(g, gate.bfloat16()))
        with self.assertRaises(ValueError):
            pi05_adarms_quant(x[:, :49], modulation, 1e-6)


if __name__ == "__main__":
    unittest.main()

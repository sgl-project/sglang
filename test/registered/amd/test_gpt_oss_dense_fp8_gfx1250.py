"""gfx1250 SGLANG_GFX1250_GPT_OSS_DENSE_FP8: the qkv input norm-quant at GPT-OSS's hidden width 2880 and the FP8 linear.

Regression: with the switch on, the gfx1250 read first went to the Triton group quant with group_size = 2880,
which pads the row to 4096 and cannot reshape it (fails before the GEMM); the switch routes it to the HIP kernel.
Guards: the per-token read (with and without the residual add) gives e4m3fn [M, 2880] and fp32 [M, 1] with
scale = max(amax, 1e-10)/448 of the FP32 norm, the BF16 residual of the FP32 sum, finite zero rows; the same
outputs after CUDA-graph replay with new inputs; and Gfx1250DenseFp8LinearMethod matches an fp64 reference over its
own quantized operands for a pre-quantized (tuple) input and a BF16 input, eagerly and in a replayed graph.
"""

import unittest
from unittest import mock

import torch

from sglang.srt.layers.layer_boundary.residual import add_norm
from sglang.srt.layers.quantization.gfx1250_dense_fp8 import (
    Gfx1250DenseFp8LinearMethod,
)
from sglang.srt.utils.device import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

H = 2880
EPS = 1e-5


def _reference_norm(x, residual, weight):
    s = x.float() if residual is None else x.float() + residual.float()
    y = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    scale = y.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
    return y, scale, s.to(torch.bfloat16)


class _Linear(torch.nn.Module):
    def __init__(self, n, k, bias):
        super().__init__()
        self.quant_method = Gfx1250DenseFp8LinearMethod()
        # create_weights allocates on the default device; the server loads weights under a CUDA device scope.
        with torch.device("cuda"):
            self.quant_method.create_weights(self, k, [n], k, n, torch.bfloat16)
        self.bias = (
            torch.nn.Parameter(torch.randn(n, device="cuda", dtype=torch.bfloat16))
            if bias
            else None
        )


@unittest.skipUnless(is_gfx1250_supported(), "requires an AMD gfx1250 GPU")
class TestGptOssDenseFp8Gfx1250(CustomTestCase):
    def setUp(self):
        patcher = mock.patch.object(add_norm, "_hip_per_token_norm_quant", True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _check_norm(self, out, x, residual, weight):
        (q, scale), *rest = out if residual is not None else (out,)
        y, scale_ref, res_ref = _reference_norm(x, residual, weight)
        self.assertEqual(q.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(q.shape), (x.shape[0], H))
        self.assertEqual(tuple(scale.shape), (x.shape[0], 1))
        self.assertTrue(scale.is_contiguous())
        torch.testing.assert_close(scale, scale_ref, rtol=2e-3, atol=0)
        deq = q.float() * scale
        self.assertTrue(torch.isfinite(deq).all())
        err = (deq - y).abs().amax(-1) / y.abs().amax(-1).clamp_min(1e-30)
        self.assertLessEqual(err.max().item(), 1 / 16 + 1e-3)
        if residual is not None:
            self.assertTrue(torch.equal(rest[0], res_ref))

    def test_norm_read_2880(self):
        weight = 1 + 0.1 * torch.randn(H, device="cuda", dtype=torch.bfloat16)
        for m in (1, 168):
            for with_residual in (False, True):
                x = torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
                residual = (
                    torch.randn(m, H, device="cuda", dtype=torch.bfloat16)
                    if with_residual
                    else None
                )
                if m > 1:
                    x[-1] = 0
                    if residual is not None:
                        residual[-1] = 0
                run = lambda: add_norm._fused_rmsnorm_fp8_per_token_quant(  # noqa: E731
                    x, weight, EPS, residual=residual
                )
                self._check_norm(run(), x, residual, weight)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = run()
                x.copy_(torch.randn_like(x))
                if residual is not None:
                    residual.copy_(torch.randn_like(residual))
                graph.replay()
                torch.cuda.synchronize()
                self._check_norm(captured, x, residual, weight)

    def test_linear_tuple_and_bf16_inputs(self):
        torch.manual_seed(0)
        for n, k, bias in ((2560, 2880, True), (2880, 2048, True), (512, 2880, False)):
            layer = _Linear(n, k, bias)
            layer.weight.data.copy_(
                torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
            )
            layer.quant_method.process_weights_after_loading(layer)
            for t in (layer.weight, layer.weight_scale, layer.bias):
                self.assertTrue(t is None or t.is_cuda)
            w64 = layer.weight.double() * layer.weight_scale.double()[:, None]
            b64 = 0.0 if layer.bias is None else layer.bias.double()
            x = torch.randn(168, k, device="cuda", dtype=torch.bfloat16)
            xq_scale = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448.0
            xq = (x.float() / xq_scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            for inp in ((xq, xq_scale), x):
                run = lambda inp=inp: layer.quant_method.apply(  # noqa: E731
                    layer, inp, layer.bias
                )
                ref = (xq.double() * xq_scale.double()) @ w64.T + b64
                out = run()
                tol = 1e-2 * ref.abs().max().item()
                torch.testing.assert_close(out.double(), ref, atol=tol, rtol=1e-2)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = run()
                captured.fill_(float("nan"))
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(captured.double(), ref, atol=tol, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()

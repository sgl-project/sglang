"""SM107 operator checks. Run with pytest on a Rubin worker."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.quantization.dsv41_mxfp4 import linear_mxfp4, refresh_side_weight
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 7),
    "needs Rubin",
)
class TestDenseMXFP4OnRubin(CustomTestCase):
    def test_block_checkpoint_before_linear_postprocessing(self):
        # The model sees 32x32 block scales before the MXFP8 swizzle exists.
        w = torch.randn(128, 128, device="cuda").to(torch.float8_e4m3fn)
        method = SimpleNamespace(
            use_mxfp8=False,
            block_fp8_as_mxfp8=True,
            weight_block_size=[32, 32],
            mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        )
        layer = SimpleNamespace(
            weight=w,
            weight_scale_inv=torch.ones(4, 4, device="cuda"),
            quant_method=method,
            bias=None,
        )
        refresh_side_weight(layer, sm=107, batch_invariant=False)
        self.assertIsNotNone(layer.dsv41_mxfp4)
        layer.weight_scale_inv.fill_(0.5)
        refresh_side_weight(layer, sm=107, batch_invariant=False)
        x = torch.randn(16, 128, device="cuda", dtype=torch.bfloat16)
        y = Fp8LinearMethod.apply(method, layer, x)
        ref = torch.nn.functional.linear(x, w.bfloat16() * 0.5)
        self.assertGreater(
            torch.nn.functional.cosine_similarity(
                y.float().flatten(), ref.float().flatten(), dim=0
            ).item(),
            0.97,
        )

    def test_projection_shapes_and_replay(self):
        torch.manual_seed(41)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for n, k in [
                (1792, 5120),
                (32768, 1280),
                (5120, 8192),
                (4608, 5120),
                (5120, 2304),
            ]:
                with self.subTest(n=n, k=k):
                    method = SimpleNamespace(
                        use_mxfp8=True,
                        mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
                    )
                    w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
                    scales = torch.full(
                        (n, k // 32), 127, dtype=torch.uint8, device="cuda"
                    )
                    layer = SimpleNamespace(
                        weight=w,
                        weight_scale_inv=scales,
                        quant_method=method,
                        bias=None,
                    )
                    refresh_side_weight(layer, sm=107, batch_invariant=False)
                    self.assertIsNotNone(layer.dsv41_mxfp4)
                    for m in [1, 104, 312, 2048]:
                        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
                        y = Fp8LinearMethod.apply(method, layer, x)
                        self.assertEqual(y.shape, (m, n))
                        ref = torch.nn.functional.linear(x, w.bfloat16())
                        self.assertGreater(
                            torch.nn.functional.cosine_similarity(
                                y.float().flatten(), ref.float().flatten(), dim=0
                            ).item(),
                            0.97,
                        )
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        captured = Fp8LinearMethod.apply(method, layer, x)
                    x.normal_()
                    g.replay()
                    torch.testing.assert_close(
                        captured, linear_mxfp4(x, layer.dsv41_mxfp4), rtol=0, atol=0
                    )
                    scales.fill_(126)
                    before = captured.clone()
                    refresh_side_weight(layer, sm=107, batch_invariant=False)
                    g.replay()
                    torch.testing.assert_close(
                        captured, before * 0.5, rtol=0.01, atol=0.01
                    )


if __name__ == "__main__":
    unittest.main()

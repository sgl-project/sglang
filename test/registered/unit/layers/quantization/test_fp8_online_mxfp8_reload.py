"""GPU regression tests for online MXFP8 weight hot-reload and CUDA graph stability.

Regression for #56522:
1. Fp8LinearMethod lacked restore_weights_before_loading(), so hot reload copied
   incoming BF16/FP16 weights into float8_e4m3fn storage and postprocess_weights()
   crashed with RuntimeError: Unsupported dtype torch.float8_e4m3fn.
2. _quantize_mxfp8_weights() rebound layer.weight.data and
   layer.weight_scale_inv.data out-of-place, invalidating storage pointers held
   by captured CUDA graphs when recapture_cuda_graph=False.
"""

import unittest
from unittest import mock

import torch
import torch.nn as nn

from sglang.srt.layers.quantization import halops_mxfp8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.srt.layers.quantization.halops_mxfp8 import swizzle_scale_to_sfatom
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _dequant_mxfp8(qweight: torch.Tensor, scale_u8: torch.Tensor) -> torch.Tensor:
    n, k = qweight.shape
    scale_fp32 = (scale_u8.to(torch.int32) << 23).view(torch.float32)
    return (
        qweight.float().view(n, k // 32, 32) * scale_fp32.unsqueeze(-1)
    ).view(n, k)


def _make_online_mxfp8_layer(
    n: int,
    k: int,
    params_dtype: torch.dtype = torch.bfloat16,
    backend: Mxfp8DenseGemmBackend = Mxfp8DenseGemmBackend.XPU_SCALED_MM,
):
    cfg = Fp8Config(
        is_checkpoint_fp8_serialized=False,
        weight_block_size=None,
        activation_scheme="dynamic",
        use_mxfp8=True,
    )
    cfg.convert_mxfp8_to_block_fp8 = False
    method = Fp8LinearMethod(cfg)
    method.mxfp8_dense_backend = backend

    layer = nn.Module()
    layer.quant_method = method
    sentinel_loader = object()
    method.create_weights(
        layer,
        k,
        [n],
        k,
        n,
        params_dtype=params_dtype,
        weight_loader=sentinel_loader,
        skip_block_quant_check=True,
    )
    layer = layer.cuda()
    return layer, method, sentinel_loader


class TestFp8OnlineMxfp8HotReload(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")

    def test_hot_reload_restores_dtype_and_preserves_pointers(self):
        """Full restore -> reload -> postprocess cycle for BF16 and FP16."""
        device = torch.device("cuda")
        for params_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(params_dtype=params_dtype):
                layer, _, sentinel_loader = _make_online_mxfp8_layer(
                    128, 256, params_dtype=params_dtype
                )
                weight_param_obj = layer.weight
                g = torch.Generator(device="cuda").manual_seed(0)
                w1 = torch.randn((128, 256), generator=g, device="cuda").to(
                    params_dtype
                )
                layer.weight.data.copy_(w1)
                DefaultModelLoader.postprocess_weights(layer, device)

                self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                self.assertEqual(layer.weight_scale_inv.dtype, torch.uint8)
                self.assertTrue(layer.weight_scale_inv.format_ue8m0)
                w_ptr = layer.weight.data_ptr()
                s_ptr = layer.weight_scale_inv.data_ptr()
                scale_param_obj = layer.weight_scale_inv

                # Hot reload to new weights w2
                DefaultModelLoader.restore_weights_before_loading(layer, device)
                self.assertEqual(layer.weight.dtype, params_dtype)
                self.assertIs(layer.weight, weight_param_obj)
                self.assertIs(layer.weight.weight_loader, sentinel_loader)

                # Idempotent second restore (as in weight_updater rollback) must
                # keep the stashed FP8 buffer intact.
                DefaultModelLoader.restore_weights_before_loading(layer, device)
                self.assertEqual(layer.weight.dtype, params_dtype)

                w2 = (
                    torch.randn((128, 256), generator=g, device="cuda").to(
                        params_dtype
                    )
                    * 3.0
                )
                layer.weight.data.copy_(w2)
                DefaultModelLoader.postprocess_weights(layer, device)

                self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                self.assertIs(layer.weight, weight_param_obj)
                self.assertIs(layer.weight_scale_inv, scale_param_obj)
                self.assertIs(layer.weight.weight_loader, sentinel_loader)
                self.assertEqual(layer.weight.data_ptr(), w_ptr)
                self.assertEqual(layer.weight_scale_inv.data_ptr(), s_ptr)
                self.assertIsNone(getattr(layer, "_packed_weight_buf", None))

                # Verify updated quantized weights match w2 (not stale w1)
                deq_w2 = _dequant_mxfp8(layer.weight.data, layer.weight_scale_inv.data)
                torch.testing.assert_close(deq_w2, w2.float(), rtol=0.15, atol=0.15)
                self.assertGreater((deq_w2 - w1.float()).abs().max().item(), 1.0)

    def test_captured_cuda_graph_observes_reloaded_mxfp8_weights(self):
        """Captured CUDA graphs reading weight & scale see new weights without recapture."""
        device = torch.device("cuda")
        layer, _, _ = _make_online_mxfp8_layer(128, 256, params_dtype=torch.bfloat16)

        w1 = torch.full((128, 256), 1.0, dtype=torch.bfloat16, device="cuda")
        layer.weight.data.copy_(w1)
        DefaultModelLoader.postprocess_weights(layer, device)
        w_ptr = layer.weight.data_ptr()
        s_ptr = layer.weight_scale_inv.data_ptr()

        x = torch.ones((4, 256), dtype=torch.float32, device="cuda")
        out = torch.empty((4, 128), dtype=torch.float32, device="cuda")

        def run_step():
            deq = _dequant_mxfp8(layer.weight.data, layer.weight_scale_inv.data)
            out.copy_(x @ deq.T)

        # Warmup and capture CUDA graph on initial weights (w1 = 1.0 -> out = 256.0)
        run_step()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_step()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, 256.0))

        # Hot reload to w2 = -2.0 WITHOUT recapturing the CUDA graph
        DefaultModelLoader.restore_weights_before_loading(layer, device)
        w2 = torch.full((128, 256), -2.0, dtype=torch.bfloat16, device="cuda")
        layer.weight.data.copy_(w2)
        DefaultModelLoader.postprocess_weights(layer, device)

        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.weight_scale_inv.data_ptr(), s_ptr)

        # Replay the original graph: must compute -512.0 from updated in-place storage
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(out, -512.0))

    def test_halops_backend_restore_preserves_weight_and_scale_pointers(self):
        """HALOps online MXFP8 path also preserves captured storage across restore/reload."""
        device = torch.device("cuda")
        n, k = 128, 128
        layer, _, _ = _make_online_mxfp8_layer(
            n, k, params_dtype=torch.bfloat16, backend=Mxfp8DenseGemmBackend.HALOPS
        )

        def fake_quantize(weight):
            self.assertEqual(weight.dtype, torch.bfloat16)
            val = float(weight[0, 0].item())
            scale_byte = 127 if val > 0 else 128
            scale = torch.full((n, k // 32), scale_byte, dtype=torch.uint8, device=device)
            qw = torch.full((n, k), val, dtype=torch.float8_e4m3fn, device=device)
            return qw, swizzle_scale_to_sfatom(scale), scale

        with (
            mock.patch.object(halops_mxfp8, "weight_supported", return_value=True),
            mock.patch.object(halops_mxfp8, "quantize_weight", side_effect=fake_quantize),
        ):
            layer.weight.data.fill_(1.0)
            DefaultModelLoader.postprocess_weights(layer, device)
            w_ptr = layer.weight.data_ptr()
            s_ptr = layer.weight_scale_inv.data_ptr()
            h_ptr = layer.weight_scale_inv_halops.data_ptr()

            DefaultModelLoader.restore_weights_before_loading(layer, device)
            self.assertEqual(layer.weight.dtype, torch.bfloat16)
            layer.weight.data.fill_(-2.0)
            DefaultModelLoader.postprocess_weights(layer, device)

        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.weight_scale_inv.data_ptr(), s_ptr)
        self.assertEqual(layer.weight_scale_inv_halops.data_ptr(), h_ptr)
        self.assertTrue(
            torch.equal(
                layer.weight.data.float(),
                torch.full((n, k), -2.0, device=device),
            )
        )


if __name__ == "__main__":
    unittest.main()

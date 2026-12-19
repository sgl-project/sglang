"""SGLANG_GFX1250_GPT_OSS_DENSE_FP8 weight side (CPU): per-channel e4m3fn quantization with AITER's 1e-10 amax floor,
an idempotent process_weights_after_loading (some loaders call it twice), a weight that rejects reloads,
and a switch that only takes unquantized BF16 linears."""

import unittest

import torch

from sglang.srt.layers.quantization import gfx1250_dense_fp8 as dense_fp8
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Linear(torch.nn.Module):
    def __init__(self, n, k, method):
        super().__init__()
        self.quant_method = method
        method.create_weights(self, k, [n], k, n, torch.bfloat16)


class TestGfx1250DenseFp8(CustomTestCase):
    def test_per_channel_quantization(self):
        torch.manual_seed(0)
        w = torch.randn(64, 160, dtype=torch.bfloat16) * 0.02
        w[3] = 0
        wq, scale = dense_fp8.quantize_weight_per_channel(w)
        self.assertEqual(wq.dtype, torch.float8_e4m3fn)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(tuple(scale.shape), (64,))
        amax = w.float().abs().amax(dim=1)
        torch.testing.assert_close(scale[amax > 0], amax[amax > 0] / 448.0)
        self.assertEqual(scale[3].item(), (torch.tensor(1e-10) / 448.0).item())
        self.assertTrue(torch.equal(wq[3].float(), torch.zeros(160)))
        # Each row's largest magnitude maps to 448 exactly; dequantization is within e4m3 rounding.
        self.assertTrue(
            torch.equal(
                wq.float().abs().amax(dim=1)[amax > 0], torch.full((63,), 448.0)
            )
        )
        deq = wq.float() * scale[:, None]
        self.assertLessEqual(
            ((deq - w.float()).abs() / amax.clamp_min(1e-30)[:, None]).max().item(),
            1 / 16,
        )

    def test_process_weights_is_idempotent_and_rejects_reload(self):
        layer = _Linear(32, 64, dense_fp8.Gfx1250DenseFp8LinearMethod())
        layer.weight.data.copy_(torch.randn(32, 64, dtype=torch.bfloat16))
        layer.quant_method.process_weights_after_loading(layer)
        first = (layer.weight.data.clone(), layer.weight_scale.data.clone())
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        layer.quant_method.process_weights_after_loading(layer)
        self.assertTrue(
            torch.equal(layer.weight.data.view(torch.uint8), first[0].view(torch.uint8))
        )
        self.assertTrue(torch.equal(layer.weight_scale.data, first[1]))
        with self.assertRaises(NotImplementedError):
            layer.weight.weight_loader(layer.weight, torch.zeros(32, 64))

    def test_switch_takes_only_unquantized_linears(self):
        plain = _Linear(16, 32, UnquantizedLinearMethod())
        dense_fp8.use_dense_fp8(plain)
        self.assertIs(type(plain.quant_method), dense_fp8.Gfx1250DenseFp8LinearMethod)
        with self.assertRaises(TypeError):
            dense_fp8.use_dense_fp8(plain)


if __name__ == "__main__":
    unittest.main()

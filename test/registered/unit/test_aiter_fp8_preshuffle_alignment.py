import unittest

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    fp8_dtype,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(
    torch.version.hip and is_gfx95_supported() and use_aiter(),
    "requires gfx95 with the AITER preshuffled GEMM enabled",
)
class TestAiterFP8PreshuffleAlignment(unittest.TestCase):
    def test_serialized_fp8_load_and_forward(self):
        from aiter.ops.shuffle import shuffle_weight

        generator = torch.Generator(device="cuda").manual_seed(23)
        m = 128
        for n, k, preshuffled in ((2048, 2048, True), (128, 272, False)):
            with self.subTest(n=n, k=k):
                self.assertEqual(use_aiter_bpreshuffle_gemm(n, k), preshuffled)
                method = Fp8LinearMethod(Fp8Config(is_checkpoint_fp8_serialized=True))
                method.use_aiter_fp8_per_token = True
                with torch.device("cuda"):
                    layer = torch.nn.Module()
                    method.create_weights(
                        layer, k, [n // 2, n // 2], k, n, torch.bfloat16
                    )
                weight = torch.randint(
                    -8, 9, (n, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                weight_scale = torch.tensor([0.015625, 0.03125], device="cuda")
                default_weight_loader(layer.weight, weight)
                default_weight_loader(layer.weight_scale, weight_scale)
                method.process_weights_after_loading(layer)

                expected_weight = (
                    shuffle_weight(weight, (16, 16)) if preshuffled else weight
                )
                torch.testing.assert_close(
                    layer.weight.T.view(torch.uint8), expected_weight.view(torch.uint8)
                )
                x = torch.randint(
                    -8, 9, (m, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                x_scale = (
                    torch.tensor([0.015625, 0.03125], device="cuda")
                    .repeat(m // 2)
                    .view(-1, 1)
                )
                result = method.apply(layer, (x, x_scale, torch.bfloat16))
                dequant_x = x.float() * x_scale
                row_scales = weight_scale.repeat_interleave(n // 2)
                dequant_w = weight.float() * row_scales[:, None]
                expected = (dequant_x @ dequant_w.T).to(torch.bfloat16)
                torch.testing.assert_close(result, expected, atol=0, rtol=0.008)

    def test_online_fp8_load_and_forward(self):
        generator = torch.Generator(device="cuda").manual_seed(127)
        n, k, m = 128, 272, 32
        method = Fp8LinearMethod(Fp8Config())
        method.use_aiter_fp8_per_token = True
        with torch.device("cuda"):
            layer = torch.nn.Module()
            method.create_weights(layer, k, [n], k, n, torch.bfloat16)
        raw_weight = torch.randint(
            -8, 9, (n, k), device="cuda", generator=generator
        ).to(torch.bfloat16)
        default_weight_loader(layer.weight, raw_weight)
        method.process_weights_after_loading(layer)
        self.assertEqual(layer.weight_scale.shape, (n, 1))
        amax = raw_weight.float().abs().amax(dim=1, keepdim=True)
        fp8_max = torch.finfo(fp8_dtype).max
        row_scales = amax / fp8_max
        quantized_weight = (raw_weight.float() * (fp8_max / amax)).to(fp8_dtype)
        torch.testing.assert_close(layer.weight_scale, row_scales)
        torch.testing.assert_close(
            layer.weight.T.view(torch.uint8), quantized_weight.view(torch.uint8)
        )
        x = torch.randint(-8, 9, (m, k), device="cuda", generator=generator).to(
            fp8_dtype
        )
        x_scale = torch.full((m, 1), 0.03125, device="cuda")
        result = method.apply(layer, (x, x_scale, torch.bfloat16))
        expected = (
            (x.float() * x_scale) @ (quantized_weight.float() * row_scales).T
        ).to(torch.bfloat16)
        torch.testing.assert_close(result, expected, atol=0.001, rtol=0.008)

    def test_unsupported_k_uses_rowwise_gemm(self):
        generator = torch.Generator(device="cuda").manual_seed(17)
        for m, n, k in ((1, 128, 272), (32, 512, 496), (256, 128, 272)):
            with self.subTest(m=m, n=n, k=k):
                self.assertFalse(use_aiter_bpreshuffle_gemm(n, k))
                x = torch.randint(
                    -16, 17, (m, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                w = torch.randint(
                    -16, 17, (n, k), device="cuda", generator=generator
                ).to(fp8_dtype)
                xs = torch.linspace(0.0078125, 0.03125, m, device="cuda").view(-1, 1)
                ws = torch.linspace(0.0078125, 0.03125, n, device="cuda").view(-1, 1)
                result = apply_fp8_linear(
                    x,
                    w.T,
                    ws,
                    input_scale=xs,
                    cutlass_fp8_supported=False,
                    use_per_token_if_dynamic=True,
                    pad_output=False,
                )
                expected = torch._scaled_mm(
                    x, w.T, scale_a=xs, scale_b=ws.T, out_dtype=torch.bfloat16
                )
                torch.testing.assert_close(result, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

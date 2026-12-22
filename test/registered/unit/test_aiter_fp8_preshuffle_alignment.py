import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    apply_fp8_linear,
    fp8_dtype,
    use_aiter_bpreshuffle_gemm,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.utils import is_gfx942_supported, is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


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
                x = torch.randint(-8, 9, (m, k), device="cuda", generator=generator).to(
                    fp8_dtype
                )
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


@unittest.skipUnless(
    torch.version.hip
    and (is_gfx942_supported() or is_gfx95_supported())
    and use_aiter(),
    "requires gfx942 or gfx95 with AITER enabled",
)
class TestAiterFP8UnshuffledLinear(unittest.TestCase):
    @torch.inference_mode()
    def test_native_fp8_misaligned_k_with_fp16_output(self):
        n, k = 128, 272
        self.assertFalse(use_aiter_bpreshuffle_gemm(n, k))
        method = Fp8LinearMethod(Fp8Config())
        method.use_aiter_fp8_per_token = True
        with torch.device("cuda"):
            layer = torch.nn.Module()
            method.create_weights(layer, k, [n], k, n, torch.float16)
        weight = (torch.arange(n * k, device="cuda").view(n, k) % 9 - 4).half()
        default_weight_loader(layer.weight, weight)
        method.process_weights_after_loading(layer)
        dequantized_weight = layer.weight.float() * layer.weight_scale.view(1, n)

        for m in (1, 32):
            with self.subTest(m=m):
                x = (torch.arange(m * k, device="cuda").view(m, k) % 3 - 1).half()
                with patch.object(torch, "_scaled_mm", wraps=torch._scaled_mm) as gemm:
                    result = method.apply(layer, x)
                gemm.assert_called_once()
                self.assertEqual(gemm.call_args.kwargs["out_dtype"], torch.float32)
                expected = (x.float() @ dequantized_weight).half()
                torch.testing.assert_close(result, expected, atol=0.002, rtol=0.008)

    @torch.inference_mode()
    def test_multimodal_rowwise_fp8_with_aligned_weight(self):
        from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
        from sglang.multimodal_gen.runtime.layers.quantization.rowwise_fp8 import (
            RowwiseFp8Config,
        )

        n, k = 128, 256
        prefix = "transformer_blocks.0.attn.to_q"
        self.assertTrue(use_aiter_bpreshuffle_gemm(n, k))
        config = RowwiseFp8Config(format_version="1.1", fp8_layers=frozenset({prefix}))
        with torch.device("cuda"):
            layer = ReplicatedLinear(
                k,
                n,
                bias=False,
                quant_config=config,
                prefix=prefix,
                params_dtype=torch.bfloat16,
            )
        weight = (torch.arange(n * k, device="cuda").view(n, k) % 9 - 4).to(
            torch.float8_e4m3fn
        )
        scales = (torch.arange(n, device="cuda") % 4 + 1).float() / 128
        layer.weight.weight_loader(layer.weight, weight)
        layer.weight_scale.weight_loader(layer.weight_scale, scales)
        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, fp8_dtype)
        dequantized_weight = weight.float() * scales[:, None]
        torch.testing.assert_close(
            layer.weight.T.float() * layer.weight_scale[:, None], dequantized_weight
        )
        for m in (1, 32):
            for dtype, gemm_dtype in (
                (torch.bfloat16, torch.bfloat16),
                (torch.float16, torch.float32),
            ):
                with self.subTest(m=m, dtype=dtype):
                    x = (torch.arange(m * k, device="cuda").view(m, k) % 3 - 1).to(
                        dtype
                    )
                    with patch.object(
                        torch, "_scaled_mm", wraps=torch._scaled_mm
                    ) as gemm:
                        output, _ = layer(x)
                    gemm.assert_called_once()
                    self.assertEqual(gemm.call_args.kwargs["out_dtype"], gemm_dtype)
                    expected = (x.float() @ dequantized_weight.T).to(dtype)
                    torch.testing.assert_close(output, expected, atol=0.002, rtol=0.008)


@unittest.skipUnless(
    torch.version.hip and (is_gfx942_supported() or is_gfx95_supported()),
    "requires a gfx942 or gfx95 rowwise GEMM",
)
class TestLightX2VFP8Fallback(unittest.TestCase):
    @torch.inference_mode()
    def test_rowwise_fallback_with_unshuffled_weight(self):
        from sglang.multimodal_gen.runtime.layers.linear import ReplicatedLinear
        from sglang.multimodal_gen.runtime.layers.quantization.lightx2v_fp8 import (
            LightX2VFp8Config,
        )

        n, k = 128, 272
        prefix = "transformer_blocks.0.img_mod"
        self.assertTrue(use_aiter(), "run with SGLANG_USE_AITER=1")
        self.assertTrue(use_aiter_bpreshuffle_gemm(n, 256))
        self.assertFalse(use_aiter_bpreshuffle_gemm(n, k))
        config = LightX2VFp8Config(
            format_version="1.1", fp8_layers=frozenset({prefix + ".1"})
        )
        with torch.device("cuda"):
            layer = ReplicatedLinear(
                k,
                n,
                bias=False,
                quant_config=config,
                prefix=prefix,
                params_dtype=torch.bfloat16,
            )

        weight = (torch.arange(n * k, device="cuda").view(n, k) % 9 - 4).to(
            torch.float8_e4m3fn
        )
        scales = (torch.arange(n, device="cuda") % 4 + 1).view(n, 1)
        scales = (scales / 128).to(torch.bfloat16)
        layer.weight.weight_loader(layer.weight, weight)
        layer.weight_scale.weight_loader(layer.weight_scale, scales)
        layer.quant_method.process_weights_after_loading(layer)

        self.assertEqual(layer.weight.dtype, fp8_dtype)
        scale_factor = 2 if fp8_dtype == torch.float8_e4m3fnuz else 1
        torch.testing.assert_close(
            layer.weight_scale, scales.flatten().float() * scale_factor
        )
        torch.testing.assert_close(
            layer.weight.T.view(torch.uint8), weight.view(torch.uint8)
        )
        for m in (1, 32):
            with self.subTest(m=m):
                x = (torch.arange(m * k, device="cuda").view(m, k) % 3 - 1).to(
                    torch.bfloat16
                )
                output, _ = layer(x)
                expected = (x.float() @ (weight.float() * scales.float()).T).to(x.dtype)
                torch.testing.assert_close(output, expected, atol=0.002, rtol=0.008)


@unittest.skipUnless(
    torch.version.hip and is_gfx942_supported() and use_aiter(),
    "requires gfx942 with AITER enabled",
)
class TestGfx942PartialFP8Blocks(unittest.TestCase):
    @torch.inference_mode()
    def test_blockwise_load_and_forward(self):
        for ck in (False, True):
            with envs.SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK.override(ck):
                for k in (256, 272, 288):
                    with self.subTest(ck=ck, k=k):
                        self._check_blockwise_forward(k, preshuffled=ck and k == 256)

    def _check_blockwise_forward(self, k, preshuffled):
        m, n = 32, 128
        groups = (k + 127) // 128
        method = Fp8LinearMethod(
            Fp8Config(is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128])
        )
        self.assertIs(
            method.w8a8_block_fp8_linear, fp8_utils.aiter_w8a8_block_fp8_linear
        )
        layer = torch.nn.Module()
        layer.tp_group = None
        with torch.device("cuda"):
            method.create_weights(layer, k, [n], k, n, torch.bfloat16)
        weight = (torch.arange(n * k, device="cuda").view(n, k) % 9 - 4).to(
            torch.float8_e4m3fn
        )
        weight_scale = (
            torch.arange(1, groups + 1, device="cuda", dtype=torch.float32).view(1, -1)
            / 32
        )
        default_weight_loader(layer.weight, weight)
        default_weight_loader(layer.weight_scale_inv, weight_scale)
        method.process_weights_after_loading(layer)
        self.assertEqual(getattr(layer, "aiter_bpreshuffled", False), preshuffled)
        if not preshuffled:
            torch.testing.assert_close(
                layer.weight.view(torch.uint8), weight.view(torch.uint8)
            )

        values = torch.arange(m * k, device="cuda").view(m, k) % 3 - 1
        x_scale = (
            torch.arange(m * groups, device="cuda").view(m, groups) % 3 + 1
        ).float() / 8
        x = (values * x_scale.repeat_interleave(128, dim=1)[:, :k]).bfloat16()
        qx = values.to(fp8_dtype)
        dequant_weight = (
            weight.float() * weight_scale.repeat_interleave(128, dim=1)[:, :k]
        )
        reference = (x.float() @ dequant_weight.T).bfloat16()
        gemm = (
            "gemm_a8w8_blockscale_bpreshuffle"
            if preshuffled
            else "triton_gemm_a8w8_blockscale"
        )
        for activation in (x, (qx, x_scale)):
            with patch.object(fp8_utils, gemm, wraps=getattr(fp8_utils, gemm)) as kernel:
                output = method.apply(layer, activation)
            kernel.assert_called_once()
            if k % 128:
                self.assertEqual(kernel.call_args.args[2].shape, (m, groups))
            torch.testing.assert_close(output, reference, atol=0.005, rtol=0.008)

        if k % 128:
            with self.assertRaisesRegex(ValueError, "include the partial K group"):
                method.apply(layer, (qx, x_scale[:, :-1].contiguous()))


if __name__ == "__main__":
    unittest.main()

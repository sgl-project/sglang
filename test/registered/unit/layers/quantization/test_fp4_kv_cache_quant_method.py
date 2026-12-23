"""Unit tests for KV cache quantization strategies - no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=22, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.test_utils import CustomTestCase


class TestCPUFP8KVCacheMethod(CustomTestCase):
    def test_static_scale_quantize_and_store(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(4, 2, 8, 1, "cpu")
        loc = torch.tensor([1, 3])
        cache_k = torch.randn(2, 2, 8, dtype=torch.bfloat16)
        cache_v = torch.randn(2, 2, 8, dtype=torch.bfloat16)

        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            loc,
            cache_k,
            cache_v,
            k_scale=0.5,
            v_scale=0.25,
            native_k_scale_buffer=None,
            native_v_scale_buffer=None,
        )

        torch.testing.assert_close(
            buffers["k_buffer"][0][loc].float(),
            (cache_k / 0.5).to(torch.float8_e4m3fn).float(),
        )
        torch.testing.assert_close(
            buffers["v_buffer"][0][loc].float(),
            (cache_v / 0.25).to(torch.float8_e4m3fn).float(),
        )
        self.assertIsNone(buffers["k_scale_buffer"])
        self.assertIsNone(buffers["v_scale_buffer"])
        self.assertEqual(method.compute_cell_size(2, 8, 1, 4), 128)

    def test_defaults_to_unit_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            CPUFP8KVCacheMethod,
        )

        method = CPUFP8KVCacheMethod()
        buffers = method.create_buffers(1, 1, 8, 1, "cpu")
        cache = torch.ones(1, 1, 8, dtype=torch.bfloat16)
        method.quantize_and_store(
            buffers["k_buffer"][0],
            buffers["v_buffer"][0],
            buffers["k_scale_buffer"],
            buffers["v_scale_buffer"],
            torch.tensor([0]),
            cache,
            cache,
        )

        expected = cache.to(torch.float8_e4m3fn)
        torch.testing.assert_close(buffers["k_buffer"][0][0], expected[0])
        torch.testing.assert_close(buffers["v_buffer"][0][0], expected[0])


class TestNVFP4KVCacheMethod(CustomTestCase):
    """Test NVFP4KVCacheMethod buffer creation and properties."""

    def test_native_v_scale_swizzle_reference(self):
        from sglang.test.kernels.nvfp4_kv_reference import (
            nvfp4_v_scale_swizzle_indices,
        )

        token = torch.arange(16)[:, None]
        scale = torch.arange(8)[None, :]
        swizzled_token, swizzled_scale = nvfp4_v_scale_swizzle_indices(
            token, scale, scale_dim=8
        )

        # Every logical (token, scale) pair maps bijectively inside each
        # four-token group and agrees with FlashInfer/TRT-LLM's published map.
        flat = (swizzled_token * 8 + swizzled_scale).flatten()
        self.assertEqual(torch.unique(flat).numel(), 16 * 8)
        self.assertEqual(
            (swizzled_token[3, 7].item(), swizzled_scale[3, 7].item()), (3, 7)
        )
        self.assertEqual(
            (swizzled_token[1, 4].item(), swizzled_scale[1, 4].item()), (2, 1)
        )

    def test_sm100_scale_loading_preserves_uncalibrated_fallback(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(1.0),
            v_scale=torch.tensor(1.0),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        self.assertEqual(method.get_bmm_scales(0), (1.0, 1.0))

    def test_sm100_scale_loading_converts_calibrated_checkpoint_scales(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            NVFP4KVCacheMethod,
        )

        attention = SimpleNamespace(
            layer_id=0,
            k_scale=torch.tensor(0.002),
            v_scale=torch.tensor(0.003),
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=attention))]
        )
        method = NVFP4KVCacheMethod(num_layers=1, device="cpu")

        with patch(
            "sglang.srt.layers.quantization.fp4_kv_cache_quant_method.get_platform",
            return_value=SimpleNamespace(is_sm100=True),
        ):
            method.load_scales_from_model(model)

        k_scale, v_scale = method.get_bmm_scales(0)
        self.assertAlmostEqual(k_scale, 0.012)
        self.assertAlmostEqual(v_scale, 0.018)


class TestNVFP4KVQuantizeUtilSM90Quantize(CustomTestCase):
    """Test the pure-PyTorch SM90 fallback of NVFP4KVQuantizeUtil.quantize on CPU."""

    _SM90 = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)

    def test_quantize_matches_reference(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        torch.manual_seed(0)
        # Include exact E2M1 rounding midpoints (ties-to-even) and an all-zero block.
        midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
        base_block = torch.cat([midpoints, -midpoints])
        x = torch.stack(
            [torch.zeros_like(base_block)] + [base_block * i for i in range(1, 8)]
        ).reshape(2, 2, 32)
        global_scale = torch.tensor([0.5], dtype=torch.float32)

        with patch(
            "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
            return_value=self._SM90,
        ):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    # Non-contiguous [B, M, N] view
                    inputs = x.to(dtype).transpose(0, 1)
                    packed, scales, out_gs = NVFP4KVQuantizeUtil.quantize(
                        inputs, global_scale
                    )
                    ref_packed, ref_scales = nvfp4_kv_quantize(
                        inputs.reshape(-1, 32), global_scale
                    )
                    self.assertEqual(packed.shape, (2, 2, 16))
                    self.assertEqual(scales.shape, (2, 2, 2))
                    self.assertEqual(scales.dtype, torch.float8_e4m3fn)
                    torch.testing.assert_close(
                        packed, ref_packed.reshape(2, 2, 16), rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        scales.view(torch.uint8),
                        ref_scales.reshape(2, 2, 2),
                        rtol=0,
                        atol=0,
                    )
                    self.assertIs(out_gs, global_scale)

            for shape, gs in [((1, 1, 32), 1.0), ((3, 4, 128), torch.tensor(0.012))]:
                with self.subTest(shape=shape):
                    rand_x = torch.randn(*shape, dtype=torch.bfloat16)
                    packed, scales, _ = NVFP4KVQuantizeUtil.quantize(rand_x, gs)
                    gs_tensor = torch.as_tensor(gs, dtype=torch.float32)
                    ref_packed, ref_scales = nvfp4_kv_quantize(
                        rand_x.reshape(-1, shape[-1]), gs_tensor
                    )
                    torch.testing.assert_close(
                        packed,
                        ref_packed.reshape(shape[0], shape[1], shape[2] // 2),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        scales.view(torch.uint8),
                        ref_scales.reshape(shape[0], shape[1], shape[2] // 16),
                        rtol=0,
                        atol=0,
                    )

    def test_quantize_scale_underflow_and_saturation(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil

        # Block 0 underflows E4M3 scale to 0.0; Block 1 saturates E4M3 scale at 448.0.
        inputs = torch.tensor(
            [1e-5, -1e-5] * 8 + [4096.0, -4096.0] * 8, dtype=torch.float16
        ).reshape(1, 1, 32)

        with patch(
            "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
            return_value=self._SM90,
        ):
            packed, scales, _ = NVFP4KVQuantizeUtil.quantize(inputs, 1.0)

        self.assertEqual(scales.float().tolist(), [[[0.0, 448.0]]])
        # Under zero scale: +0.0 -> 0x0 (low nibble), -0.0 -> 0x8 via signbit (high nibble) => 0x80.
        # Saturated block: +6.0 -> 0x7 (low nibble), -6.0 -> 0xF (high nibble) => 0xF7.
        self.assertEqual(packed.tolist(), [[[0x80] * 8 + [0xF7] * 8]])


class TestFP4E4M3Block16KVCacheMethod(CustomTestCase):
    def test_properties_and_buffers(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4E4M3Block16KVCacheMethod,
            get_kv_cache_quant_method,
            resolve_kv_cache_quant,
        )

        self.assertEqual(resolve_kv_cache_quant("fp4_e4m3_block16"), "fp4_e4m3_block16")
        m = get_kv_cache_quant_method("fp4_e4m3_block16")
        self.assertIsInstance(m, FP4E4M3Block16KVCacheMethod)
        self.assertFalse(m.needs_dequant_workspace())
        self.assertTrue(m.needs_plain_kv_dequant_read())
        self.assertEqual(m.plain_attention_kv_dtype(), torch.bfloat16)
        self.assertFalse(m.needs_native_fp4_scales())
        self.assertFalse(m.needs_global_scale())

        size, heads, dim, layers = 64, 2, 256, 3
        bufs = m.create_buffers(size, heads, dim, layers, "cpu")
        self.assertEqual(len(bufs["k_buffer"]), layers)
        self.assertEqual(bufs["k_buffer"][0].shape, (size, heads, dim // 2))
        self.assertEqual(bufs["v_scale_buffer"][0].shape, (size, heads, dim // 16))
        self.assertEqual(bufs["k_buffer"][0].dtype, torch.uint8)
        self.assertIsNone(bufs["dq_k_buffer"])
        self.assertEqual(
            m.compute_cell_size(heads, dim, layers, 1),
            heads * (dim // 2 + dim // 16) * layers * 2,
        )

    def test_dequantize_nibble_order_and_scale(self):
        from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
            FP4E4M3Block16KVCacheMethod,
        )

        codes = torch.full((1, 1, 8), 0x71, dtype=torch.uint8)
        codes[0, 0, 1] = 0xA3
        scales = torch.full((1, 1, 1), 2.0).to(torch.float8_e4m3fn).view(torch.uint8)
        out = FP4E4M3Block16KVCacheMethod().dequantize_kv_tensor(
            codes, scales, 0, torch.float32
        )
        expected = torch.tensor([1.0, 12.0, 3.0, -2.0] + [1.0, 12.0] * 6)
        self.assertTrue(torch.equal(out.flatten(), expected))


class TestFP4MXBlock16KVQuantizeUtil(CustomTestCase):
    """Test the existing block-16 FP4 FP4MXBlock16KVQuantizeUtil roundtrip."""

    def test_roundtrip_cpu(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        x = torch.randn(4, 8, 128, dtype=torch.bfloat16)
        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        reconstructed = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)

        self.assertEqual(reconstructed.shape, x.shape)
        rel_error = (
            x.float() - reconstructed.float()
        ).abs().mean() / x.float().abs().mean()
        self.assertLess(rel_error, 0.5)


class TestNVFP4KVQuantizeUtilSM90Dequantize(CustomTestCase):
    """The SM90 dequantize fallback is pure PyTorch, so it runs on CPU."""

    _SM90 = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)

    def test_dequantize_matches_reference_for_every_shape(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            E2M1_VALUES,
            NVFP4KVQuantizeUtil,
        )
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        global_scale = torch.tensor([0.5])
        # [tokens, heads, head_dim], as the KV cache stores it
        for b, m, n in [(1, 1, 32), (1, 4, 32), (3, 1, 64), (5, 8, 128)]:
            x = torch.randn(b * m, n, dtype=torch.bfloat16)
            packed, scales = nvfp4_kv_quantize(x, global_scale)

            codes = torch.stack([packed & 0x0F, packed >> 4], dim=-1).view(b * m, n)
            block_scales = scales.view(torch.float8_e4m3fn).float()
            expected = (
                torch.tensor(E2M1_VALUES)[codes.long()].view(b * m, n // 16, 16)
                * block_scales.unsqueeze(-1)
                * global_scale
            ).view(b, m, n)

            with patch(
                "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
                return_value=self._SM90,
            ):
                out = NVFP4KVQuantizeUtil.dequantize(
                    packed.view(b, m, n // 2),
                    scales.view(torch.float8_e4m3fn).view(b, m, n // 16),
                    global_scale,
                    dtype=torch.float32,
                )

            self.assertEqual(out.shape, (b, m, n))
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

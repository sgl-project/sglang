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

    def _old_ceil_rule_roundtrip(self, x):
        """Reference implementation of the old ceil-only scale rule."""
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            E2M1_BOUNDS,
            E2M1_MAX,
            E2M1_VALUES,
        )

        b, m, n = x.shape
        reshaped = x.view(b, m * n // 16, 16).float()
        block_max = reshaped.abs().max(dim=-1, keepdim=True).values
        scale_exp = torch.ceil(torch.log2(torch.clamp(block_max / E2M1_MAX, min=1e-10)))
        scaled = reshaped / torch.exp2(scale_exp)
        bounds = torch.tensor(E2M1_BOUNDS, dtype=torch.float32)
        idx = torch.sum(scaled.abs().unsqueeze(-1) >= bounds, dim=-1)
        mag = torch.tensor(E2M1_VALUES[:8], dtype=torch.float32)[idx]
        vals = torch.where(scaled < 0, -mag, mag)
        return (vals * torch.exp2(scale_exp)).view(b, m, n)

    def test_per_block_scale_beats_old_ceil_rule(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        # Key-like tensor: per-channel scales with a few outlier channels, as
        # in real attention keys (sglang#56197).
        torch.manual_seed(0)
        channel_scale = torch.exp(torch.randn(128))
        channel_scale[::17] *= 8.0
        x = (torch.randn(8, 32, 128) * channel_scale).to(torch.bfloat16)

        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        new = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)
        old = self._old_ceil_rule_roundtrip(x)

        def rel_rms(recon):
            num = ((x.float() - recon.float()) ** 2).mean().sqrt()
            den = (x.float() ** 2).mean().sqrt()
            return (num / den).item()

        # The per-block best-of-two scale choice must strictly lower the
        # round-trip error versus the old ceil-only rule.
        self.assertLess(rel_rms(new), rel_rms(old))
        # Scales stay powers of two: the stored value is a uint8 exponent
        # with the 127 bias, so dequantization is unchanged.
        self.assertEqual(scales.dtype, torch.uint8)
        self.assertTrue(((scales.int() - 127).abs() <= 127).all().item())

    def test_scale_choice_picks_finer_grid_when_it_wins(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        # Block A: amax/6 = 1.03, just above a power of two. The finer scale
        # (exponent 0, scale 1.0) clips the max 6.2 -> 6.0 but halves the grid
        # step for the other 15 values, so it wins on round-trip error.
        # Block B: amax/6 = 1.98. The finer scale would clip 11.9 -> 6.0, so
        # the ceiling scale (exponent 1, scale 2.0) wins.
        block_a = [6.2] + [0.3] * 7 + [-0.3] * 8
        block_b = [11.9, -11.5] + [0.3] * 14
        x = torch.tensor([block_a + block_b], dtype=torch.float32).view(1, 1, 32)

        _, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        # Stored scale is exponent + 127.
        self.assertEqual(scales[0, 0].item(), 127)  # block A: exponent 0
        self.assertEqual(scales[0, 1].item(), 128)  # block B: exponent 1

    def test_all_zero_block_roundtrips(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import (
            FP4MXBlock16KVQuantizeUtil,
        )

        x = torch.zeros(2, 4, 32, dtype=torch.bfloat16)
        packed, scales = FP4MXBlock16KVQuantizeUtil.batched_quantize(x)
        reconstructed = FP4MXBlock16KVQuantizeUtil.batched_dequantize(packed, scales)

        self.assertTrue((reconstructed == 0).all().item())
        self.assertTrue((packed == 0).all().item())
        # amax = 0 hits the 1e-10 clamp: ceil(log2(1e-10/6)) = -33.
        self.assertTrue((scales == 94).all().item())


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


class TestNVFP4KVQuantizeUtilSM90Quantize(CustomTestCase):
    """FlashInfer's FP4 quantizers refuse SM90, so the fallback is PyTorch."""

    _SM90 = SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)

    def _quantize(self, x, global_scale):
        from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil

        with patch(
            "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
            return_value=self._SM90,
        ):
            return NVFP4KVQuantizeUtil.quantize(x, global_scale)

    @staticmethod
    def _edge_rows():
        # Every E2M1 midpoint, so ties must go to the even code; a zero block; a
        # block whose scale saturates at E4M3's max; and a nonzero block whose
        # scale underflows to E4M3 zero at global scale 0.5.
        ties = torch.tensor(
            [6.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
            + [-6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0]
        )
        rows = [ties, torch.zeros(16), torch.full((16,), 1e6), torch.full((16,), 1e-3)]
        return torch.stack(rows).to(torch.bfloat16).view(4, 1, 16)

    def test_quantize_edge_rows_literal_bytes(self):
        # Literal bytes, so a defect shared with quant_ref_utils cannot pass.
        packed, scales, _ = self._quantize(self._edge_rows(), torch.tensor([0.5]))
        self.assertEqual(packed.dtype, torch.uint8)
        expected_packed = torch.tensor(
            [
                [0x07, 0x22, 0x44, 0x66, 0x8F, 0xAA, 0xCC, 0xEE],
                [0x00] * 8,
                [0x77] * 8,
                [0x00] * 8,  # an underflowed scale stores an all-zero payload
            ],
            dtype=torch.uint8,
        )
        expected_scales = torch.tensor([0x40, 0x00, 0x7E, 0x00], dtype=torch.uint8)
        torch.testing.assert_close(
            packed.reshape(4, 8), expected_packed, rtol=0, atol=0
        )
        torch.testing.assert_close(
            scales.view(torch.uint8).reshape(4), expected_scales, rtol=0, atol=0
        )

    def test_quantize_matches_reference_bytes(self):
        from sglang.test.quant_ref_utils import nvfp4_kv_quantize

        global_scale = torch.tensor([0.5])
        gen = torch.Generator().manual_seed(0)
        for x in [
            self._edge_rows(),
            torch.randn(5, 8, 128, generator=gen).to(torch.bfloat16),
            torch.randn(2, 3, 64, generator=gen).to(torch.float16),
        ]:
            b, m, n = x.shape
            packed, scales, _ = self._quantize(x, global_scale)
            ref_packed, ref_scales = nvfp4_kv_quantize(
                x.reshape(b * m, n), global_scale
            )
            self.assertEqual(packed.dtype, torch.uint8)
            self.assertEqual(packed.shape, (b, m, n // 2))
            self.assertEqual(scales.shape, (b, m, n // 16))
            self.assertEqual(scales.dtype, torch.float8_e4m3fn)
            self.assertTrue(torch.equal(packed.reshape(b * m, -1), ref_packed))
            self.assertTrue(
                torch.equal(scales.view(torch.uint8).reshape(b * m, -1), ref_scales)
            )

    def test_round_trip_through_sm90_dequantize(self):
        from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil

        global_scale = torch.tensor([0.5])
        gen = torch.Generator().manual_seed(1)
        x = torch.randn(4, 8, 128, generator=gen).to(torch.bfloat16)
        packed, scales, _ = self._quantize(x, global_scale)
        with patch(
            "sglang.srt.layers.quantization.kvfp4_tensor.get_platform",
            return_value=self._SM90,
        ):
            out = NVFP4KVQuantizeUtil.dequantize(
                packed, scales, global_scale, dtype=torch.float32
            )
        # The E2M1 grid is at most 2 apart below 6, scaled by amax / 6 per block.
        # The 1.07 margin covers E4M3's rounding of a normal-range scale (<= 18/17).
        bound = x.float().view(4, 8, 8, 16).abs().amax(-1, keepdim=True) / 6
        err = (out - x.float()).view(4, 8, 8, 16).abs()
        self.assertTrue(bool((err <= bound * 1.07).all()))


if __name__ == "__main__":
    unittest.main()

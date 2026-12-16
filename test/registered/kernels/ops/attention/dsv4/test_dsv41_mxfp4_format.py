"""CPU byte-contract tests: midpoint parity, scale domains, and version rejection."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import (
    make_dsv41_mxfp4_views,
    make_mxfp4_kv_cache_views,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kernels.deepseek_v4.mxfp4_kv_reference import (
    dequantize_mxfp4_reference,
    ds_mla_codec_cases,
    ds_mla_nope_bytes,
    quantize_mxfp4_reference,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class TestMXFP4Format(CustomTestCase):
    def test_model_row_domains_are_disjoint_and_preserve_alignment_padding(self):
        backing = torch.full((3, 384), 0xAB, dtype=torch.uint8)
        cache = make_dsv41_mxfp4_views(backing[:, :368])
        cache.nope.payload.fill_(0x77)
        cache.nope.scales.fill_(127)
        cache.rope.fill_(1.0)
        expected = torch.full_like(backing, 0xAB)
        expected[:, :224] = 0x77
        expected[:, 224:238] = 127
        expected[:, 240:368] = torch.tensor([0x80, 0x3F] * 64, dtype=torch.uint8)
        self.assertTrue(torch.equal(backing, expected))
        with self.assertRaisesRegex(ValueError, "version"):
            make_dsv41_mxfp4_views(backing[:, :368], layout_version=1)
        with self.assertRaisesRegex(ValueError, "368"):
            make_dsv41_mxfp4_views(backing[:, :366])

    def test_rne_midpoints_signs_and_low_nibble_first(self):
        # The final 6 fixes the group scale at 1. Exact midpoint codes follow
        # even significands, including .75->1 and 3.5->4, for both signs.
        values = [
            0,
            -0.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5,
            -5,
            6,
            -6,
        ]
        values += [0] * (32 - len(values))
        packed = quantize_mxfp4_reference(torch.tensor([values]))
        expected = [0x00, 0x80, 0xA2, 0xA2, 0xC4, 0xC4, 0xE6, 0xE6, 0xF7] + [0] * 7
        self.assertEqual(packed.payload.tolist(), [expected])
        self.assertEqual(packed.scales.tolist(), [[127]])

    def test_blocks_never_share_scales_across_head_or_nope_boundaries(self):
        powers = torch.arange(-6, 8)
        blocks = (6.0 * torch.exp2(powers.float()))[:, None].expand(14, 32)
        values = blocks.reshape(1, 1, 448).repeat(2, 3, 1).contiguous()
        packed = quantize_mxfp4_reference(values)
        self.assertTrue(
            torch.equal(
                packed.payload, torch.full((2, 3, 224), 0x77, dtype=torch.uint8)
            )
        )
        self.assertTrue(
            torch.equal(packed.scales, (powers + 127).to(torch.uint8).expand(2, 3, 14))
        )
        restored = dequantize_mxfp4_reference(
            packed.payload, packed.scales, logical_width=448
        )
        self.assertTrue(torch.equal(restored, values))

    def test_scale_zero_signed_zero_and_invalid_scale(self):
        payload = torch.tensor(
            [[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 2], dtype=torch.uint8
        )
        scales = torch.zeros((1, 1), dtype=torch.uint8)
        decoded = dequantize_mxfp4_reference(payload, scales, logical_width=32)
        expected = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6] * 2
        )
        torch.testing.assert_close(
            decoded, expected[None, :] * 2.0**-127, rtol=0, atol=0
        )
        with self.assertRaisesRegex(ValueError, "NaN"):
            dequantize_mxfp4_reference(
                payload, torch.full_like(scales, 255), logical_width=32
            )
        zero = quantize_mxfp4_reference(torch.zeros((3, 448)))
        self.assertFalse(bool(zero.payload.any()))
        self.assertTrue(bool((zero.scales == 127).all()))

    def test_nope_bytes_match_the_ds_mla_row_encoder(self):
        """Ties, saturation, negative zero, tiny and zero blocks encode like the
        400-byte DSA MXFP4 row, restricted to the 448 NoPE values."""
        values = ds_mla_codec_cases(torch.Generator().manual_seed(1))
        packed = quantize_mxfp4_reference(values)
        payload, scales = ds_mla_nope_bytes(values)
        self.assertTrue(torch.equal(packed.payload, payload))
        self.assertTrue(torch.equal(packed.scales, scales))

    def test_legacy_versions_nonfinite_and_mismatched_domains_are_rejected(self):
        payload, scales = (
            torch.zeros((2, 224), dtype=torch.uint8),
            torch.zeros((2, 14), dtype=torch.uint8),
        )
        for version in (1, 2, 3, 5):
            with (
                self.subTest(version=version),
                self.assertRaisesRegex(ValueError, "version"),
            ):
                make_mxfp4_kv_cache_views(
                    payload, scales, logical_width=448, layout_version=version
                )
        with self.assertRaisesRegex(ValueError, "widths"):
            make_mxfp4_kv_cache_views(payload, scales, logical_width=512)
        for bad in (float("nan"), float("inf"), -float("inf")):
            values = torch.zeros((1, 32))
            values[0, 0] = bad
            with self.assertRaisesRegex(ValueError, "finite"):
                quantize_mxfp4_reference(values)


if __name__ == "__main__":
    unittest.main()

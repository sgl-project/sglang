"""Exact BF16 contracts for the Ascend 910C and 950 vision paths."""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="nightly-test-1-npu-a3", nightly=True)
register_npu_ci(est_time=60, suite="nightly-acc-test-4-npu-a5", nightly=True)


class TestNativeVision(unittest.TestCase):
    @torch.inference_mode()
    def test_rotary_matches_half_split_reference(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_tower import (
            _rotary_tables,
            _split_rotary,
        )
        from sglang.srt.models.deepseek_v41_vit import apply_rotary, get_vision_cos_sin

        rng = torch.Generator().manual_seed(1214)
        for h, w in ((17, 23), (78, 110)):
            with self.subTest(grid=(h, w)):
                cos, sin = get_vision_cos_sin(h, w, 32, 10000.0)
                cos, sin = cos.npu(), sin.npu()
                qkv = torch.randn(
                    h * w, 3, 16, 64, generator=rng, dtype=torch.bfloat16
                ).npu()
                q, k, v = qkv.unbind(1)
                q_out, k_out, v_out = _split_rotary(
                    qkv.flatten(1), q.shape[1], *_rotary_tables(cos, sin)
                )
                torch.testing.assert_close(v_out, v, rtol=0, atol=0)
                for x, actual in ((q, q_out), (k, k_out)):
                    torch.testing.assert_close(
                        actual, apply_rotary(x, cos, sin), rtol=0, atol=0
                    )

    @torch.inference_mode()
    def test_patch_order_and_rounding_without_resize(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            materialize_image_npu,
            normalize_patches,
        )

        # Include every byte value and cross both patch boundaries.
        p = 14
        h, w = 2 * p, 3 * p
        pixels = torch.arange(h * w * 3).to(torch.uint8).view(h, w, 3)
        plan = dict(height=h, width=w, resize_h=h, resize_w=w, patch_size=p)
        patches = torch.stack(
            [
                pixels[y : y + p, x : x + p].permute(2, 0, 1)
                for y in range(0, h, p)
                for x in range(0, w, p)
            ]
        )
        actual = materialize_image_npu(pixels.npu(), plan)
        torch.testing.assert_close(
            actual.cpu(), normalize_patches(patches), rtol=0, atol=0
        )

    @torch.inference_mode()
    def test_resized_patches_match_pillow(self):
        import numpy as np
        from PIL import Image

        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            IMAGE_PAD_VALUE,
            materialize_image_npu,
            normalize_patches,
            pack_rgb_patches,
        )

        # Cover both axes, one unchanged axis, and a padded RGB canvas with
        # a partial final word. Sharp edges exercise bicubic saturation.
        rng = np.random.default_rng(1214)
        for h, w in [(13, 19), (13, 31), (25, 19), (25, 31), (1, 1)]:
            with self.subTest(height=h, width=w):
                pixels = rng.integers(0, 2, (h, w, 3), dtype=np.uint8) * 255
                image = Image.fromarray(pixels).resize(
                    (19, 13), Image.Resampling.BICUBIC
                )
                canvas = Image.new("RGB", (21, 15), (IMAGE_PAD_VALUE,) * 3)
                canvas.paste(image, (1, 1))
                plan = dict(
                    height=15,
                    width=21,
                    top=1,
                    left=1,
                    resize_h=13,
                    resize_w=19,
                    patch_size=3,
                )
                expected = normalize_patches(
                    pack_rgb_patches(torch.from_numpy(np.array(canvas)), 3)
                )
                actual = materialize_image_npu(torch.from_numpy(pixels).npu(), plan)
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_resize_rounding_at_pixel_boundaries(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            _PIL_PRECISION_BITS,
            _PIL_ROUNDING_BIAS,
            _round_pixels,
        )

        # Probe both sides of each half-integer, including clipping to uint8.
        scale = 1 << _PIL_PRECISION_BITS
        edges = torch.arange(-1, 257, dtype=torch.int32) * scale - _PIL_ROUNDING_BIAS
        acc = edges[:, None] + torch.arange(-1, 2, dtype=torch.int32)
        expected = ((acc + _PIL_ROUNDING_BIAS) >> _PIL_PRECISION_BITS).clamp(0, 255)
        for arch22 in (False, True):
            actual = _round_pixels(acc.npu(), arch22)
            torch.testing.assert_close(actual.cpu(), expected.byte(), rtol=0, atol=0)

    @torch.inference_mode()
    def test_byte_normalization(self):
        from sglang.srt.hardware_backend.npu.dsv4.vision_preprocess import (
            normalize_patches,
        )

        # Include both sides of the gray padding value and both endpoints.
        pixels = torch.arange(256, dtype=torch.uint8)
        expected = ((pixels.float() / 255 - 0.5) * 2).bfloat16()
        actual = normalize_patches(pixels.npu())
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

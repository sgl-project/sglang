"""Kimi GPU image preprocessing must equal the checkpoint processors bit for bit."""

import unittest

import numpy as np
import torch
from PIL import Image

from sglang.srt.multimodal.kimi_k3_image_processing import (
    composite_transparent_bg,
    k3_source_hwc,
    to_chw_uint8,
)
from sglang.srt.multimodal.processors.kimi_k25 import (
    _gpu_preprocess_images,
    navit_resize_config,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

_PATCH = 14
_MEAN = _STD = (0.5, 0.5, 0.5)
_K3_BACKGROUND = {
    "pattern": "chessboard",
    "chessboard_square_size": 8,
    "chessboard_square_on_top_left": True,
    "chessboard_white_value": 255,
    "chessboard_gray_value": 180,
}


def _k3_fill(image):
    # media_utils.fill_transparent_bg_with with Kimi-K3's chessboard.
    if image.mode == "RGB":
        return np.asarray(image)
    if not ("A" in image.getbands() or "transparency" in image.info):
        return np.asarray(image.convert("RGB"))
    rgba = np.asarray(image.convert("RGBA"))
    height, width = rgba.shape[:2]
    bg = np.full((height, width, 3), 255, dtype=np.uint8)
    for y in range(0, height, 8):
        for x in range(0, width, 8):
            if (y // 8 + x // 8) % 2 == 1:
                bg[y : y + 8, x : x + 8] = 180
    alpha = np.stack([rgba[:, :, 3].astype(np.float32) / 255.0] * 3, axis=2)
    return (alpha * rgba[:, :, :3] + (1 - alpha) * bg).astype(np.uint8)


def _checkpoint_pixel_values(image, config, *, k3):
    # KimiK25/KimiK3VisionProcessor.preprocess for one image: resize, pad,
    # normalize, navit_patchify. K2.5 converts to RGB when it loads the image;
    # K3 resizes in the source mode and composites afterwards.
    size = (config["new_width"], config["new_height"])
    if k3:
        pixels = _k3_fill(image.resize(size, Image.Resampling.BICUBIC))
    else:
        pixels = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BICUBIC))
    pixels = np.pad(
        pixels, ((0, config["pad_height"]), (0, config["pad_width"]), (0, 0))
    )
    x = (pixels / 255.0).astype(np.float32)
    x -= np.array(_MEAN)
    x *= 1.0 / np.array(_STD)
    h, w = x.shape[:2]
    patches = x.reshape(h // _PATCH, _PATCH, w // _PATCH, _PATCH, 3)
    return torch.from_numpy(
        patches.transpose(0, 2, 4, 1, 3).reshape(-1, 3, _PATCH, _PATCH)
    )


def _images():
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:480, 0:641].astype(np.float32)
    plane = 127 + 90 * np.sin(xx / 23) * np.cos(yy / 31) + rng.normal(0, 9, xx.shape)
    rgb = np.stack([plane, np.roll(plane, 5, 0), np.roll(plane, 9, 1)], -1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    alpha = rng.integers(0, 256, rgb.shape[:2], dtype=np.uint8)
    alpha[:160, :200] = 0
    palette = Image.fromarray(rgb).quantize(64)
    palette.info["transparency"] = 5
    return {
        "RGB": Image.fromarray(rgb),
        "RGBA": Image.fromarray(np.dstack([rgb, alpha])),
        "LA": Image.fromarray(np.dstack([rgb, alpha])).convert("LA"),
        "L": Image.fromarray(rgb[..., 0]),
        "P+trns": palette,
    }


def _resize_config(image):
    # A small patch budget forces a downscale and padding.
    return navit_resize_config(*image.size, _PATCH, 2, 256, 512, None)


class TestKimiExactGpuPreprocess(CustomTestCase):
    def test_k25_matches_checkpoint_for_pil_and_decoded_tensors(self):
        images = _images()
        inputs = [images["RGBA"], images["L"]]
        # nvJPEG and cached inputs arrive as CHW uint8 tensors.
        rgb = np.asarray(images["RGB"])
        inputs += [
            torch.from_numpy(rgb).permute(2, 0, 1).cuda(),
            torch.from_numpy(rgb[..., :1]).permute(2, 0, 1).cuda(),
        ]
        references = [images["RGBA"], images["L"], images["RGB"]]
        references.append(Image.fromarray(rgb[..., 0]))
        configs = [_resize_config(image) for image in references]
        pixel_values, grids = _gpu_preprocess_images(
            inputs, configs, image_mean=_MEAN, image_std=_STD, patch_size=_PATCH
        )
        expected = torch.cat(
            [
                _checkpoint_pixel_values(image, config, k3=False)
                for image, config in zip(references, configs)
            ]
        )
        self.assertTrue(torch.equal(pixel_values.cpu(), expected))
        self.assertEqual(grids.shape, (len(inputs), 3))

    def test_k3_matches_checkpoint_composite_after_resize(self):
        """Premultiplied RGBA and LA resize, host-resized palettes, staged or not."""
        images = list(_images().values())
        configs = [_resize_config(image) for image in images]
        expected = torch.cat(
            [
                _checkpoint_pixel_values(image, config, k3=True)
                for image, config in zip(images, configs)
            ]
        )
        options = dict(
            image_mean=_MEAN,
            image_std=_STD,
            patch_size=_PATCH,
            to_hwc=k3_source_hwc,
            composite=lambda rgba: composite_transparent_bg(rgba, _K3_BACKGROUND),
        )
        # Deferred and cached producers stage CHW uint8 before the GPU runs.
        staged = [to_chw_uint8(image, config) for image, config in zip(images, configs)]
        for inputs in (images, staged):
            with self.subTest(staged=inputs is staged):
                pixel_values, _ = _gpu_preprocess_images(inputs, configs, **options)
                self.assertTrue(torch.equal(pixel_values.cpu(), expected))


if __name__ == "__main__":
    unittest.main()

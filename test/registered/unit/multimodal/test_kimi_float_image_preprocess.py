"""Kimi float image preprocessing, kept where mm.resize_rgb does not run (ROCm)."""

import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from sglang.srt.multimodal.kimi_float_image_preprocess import (
    _resize_bicubic_if_needed,
    _resize_images_by_source_shape,
    fill_transparent_bg,
    preprocess_images,
    preprocess_k3_images,
)
from sglang.srt.multimodal.processors.kimi_k25 import navit_resize_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PATCH = 14
_MEAN = _STD = (0.5, 0.5, 0.5)
_CPU = torch.device("cpu")
_K3_BACKGROUND = {
    "pattern": "chessboard",
    "chessboard_square_size": 8,
    "chessboard_square_on_top_left": True,
    "chessboard_white_value": 255,
    "chessboard_gray_value": 180,
}


def _natural_image(height: int, width: int) -> np.ndarray:
    """Gradients, hard edges and high-frequency texture (the aliasing-sensitive case)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    base = (
        127
        + 60 * np.sin(2 * np.pi * xx / (width / 7.3))
        + 50 * np.cos(2 * np.pi * yy / (height / 5.1))
    )
    edges = 255.0 * ((xx // 9 + yy // 7) % 2)
    tex = 30.0 * np.sin(xx * 12.9898 + yy * 78.233)
    img = np.clip(0.55 * base + 0.30 * edges + 0.15 * (127 + tex), 0, 255)
    return np.stack(
        [img, np.roll(img, 13, axis=0), np.roll(img, 29, axis=1)], axis=-1
    ).astype(np.uint8)


def _checkpoint_patches(pixels: np.ndarray, config: dict) -> torch.Tensor:
    # KimiK25VisionProcessor after the resize: pad, normalize, navit_patchify.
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


@pytest.mark.parametrize(
    "source_budget,target,expected_batches",
    [
        (2**30, (16, 12), [3, 1]),
        (23040, (16, 12), [2, 1, 1]),
        (23040, (24, 18), [3, 1]),
    ],
)
def test_batches_only_source_compatible_images(
    monkeypatch, source_budget, target, expected_batches
):
    monkeypatch.setattr(
        "sglang.srt.multimodal.kimi_float_image_preprocess._RESIZE_SOURCE_BATCH_BYTES",
        source_budget,
    )
    torch.manual_seed(0)
    indexed_images = [
        (0, torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8)),
        (1, torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8)),
        (2, torch.randint(0, 256, (3, 28, 20), dtype=torch.uint8)),
        (3, torch.randint(0, 256, (3, 32, 24), dtype=torch.uint8)),
    ]
    expected = [
        _resize_bicubic_if_needed(image.unsqueeze(0), *target)
        for _, image in indexed_images
    ]
    real_interpolate = F.interpolate
    input_shapes = []

    def record_interpolate(image, *args, **kwargs):
        input_shapes.append(tuple(image.shape))
        return real_interpolate(image, *args, **kwargs)

    with patch(
        "sglang.srt.multimodal.kimi_float_image_preprocess.F.interpolate",
        side_effect=record_interpolate,
    ):
        actual = _resize_images_by_source_shape(indexed_images, *target)

    assert [shape[0] for shape in input_shapes] == expected_batches
    assert all(shape[1:] == (3, 32, 24) for shape in input_shapes[:-1])
    assert input_shapes[-1][1:] == (3, 28, 20)
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference)


def test_resize_matches_pil_bicubic_golden():
    """PIL antialiases its downscale and returns uint8; so must the resize."""
    arr = _natural_image(1200, 1600)
    for target_w, target_h in ((800, 600), (1120, 840)):
        golden = np.asarray(
            Image.fromarray(arr).resize((target_w, target_h), Image.Resampling.BICUBIC)
        ).astype(np.float32)
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        ours = _resize_bicubic_if_needed(x, target_h, target_w)[0].permute(1, 2, 0)
        diff = np.abs(ours.numpy() - golden)
        assert diff.max() <= 1.0, f"max |diff|={diff.max()} at {target_w}x{target_h}"
        assert (diff == 0).mean() > 0.7, f"bitwise ratio={(diff == 0).mean():.3f}"
    naive = F.interpolate(
        x.float(), size=(target_h, target_w), mode="bicubic", align_corners=False
    )
    assert (naive[0].permute(1, 2, 0).numpy() - golden).max() > 20.0


def test_fill_transparent_bg_matches_checkpoint_composite():
    """alpha * rgb + (1 - alpha) * chessboard, then astype(np.uint8)."""
    rgb = _natural_image(32, 40)
    alpha = ((np.mgrid[0:32, 0:40][0] * 6) % 256).astype(np.uint8)
    img = np.concatenate([rgb, alpha[..., None]], axis=-1)

    # media_utils.fill_transparent_bg_with
    bg = np.ones((32, 40, 3), dtype=np.uint8) * 255
    for y in range(0, 32, 8):
        for x0 in range(0, 40, 8):
            if (y // 8 + x0 // 8) % 2 == 1:
                bg[y : y + 8, x0 : x0 + 8] = 180
    a3 = np.stack([alpha.astype(np.float32) / 255.0] * 3, axis=2)
    golden = (a3 * img[:, :, :3] + (1 - a3) * bg).astype(np.uint8)

    x = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0)
    ours = fill_transparent_bg(x, _K3_BACKGROUND)[0].permute(1, 2, 0).numpy()
    assert np.array_equal(ours, golden.astype(np.float32))


def test_fill_transparent_bg_batch_matches_per_image():
    torch.manual_seed(0)
    batch = torch.rand(3, 4, 8, 6) * 255.0
    cfg = {"pattern": "chessboard", "chessboard_square_size": 2}
    per_image = [fill_transparent_bg(batch[i : i + 1], cfg) for i in range(3)]
    assert torch.equal(fill_transparent_bg(batch, cfg), torch.cat(per_image))


def test_images_keep_their_order_and_checkpoint_patch_layout():
    """Images grouped by target size come back in input order, padded and patchified.

    Unresized RGB images differ from the checkpoint only in float32 rounding of
    the normalization; resized ones within a level of the bicubic resize.
    """
    sources = [
        _natural_image(56, 84),
        _natural_image(300, 420),
        _natural_image(56, 84)[::-1].copy(),
        _natural_image(42, 70),
    ]
    configs = [
        navit_resize_config(a.shape[1], a.shape[0], _PATCH, 2, 64, 512, None)
        for a in sources
    ]
    assert configs[1]["new_width"] < 420 and configs[3]["pad_width"] > 0
    images = [
        Image.fromarray(sources[0]),
        torch.from_numpy(sources[1]).permute(2, 0, 1),
    ]
    images += [Image.fromarray(a) for a in sources[2:]]

    pixel_values, grids = preprocess_images(
        images,
        configs,
        image_mean=_MEAN,
        image_std=_STD,
        patch_size=_PATCH,
        device=_CPU,
    )

    offset = 0
    for array, config, grid in zip(sources, configs, grids.tolist()):
        size = (config["new_width"], config["new_height"])
        resized = np.asarray(Image.fromarray(array).resize(size, Image.BICUBIC))
        expected = _checkpoint_patches(resized, config)
        assert grid[0] == 1 and grid[1] * grid[2] == expected.shape[0]
        ours = pixel_values[offset : offset + expected.shape[0]]
        level = 1 / 255 / _STD[0]
        tolerance = 1e-6 if array.shape[1] == size[0] else level + 1e-6
        torch.testing.assert_close(ours, expected, rtol=0, atol=tolerance)
        offset += expected.shape[0]
    assert offset == pixel_values.shape[0]


def test_k3_fills_transparent_background_after_the_resize():
    rgb = _natural_image(56, 84)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    alpha[:, :28] = 0
    image = Image.fromarray(np.dstack([rgb, alpha]))
    config = navit_resize_config(84, 56, _PATCH, 2, 16384, 512, None)

    pixel_values, _ = preprocess_k3_images(
        [image],
        [config],
        image_mean=_MEAN,
        image_std=_STD,
        patch_size=_PATCH,
        transparent_bg_config={"pattern": "white"},
        device=_CPU,
    )

    composited = rgb.copy()
    composited[:, :28] = 255
    expected = _checkpoint_patches(composited, config)
    torch.testing.assert_close(pixel_values, expected, rtol=0, atol=1e-6)


def _checkpoint_k3_patches(
    image: Image.Image, config: dict, background
) -> torch.Tensor:
    # The checkpoint resizes in the source mode, then composites as
    # media_utils.fill_transparent_bg_with does.
    size = (config["new_width"], config["new_height"])
    resized = image.resize(size, Image.Resampling.BICUBIC).convert("RGBA")
    pixels = np.asarray(resized).astype(np.float32)
    alpha = pixels[..., 3:] / 255.0
    composited = (alpha * pixels[..., :3] + (1 - alpha) * background).astype(np.uint8)
    return _checkpoint_patches(composited, config)


def test_k3_downscale_ignores_colors_under_transparent_pixels():
    """RGBA is resized premultiplied, as Pillow resizes it, before the fill."""
    rgb = _natural_image(300, 420)
    alpha = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    alpha[:, :140] = 0
    alpha[150:, 140:200] = np.linspace(255, 0, 60, dtype=np.uint8)
    hidden = [rgb.copy(), rgb.copy()]
    hidden[0][:, :140] = 0
    hidden[1][:, :140] = (255, 0, 255)
    images = [Image.fromarray(np.dstack([pixels, alpha])) for pixels in hidden]
    config = navit_resize_config(420, 300, _PATCH, 2, 64, 512, None)
    assert config["new_width"] < 420

    patches = [
        preprocess_k3_images(
            [image],
            [config],
            image_mean=_MEAN,
            image_std=_STD,
            patch_size=_PATCH,
            transparent_bg_config={"pattern": "white"},
            device=_CPU,
        )[0]
        for image in images
    ]

    assert torch.equal(patches[0], patches[1])
    expected = _checkpoint_k3_patches(images[1], config, 255.0)
    # Within a few 8-bit levels of the checkpoint where bicubic rounds
    # differently: straight RGBA would put magenta into the visible edge.
    level = 1 / 255 / _STD[0]
    assert (patches[1] - expected).abs().max() <= 3 * level + 1e-6


def test_k3_palette_images_resize_on_the_host_as_the_checkpoint_does():
    """Pillow resizes palette images with nearest neighbor; the float path must too."""
    rgb = _natural_image(300, 420)
    image = Image.fromarray(rgb).convert("P", palette=Image.Palette.ADAPTIVE)
    config = navit_resize_config(420, 300, _PATCH, 2, 64, 512, None)

    pixel_values, _ = preprocess_k3_images(
        [image],
        [config],
        image_mean=_MEAN,
        image_std=_STD,
        patch_size=_PATCH,
        transparent_bg_config={"pattern": "white"},
        device=_CPU,
    )

    expected = _checkpoint_k3_patches(image, config, 255.0)
    torch.testing.assert_close(pixel_values, expected, rtol=0, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

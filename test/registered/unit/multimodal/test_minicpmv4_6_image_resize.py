"""Pixels of the MiniCPM-V 4.6 image processor against the Transformers reference."""

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw
from transformers.models.minicpmv4_6.image_processing_minicpmv4_6 import (
    MiniCPMV4_6ImageProcessor as HfImageProcessor,
)

from sglang.srt.multimodal.processors.minicpmv4_6 import MiniCPMV4_6ImageProcessor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _text_image(size):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for y in range(10, size[1] - 10, 20):
        draw.text((10, y), "Invoice 90314  total 1,284.50", fill="black")
    return image


def _source(image, kind):
    if kind == "pil":
        return image
    array = np.array(image)
    return (
        array if kind == "numpy" else torch.from_numpy(array).permute(2, 0, 1).float()
    )


def _pack(patches):
    return torch.cat([p.reshape(3, 14, -1) for p in patches], dim=-1)


@pytest.mark.parametrize("size", [(300, 120), (1500, 900)], ids=["small", "sliced"])
@pytest.mark.parametrize("kind", ["pil", "numpy", "tensor"])
def test_pixels_match_transformers(size, kind):
    _check_pixels(_source(_text_image(size), kind))


@pytest.mark.parametrize(
    "default, value", [(torch.float32, 127.49), (torch.bfloat16, 127)]
)
def test_pixel_precision(default, value):
    """Fractional pixels were rounded and byte normalization inherited the default dtype."""
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default)
        dtype = torch.uint8 if value == 127 else torch.float32
        _check_pixels(torch.full((3, 120, 300), value, dtype=dtype))
    finally:
        torch.set_default_dtype(previous)


def _check_pixels(image):
    reference = HfImageProcessor(
        max_slice_nums=9,
        scale_resolution=448,
        patch_size=14,
        slice_mode=True,
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )(images=[image], return_tensors="pt")["pixel_values"]

    patches = MiniCPMV4_6ImageProcessor()([image])["pixel_values"][0]

    torch.testing.assert_close(
        _pack(patches), reference.reshape(3, 14, -1), rtol=0, atol=1e-5
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

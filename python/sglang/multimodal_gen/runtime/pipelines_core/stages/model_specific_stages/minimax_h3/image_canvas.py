# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 image generation canvas and the resize back to the requested size.

A request smaller than ``min_generation_area`` pixels is generated on a larger
canvas with the same aspect ratio: both sides scale by
``sqrt(min_generation_area / (width * height))`` and round to the nearest 32px
multiple (one 2x2 patch of 16px VAE cells). A request at or above the area is
only aligned to the 32px grid. After decoding, the canvas image is resized back
to the requested width x height with PIL LANCZOS on the 8-bit image.

On NVIDIA CUDA the resize runs on the device with ``mm.resize_rgb`` when it
reproduces the installed Pillow byte for byte (see ``_gpu_resize_is_exact``);
otherwise, ROCm included, it is the Pillow call itself.
"""

from __future__ import annotations

import functools
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from math import sqrt

import numpy as np
import torch
from PIL import Image

from sglang.kernels import get_kernel
from sglang.multimodal_gen import envs

logger = logging.getLogger(__name__)

MINIMAX_H3_IMAGE_PIXEL_GRID = 32
# 32x32 is the smallest aligned request, so the lower bound never enlarges a
# request; the upper bound is the 4096x4096 tier.
MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE = (32 * 32, 4096 * 4096)


def minimax_h3_validate_min_generation_area(value: object, path: str) -> int:
    low, high = MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(
            f"{path} must be an integer pixel area within [{low}, {high}], got {value!r}"
        )
    return value


def _nearest_grid_multiple(value: float) -> int:
    # Python round: ties to even.
    grid = MINIMAX_H3_IMAGE_PIXEL_GRID
    return max(grid, int(round(value / grid)) * grid)


def minimax_h3_image_generation_canvas(
    width: int, height: int, min_generation_area: int
) -> tuple[int, int]:
    """The 32px-aligned ``(width, height)`` the DiT generates for a request."""
    scale = max(1.0, sqrt(min_generation_area / (width * height)))
    return _nearest_grid_multiple(width * scale), _nearest_grid_multiple(height * scale)


@functools.lru_cache(maxsize=None)
def _resize_pool(threads: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=threads, thread_name_prefix="h3-resize")


def _pil_lanczos_resize(array: np.ndarray, width: int, height: int) -> np.ndarray:
    """PIL LANCZOS resize of an HWC uint8 array, byte-identical to one ``Image.resize``.

    With an integral vertical scale the output rows are split into strips; each
    strip resizes the matching integral input box, which has the same scale and
    the same sample centers as the full call. Pillow releases the GIL while
    resampling, so the strips run in parallel. Any other geometry is a single call.
    """
    in_h, in_w = array.shape[:2]
    image = Image.fromarray(array)
    threads = max(
        1,
        min(envs.SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS, os.cpu_count() or 1),
    )
    if threads == 1 or height < 2 * threads or in_h % height != 0:
        return np.array(image.resize((width, height), Image.Resampling.LANCZOS))
    scale = in_h // height
    bounds = [height * i // threads for i in range(threads + 1)]
    out = np.empty((height, width, array.shape[2]), dtype=np.uint8)

    def strip(i: int) -> None:
        r0, r1 = bounds[i], bounds[i + 1]
        piece = image.resize(
            (width, r1 - r0),
            Image.Resampling.LANCZOS,
            box=(0, r0 * scale, in_w, r1 * scale),
        )
        out[r0:r1] = np.asarray(piece)

    list(_resize_pool(threads).map(strip, range(threads)))
    return out


def _device_lanczos_resize(quantized: torch.Tensor, width: int, height: int):
    """LANCZOS resize of ``[3, H, W]`` uint8 device pixels, equal to Pillow 12."""
    resized = get_kernel("mm.resize_rgb")(
        quantized.permute(1, 2, 0),
        height,
        width,
        filter="lanczos",
        reference="pillow",
    )
    return resized.permute(2, 0, 1).contiguous()


_GPU_RESIZE_VERDICT: dict[tuple, bool] = {}


def _gpu_resize_is_exact(
    in_h: int, in_w: int, height: int, width: int, device: torch.device
) -> bool:
    """Whether the device resize equals Pillow for this geometry (checked once).

    The first request with a given (input size, output size) resizes one random
    8-bit noise image both ways. Noise exercises every filter tap, so a tap that
    differs from Pillow's by a single unit changes some output byte. This guards
    against a Pillow version that resamples differently (``mm.resize_rgb``
    reproduces Pillow 12) or a device the kernel does not run on; on any
    difference (or error) that geometry keeps using Pillow. The one-time cost is
    one Pillow resize of the canvas (~40 ms for 2720x1536 -> 1344x768).
    """
    key = (in_h, in_w, height, width, device.type)
    verdict = _GPU_RESIZE_VERDICT.get(key)
    if verdict is not None:
        return verdict
    try:
        noise = np.random.default_rng(1234).integers(
            0, 256, (in_h, in_w, 3), dtype=np.uint8
        )
        ref = np.asarray(
            Image.fromarray(noise).resize((width, height), Image.Resampling.LANCZOS)
        )
        q = torch.from_numpy(noise).to(device).permute(2, 0, 1)
        got = _device_lanczos_resize(q, width, height).permute(1, 2, 0)
        verdict = bool(np.array_equal(got.cpu().numpy(), ref))
    except Exception:
        logger.warning("H3 device LANCZOS resize self-check failed", exc_info=True)
        verdict = False
    _GPU_RESIZE_VERDICT[key] = verdict
    logger.info(
        "H3 device LANCZOS resize %dx%d -> %dx%d: %s",
        in_w,
        in_h,
        width,
        height,
        "byte-identical to Pillow, enabled" if verdict else "differs, using Pillow",
    )
    return verdict


def minimax_h3_resize_image_output(
    pixels: torch.Tensor, width: int, height: int
) -> torch.Tensor:
    """Resize decoded ``[B, 3, H, W]`` pixels in [0, 1] to ``width x height``.

    Each image is quantized exactly as the output writer does
    (``(x * 255).clamp(0, 255).to(uint8)``), resized with PIL LANCZOS and
    returned on the host as ``uint8 / 255``, which the writer maps back to the
    same bytes.

    ``pixels`` may live on a CUDA/ROCm device: quantization (IEEE fp32 multiply,
    clamp, truncate) is bit-identical there, so only uint8 bytes cross to the
    host. On NVIDIA CUDA the resize runs on the device when it is verified
    byte-identical to Pillow for this geometry
    (``SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU=0`` disables that), else in Pillow
    on ``SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_THREADS`` threads. Tensors on other
    backends are quantized on the host as before.
    """
    if pixels.ndim != 4 or pixels.shape[1] != 3:
        raise ValueError(
            f"expected decoded [B, 3, H, W] pixels, got {list(pixels.shape)}"
        )
    if not pixels.is_cuda:
        pixels = pixels.cpu()
    use_device = (
        pixels.is_cuda
        # mm.resize_rgb is registered for NVIDIA CUDA only and rejects HIP.
        and torch.version.hip is None
        and envs.SGLANG_DIFFUSION_MINIMAX_H3_RESIZE_GPU
        and _gpu_resize_is_exact(
            int(pixels.shape[2]), int(pixels.shape[3]), height, width, pixels.device
        )
    )
    resized = []
    for image in pixels:
        quantized = (image * 255).clamp(0, 255).to(torch.uint8)
        if use_device:
            resized.append(_device_lanczos_resize(quantized, width, height).cpu())
            continue
        array = quantized.permute(1, 2, 0).contiguous().cpu().numpy()
        output = _pil_lanczos_resize(array, width, height)
        resized.append(torch.from_numpy(output).permute(2, 0, 1))
    return torch.stack(resized).float().div_(255)


__all__ = [
    "MINIMAX_H3_IMAGE_MIN_GENERATION_AREA_RANGE",
    "MINIMAX_H3_IMAGE_PIXEL_GRID",
    "minimax_h3_image_generation_canvas",
    "minimax_h3_resize_image_output",
    "minimax_h3_validate_min_generation_area",
]

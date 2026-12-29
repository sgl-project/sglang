# SPDX-License-Identifier: Apache-2.0
"""Fixed-point bicubic resize for Qwen-VL's NPU image path."""

from functools import lru_cache

import numpy as np
import torch

from sglang.kernels.ops.mm.resize_weights import resample_table


@lru_cache(maxsize=32)
def _axis_plan(src: int, dst: int):
    # Share the CPU torchvision weights with the CUDA implementation.
    weights, bounds, _, bits = resample_table(src, dst, "bicubic", "torchvision")
    count = int(bounds[:, 1].max())
    weights = weights[:, :count].T.copy()
    indices = np.arange(count)[:, None] + bounds[:, 0]
    # The table zeroes out taps beyond an edge's valid count.
    np.minimum(indices, src - 1, out=indices)
    # Float32 represents integer products and sums exactly up to 2**24.
    bound = int(np.abs(weights).sum(axis=0).max()) * 255 + (1 << (bits - 1))
    dtype = np.float32 if bound < (1 << 24) else np.int32
    return (
        torch.from_numpy(indices.astype(np.int64)),
        torch.from_numpy(weights.astype(dtype)),
        bits,
    )


def resize_bicubic_u8(images: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Apply horizontal then vertical antialiased filters to BCHW RGB bytes."""
    pixels = images
    for dim, size in ((3, width), (2, height)):
        src = pixels.shape[dim]
        if src == size:
            continue
        indices, weights, bits = _axis_plan(src, size)
        indices = indices.to(images.device)
        weights = weights.to(images.device)
        pixels = pixels.to(weights.dtype)
        shape = [1] * 4
        shape[dim] = size
        total = None
        for tap in range(indices.shape[0]):
            term = pixels.index_select(dim, indices[tap])
            term.mul_(weights[tap].view(shape))
            if total is None:
                total = term
            else:
                total.add_(term)
        total.add_(1 << (bits - 1))
        if total.dtype == torch.float32:
            total.mul_(2.0**-bits).floor_()
        else:
            # Int32 right shift falls back to CPU on A2. Mask before the
            # float cast to keep rounding from crossing a pixel boundary.
            total = total.bitwise_and_(-(1 << bits)).float().mul_(2.0**-bits)
        # Keep the exact byte values between passes, including at saturated edges.
        pixels = total.clamp_(0, 255)
    return pixels.to(torch.uint8)
